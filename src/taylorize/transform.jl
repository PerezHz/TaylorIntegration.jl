# This file is part of the TaylorIntegration.jl package; MIT licensed

"""
    apply(j, k, n, f, args...)

Evaluate `f(args...)` at order `k`, starting with `n` temporary Taylor
expansions already in use. Inlining the call allows Julia to combine
successive increments of `n`, including those in other functions.
"""
@inline apply(j, k, n, f::F, args...) where {F} = @inline j(k, n, f, args...)

# At order zero compile the product and quotient once for all the
# occurrences in the equations. Inline the recursions at higher orders.
@inline function apply(
    j, k, n, f::Union{typeof(*),typeof(/)},
    a::Taylor1{<:AbstractFloat}, b::Taylor1{<:AbstractFloat},
)
    iszero(k) && return @noinline j(0, n, f, a, b)
    return @inline j(k, n, f, a, b)
end

"""
    (j::Jet)(k, n, Core._apply_iterate, iter, f, args...)

Use the same method of `apply` when the arguments of a call include
the elements of a tuple or an array, as in `f(x, a...)`.
"""
@inline function (j::Jet)(k, n::Int, ::typeof(Core._apply_iterate), iter, f, args...)
    return Core._apply_iterate(iter, apply, (j, k, n, f), args...)
end

"""
    capture_types!(ir, expr, args, uses)

Use the declared type of an optional parameter captured by a function.
Otherwise the type of the function can change between steps.
"""
function capture_types!(ir, expr, args, uses)
    definition(v) = v isa Variable && haskey(ir, v) ? ir[v].expr : nothing
    ctor = first(expr.args)
    call = definition(ctor)
    IRTools.isexpr(call, :call) && call.args[1] === GlobalRef(Core, :apply_type) &&
        uses[ctor] == 1 || return
    # Change only the types used to construct this function. An explicit
    # typeof(x) in the equations must still give the type of the value.
    for v in @view call.args[3:end]
        op = definition(v)
        IRTools.isexpr(op, :call) && length(op.args) == 2 && uses[v] == 1 &&
            op.args[1] in (GlobalRef(Core, :typeof), GlobalRef(Core, :_typeof_captured_variable)) ||
            continue
        x = op.args[2]
        x in @view(expr.args[2:end]) || continue
        field = definition(x)
        IRTools.isexpr(field, :call) && length(field.args) == 3 &&
            field.args[1] === GlobalRef(Base, :getproperty) && field.args[3] isa QuoteNode ||
            continue
        index = findfirst(==(field.args[2]), IRTools.arguments(ir))
        (isnothing(index) || index > length(args)) && continue
        P, name = args[index], field.args[3].value
        isconcretetype(P) && hasfield(P, name) || continue
        U = fieldtype(P, name)
        U isa Union && Nothing <: U && isconcretetype(Base.nonnothingtype(U)) || continue
        ir[v] = Expr(:call, capture_type, U, x, op.args[1])
    end
    return nothing
end

# An overloaded getproperty may return a value of a different type.
@inline capture_type(U, x, f) = x isa U ? U : f(x)

"""
    Derivative(op, a, b)
    Derivative(j)

Save the operands of a sum or difference of dependent variables.
For a unary operation use `j.aux` as the second operand. In all other
assignments `Derivative(j)` indicates that the derivative is in `j.rhs`.
"""
struct Derivative{T}
    op::Union{typeof(identity),typeof(+),typeof(-)}
    a::Taylor1{T}
    b::Taylor1{T}
end

Derivative(j::Jet) = Derivative(identity, j.aux, j.aux)

"""
    derivatives!(j, k)

Return the temporary array used to save the operands of the derivatives.
"""
@inline function derivatives!(j::Jet{T}, k) where {T}
    return workspace!(j, k, size(j.rhs), Derivative{T})
end

"""
    derivative(j, k, n, i, l, f, a, b = j.aux)

For `a = x[i]` and `b = x[l]` save the operands of `f(a, b)` only when
indexing the vector returns the expansions themselves. Another method
of `getindex` may return a copy at each order.
"""
@inline derivative(j, k, n, i, l, f::F, args...) where {F} = apply(j, k, n, f, args...)
@inline derivative(j, k, n, i::Int, l::Int, f::Union{typeof(+),typeof(-)}, a, b = j.aux) =
    (Derivative(f, a, b), n)

"""
    assign_derivative!(j, k, n, a, v, i)

Save the operands of the `i`-th derivative in `a` at order zero, or
assign its Taylor expansion to `j.rhs[i]` at each order.
"""
@inline function assign_derivative!(j, k, n, a, v::Derivative, i::Int)
    if iszero(k)
        a[i] = v
        # Mark the entry so that initial_order! can detect a later assignment.
        j.rhs[i] = j.aux
    end
    return j.rhs, n
end

@inline function assign_derivative!(j, k, n, a, v, i)
    if v isa Derivative
        # A method of setindex! may depend on the element type of dx.
        v, n = v.b === j.aux ? apply(j, k, n, v.op, v.a) :
            apply(j, k, n, v.op, v.a, v.b)
    end
    return store!(j, k, n, j.rhs, v, i)
end

"""
    coefficient!(dest, j, d, k, divisor = nothing, deriv = nothing)

Compute the coefficient of order `k` of the derivative `d` in `dest`.
Divide by `k+1` when computing the solution. If `deriv` is supplied,
save the coefficient of the derivative in the same loop.
"""
@inline function coefficient!(dest, j, d::Derivative, k, divisor = nothing, deriv = nothing)
    a = @inbounds d.a.coeffs[k+1].coeffs
    b = d.b === j.aux ? nothing : (@inbounds d.b.coeffs[k+1].coeffs)
    # Select the operation once for all the coefficients in the perturbation.
    return d.op === (+) ? coefficient!(+, dest, a, b, divisor, deriv) :
        coefficient!(-, dest, a, b, divisor, deriv)
end

@inline function coefficient!(f::F, dest, a, b, divisor, deriv) where {F}
    indices = isnothing(b) ? eachindex(dest, a) : eachindex(dest, a, b)
    @inbounds for i in indices
        v = convert(eltype(dest), isnothing(b) ? f(a[i]) : f(a[i], b[i]))
        dest[i] = isnothing(divisor) ? v : v / divisor
        isnothing(deriv) || (deriv[i] = v)
    end
    return nothing
end

"""
    save_time!(j, k, n, t)

If the time may share a coefficient with a derivative, copy the time
at order zero and use the same expansion at higher orders.
"""
@inline function save_time!(j, k, n, t)
    if iszero(k) && !j.direct
        j.time = temporary!(j, k, n+1)
        TS.identity!(j.time, t)
    end
    return j.time
end

# IRTools.@dynamo supplies the argument types of j(k, n, f, args...).
# Retrieve Julia's intermediate representation of f(args...) so that the
# same method is used with or without the macro, including typed arguments.
@dynamo function (j::Jet)(args...)
    # Reuse the transformation for different coefficient types.
    # The generated code is still specialized on the type of j.
    Base.@nospecialize j
    # Only the outer call can return the derivatives in place of the value
    # of f!. Return nothing to evaluate_order! to use the usual method of j.
    derivatives = args[3] === typeof(evaluate_order!)
    derivatives && (args = (args[1], args[2], args[4:end]...))
    meta = IRTools.meta(Tuple{args[3:end]...})
    # Leave Julia's thread pool queries to Julia. The loop itself has
    # a method of Jet and its body belongs to the calling module.
    if meta === nothing || meta.method.module in (Base, Core, Threads)
        derivatives && return :(return nothing)
        call = Expr(:call, [:(args[$i]) for i in 3:length(args)]...)
        return quote
            $(Expr(:meta, :inline))
            ($call, args[2])
        end
    end
    if meta.method.module === TS
        derivatives && return :(return nothing)
        msg = "No Taylor coefficient rule for $(meta.method.name)"
        return :(throw(ArgumentError($msg)))
    end
    ir = IR(meta)
    loop = derivatives && length(IRTools.blocks(ir)) != 1
    loop && !(j <: Jet{<:Taylor1} && args[5] <: Vector) && return :(return nothing)
    f = first(IRTools.arguments(ir))
    inputs = IRTools.arguments(ir)[2:end]
    # Turn f(args...) into (value, n) = apply(j, k, n, f, args...). A local
    # variable lets Julia propagate constant offsets and carry the offset
    # over loop iterations and branches without changing their control flow.
    n = IRTools.Slot(gensym(:offset), Int)
    start = IRTools.argument!(ir; at=1)
    k = IRTools.argument!(ir; at=1)
    init = pushfirst!(ir, Expr(:(=), n, start))

    # Look for v = f(x, y) immediately followed by a[i] = v. Count uses
    # of a other than reading its elements. Passing a to a helper or
    # assigning at a second site prevents the use of a[i] as a destination.
    uses = IRTools.Inner.usecounts(ir)
    if loop
        entries = Dict{Variable,Union{Int,Variable}}()
        saved = Dict{Variable,NTuple{2,Union{Int,Variable}}}()
        writes = 0
    end
    array_uses = copy(uses)
    fields = Dict{Variable,QuoteNode}()
    targets = Dict{Variable,Tuple{Variable,Union{Int,Variable},Variable}}()
    for block in IRTools.blocks(ir)
        rhs = nothing
        for (v, st) in block
            if IRTools.isexpr(st.expr, :new)
                capture_types!(ir, st.expr, args, uses)
            elseif IRTools.isexpr(st.expr, :call)
                op = st.expr.args
                if op[1] === GlobalRef(Core, :getfield) && length(op) == 3 &&
                        op[2] === f && op[3] isa QuoteNode && isconcretetype(args[3]) &&
                        !ismutabletype(args[3])
                    fields[v] = op[3]
                elseif op[1] === GlobalRef(Base, :getindex) && length(op) == 3 && op[2] isa Variable
                    array_uses[op[2]] -= 1
                    if loop && op[2] === inputs[2] && op[3] isa Union{Int,Variable}
                        entries[v] = op[3]
                    end
                elseif loop && op[1] === GlobalRef(Base, :setindex!) && length(op) == 4 &&
                        op[2] === inputs[1] && !haskey(uses, v)
                    # In dx[n+i] = -x[i] the index n+i may be computed
                    # after the negation. Follow the single use of the result.
                    writes += 1
                    a = op[3]
                    if a isa Variable && get(uses, a, 0) == 1 && haskey(ir, a) &&
                            IRTools.block(ir, a) == block
                        ex = ir[a].expr
                        if IRTools.isexpr(ex, :call) && length(ex.args) in (2, 3) &&
                                ex.args[1] isa GlobalRef && ex.args[1].name in (:+, :-)
                            left = get(entries, ex.args[2], nothing)
                            right = length(ex.args) == 2 ? 0 : get(entries, ex.args[3], nothing)
                            if !isnothing(left) && !isnothing(right)
                                saved[a] = (left, right)
                            end
                        end
                    end
                elseif op[1] === GlobalRef(Base, :setindex!) && length(op) == 4 &&
                        op[2] isa Variable && rhs !== nothing && op[3] === rhs &&
                        op[4] isa Union{Int,Variable} && op[4] !== rhs && !haskey(uses, v)
                    targets[rhs] = (op[2], op[4], v)
                end
            end
            rhs = v
        end
    end
    if derivatives
        # Exclude reading dx or passing it to another function.
        dx = first(inputs)
        if loop
            !isempty(saved) && writes == get(uses, dx, 0) || return :(return nothing)
            buf = pushfirst!(ir, Expr(:call, GlobalRef(@__MODULE__, :derivatives!), IRTools.self, k))
        else
            # For f!(dx, x, p, t...) the last argument is a tuple. Keep
            # the derivatives in j.rhs until all orders have been computed.
            j <: Jet{<:Taylor1} && meta.method.isva && return :(return nothing)
            # A tuple requires a single assignment to each index in 1:d.
            outputs = Dict(i => v for (a, i, v) in values(targets) if a === dx && i isa Int)
            isempty(outputs) && return :(return nothing)
            length(outputs) == get(uses, dx, 0) || return :(return nothing)
            all(haskey(outputs, i) for i in 1:length(outputs)) || return :(return nothing)
        end
        # Respect a more specific method of Jet for f!, e.g., @order_zero.
        rule = IRTools.meta(Tuple{j, args...})
        rule !== nothing && rule.method.sig === Tuple{Jet,Vararg{Any}} || return :(return nothing)
    end
    results = Dict{Variable,Variable}()
    checked = Dict{QuoteNode,Variable}()
    for (v, st) in ir
        IRTools.isexpr(st.expr, :call) || continue
        operands = st.expr.args
        # Leave the construction of closures to Julia. A threaded loop
        # can capture a parameter of a union type. Passing it through j
        # to determine its type can allocate at every order.
        operands[1] === capture_type && continue
        loop && v === buf && continue
        if operands[1] isa GlobalRef && operands[1].mod === Core &&
                operands[1].name in (:apply_type, :typeof, :_typeof_captured_variable, :ifelse)
            continue
        end
        # Core operations such as getfield already have inline methods.
        # Going through apply here can lose the type of the offset inside
        # a function with captured variables.
        # Julia passes f itself to the method for keyword arguments.
        # Let Julia decide whether to inline a call that forwards all
        # arguments unchanged. For floating-point coefficients, inline
        # another method of f if the arguments change. In jet transport
        # this can compile a large system twice with little gain.
        direct = (operands[1] isa GlobalRef && operands[1].mod === Core) ||
            f in operands || isequal(@view(operands[2:end]), inputs) ||
            (!(j <: Jet{<:AbstractFloat}) &&
                operands[1] === GlobalRef(meta.method.module, meta.method.name))
        call = direct ? Expr(:call, IRTools.self, k, n, operands...) :
            Expr(:call, apply, IRTools.self, k, n, operands...)
        if loop && haskey(saved, v)
            call = Expr(:call, GlobalRef(@__MODULE__, :derivative), IRTools.self, k, n,
                saved[v]..., operands...)
        elseif loop && operands[1] === GlobalRef(Base, :setindex!) && operands[2] === dx
            call = Expr(:call, GlobalRef(@__MODULE__, :assign_derivative!), IRTools.self, k, n,
                buf, operands[3:end]...)
        elseif derivatives && operands[1] === GlobalRef(Base, :setindex!) && operands[2] === dx
            call = Expr(:call, expansion!, IRTools.self, k, n, operands[3])
        elseif length(operands) == 3 && haskey(targets, v) &&
                array_uses[targets[v][1]] == 1 && haskey(results, targets[v][1])
            a, i, assignment = targets[v]
            call = Expr(:call, assign_binary!, IRTools.self, k, n, results[a], i, operands...)
            ir[assignment] = nothing
        elseif length(operands) == 3 && operands[1] isa GlobalRef &&
                operands[1].name in (:+, :-)
            left, right = map((operands[2], operands[3])) do x
                if haskey(results, x) && uses[x] == 1 &&
                        IRTools.block(ir, x) == IRTools.block(ir, v)
                    return results[x]
                end
            end
            if !isnothing(left) || !isnothing(right)
                call = Expr(:call, GlobalRef(@__MODULE__, :combine), IRTools.self, k, n,
                    operands..., left, right)
            end
        elseif operands[1] === GlobalRef(Base, :setindex!) && length(operands) >= 3 &&
                haskey(results, operands[2])
            # Only assignments need to know where the array came from.
            # Helpers still receive the array itself.
            if haskey(fields, operands[2])
                # A captured array is the same on each iteration of the loop.
                field = fields[operands[2]]
                ok = get!(checked, field) do
                    i = length(checked) + 1
                    pushfirst!(ir, Expr(:call, writable, IRTools.self, f, field, i))
                end
                call = Expr(:call, assign_captured!, IRTools.self, k, n, ok, operands[2:end]...)
            else
                call = Expr(:call, assign!, IRTools.self, k, n, results[operands[2]],
                    operands[3:end]...)
            end
        end
        pair = insert!(ir, v, call)
        results[v] = pair
        # The result of a call may have an unknown type, for example
        # when a threaded loop captures a parameter which can be nothing.
        # The offset is always an Int, also for the calls that follow.
        offset = insert!(ir, v, Expr(:call, Core.getfield, pair, 2))
        insert!(ir, v, Expr(:(=), n, Expr(:call, Core.typeassert, offset, Int)))
        ir[v] = Expr(:call, Core.getfield, pair, 1)
    end
    for b in IRTools.blocks(ir), br in IRTools.branches(b)
        IRTools.isreturn(br) || continue
        value = br.args[1]
        if loop
            value = buf
        elseif derivatives
            value = push!(b, Expr(:call, Core.tuple, (outputs[i] for i in 1:length(outputs))...))
        end
        br.args[1] = push!(b, Expr(:call, Core.tuple, value, n))
    end
    if derivatives && !loop && j <: Jet{<:Taylor1} && get(uses, last(inputs), 0) > 0
        # A coefficient of t may also occur in dx. A tuple writes dx at
        # each order, so keep the time in the first temporary expansion.
        t = last(inputs)
        time = pushfirst!(ir, nothing)
        IRTools.prewalk!(v -> v === t ? time : v, ir)
        ir[time] = Expr(:call, GlobalRef(@__MODULE__, :save_time!), IRTools.self, k, start, t)
        ir[init] = Expr(:(=), n, Expr(:call, +, start, 1))
    end
    derivatives && IRTools.argument!(ir; at=3) # evaluate_order!
    return ir
end

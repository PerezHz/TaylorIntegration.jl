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

# IRTools.@dynamo supplies the argument types of j(k, n, f, args...).
# Retrieve Julia's intermediate representation of f(args...) so that the
# same method is used with or without the macro, including typed arguments.
@dynamo function (j::Jet)(args...)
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
    derivatives && length(IRTools.blocks(ir)) != 1 && return :(return nothing)
    f = first(IRTools.arguments(ir))
    inputs = IRTools.arguments(ir)[2:end]
    # Turn f(args...) into (value, n) = apply(j, k, n, f, args...). A local
    # variable lets Julia propagate constant offsets and carry the offset
    # over loop iterations and branches without changing their control flow.
    n = IRTools.Slot(gensym(:offset), Int)
    start = IRTools.argument!(ir; at=1)
    k = IRTools.argument!(ir; at=1)
    pushfirst!(ir, Expr(:(=), n, start))

    # Look for v = f(x, y) immediately followed by a[i] = v. Count uses
    # of a other than reading its elements. Passing a to a helper or
    # assigning at a second site prevents the use of a[i] as a destination.
    uses = IRTools.Inner.usecounts(ir)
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
        # Each use of dx must be a single assignment to a different index
        # in 1:d. This excludes reading dx or passing it to another function.
        dx = first(inputs)
        outputs = Dict(i => v for (a, i, v) in values(targets) if a === dx && i isa Int)
        isempty(outputs) && return :(return nothing)
        length(outputs) == get(uses, dx, 0) || return :(return nothing)
        all(haskey(outputs, i) for i in 1:length(outputs)) || return :(return nothing)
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
        if derivatives && operands[1] === GlobalRef(Base, :setindex!) && operands[2] === dx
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
                call = Expr(:call, combine, IRTools.self, k, n, operands..., left, right)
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
        if derivatives
            value = push!(b, Expr(:call, Core.tuple, (outputs[i] for i in 1:length(outputs))...))
        end
        br.args[1] = push!(b, Expr(:call, Core.tuple, value, n))
    end
    derivatives && IRTools.argument!(ir; at=3) # evaluate_order!
    return ir
end

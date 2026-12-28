# This file is part of the TaylorIntegration.jl package; MIT licensed

"""
    apply(j, k, n, f, args...)

Evaluate `f(args...)` at order `k`, starting with `n` temporary Taylor
expansions already in use. Inlining the call allows Julia to combine
successive increments of `n`, including those in other functions.
"""
@inline apply(j, k, n, f::F, args...) where {F} = @inline j(k, n, f, args...)

"""
    (j::Jet)(k, n, Core._apply_iterate, iter, f, args...)

Use the same method of `apply` when the arguments of a call include
the elements of a tuple or an array, as in `f(x, a...)`.
"""
@inline function (j::Jet)(k, n::Int, ::typeof(Core._apply_iterate), iter, f, args...)
    return Core._apply_iterate(iter, apply, (j, k, n, f), args...)
end

"""
    j(k, n, Threads.threading_run, body, static)

Use the same temporary expansions for each group of iterations of a
`Threads.@threads` loop at successive orders. Julia passes the index of
the group to `body`. The thread executing it can change between orders.
Each call to the loop, including a call within another loop, has its own
array of auxiliary variables and counts of temporary expansions and arrays.
"""
function (j::Jet)(k, n::Int, ::typeof(Threads.threading_run), body::F, static::Bool) where {F}
    nt = Threads.threadpoolsize()
    if nt == 1 && Threads.threadpool() === :default
        return @noinline j(k, n, body, 1)
    end
    tasks = workspace!(j, k, (nt,), Tuple{typeof(j),NTuple{3,Int}})
    Threads.threading_run(static) do i
        if iszero(k) && !isassigned(tasks, i)
            tasks[i] = (Jet(j.time, j.rhs, j.aux, j), (0, 0, 0))
        end
        local_jet, count = tasks[i]
        iszero(k) && reset!(local_jet, j.time)
        local_jet.used = local_jet.ntime = 0
        _, m = @noinline local_jet(k, 0, body, i)
        used = (m, local_jet.used, local_jet.ntime)
        check_count(k, used, count)
        iszero(k) && (tasks[i] = (local_jet, used))
        return nothing
    end
    return nothing, n
end

# The greedy scheduler distributes iterations through a channel. An iteration
# can then use a different expansion at the next order. Stop before starting
# the task which fills the channel.
function (j::Jet)(k, n::Int, ::typeof(Core.kwcall), kw::NamedTuple, ::Type{<:Channel},
        f::Function, size::Integer)
    throw(ArgumentError("Use the default or static schedule for threaded loops"))
end

# IRTools.@dynamo supplies the argument types of j(k, n, f, args...).
# Retrieve Julia's intermediate representation of f(args...) so that the
# same method is used with or without the macro, including typed arguments.
@dynamo function (j::Jet)(args...)
    meta = IRTools.meta(Tuple{args[3:end]...})
    if meta === nothing || meta.method.module in (Base, Core)
        call = Expr(:call, [:(args[$i]) for i in 3:length(args)]...)
        return quote
            $(Expr(:meta, :inline))
            ($call, args[2])
        end
    end
    if meta.method.module === TS
        msg = "No Taylor coefficient rule for $(meta.method.name)"
        return :(throw(ArgumentError($msg)))
    end
    ir = IR(meta)
    f = first(IRTools.arguments(ir))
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
            if IRTools.isexpr(st.expr, :call)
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
    results = Dict{Variable,Variable}()
    checked = Dict{QuoteNode,Variable}()
    for (v, st) in ir
        IRTools.isexpr(st.expr, :call) || continue
        operands = st.expr.args
        # Type construction needs no Taylor coefficients. Splatting the
        # arguments through apply can lose the type of a closure when
        # it captures many variables.
        operands[1] === GlobalRef(Core, :apply_type) && continue
        # Core operations such as getfield already have inline methods.
        # Going through apply here can lose the type of the offset inside
        # a function with captured variables.
        # Julia passes f itself to the method for keyword arguments.
        direct = (operands[1] isa GlobalRef && operands[1].mod === Core) || f in operands
        call = direct ? Expr(:call, IRTools.self, k, n, operands...) :
            Expr(:call, apply, IRTools.self, k, n, operands...)
        if length(operands) == 3 && haskey(targets, v) &&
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
                    pushfirst!(ir, Expr(:call, writable, IRTools.self, f, field))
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
        br.args[1] = push!(b, Expr(:call, Core.tuple, br.args[1], n))
    end
    return ir
end

# This file is part of the TaylorIntegration.jl package; MIT licensed

"""
    capture_types!(ir, body, args)

Use the declared type of an optional parameter captured by a threaded
loop. Otherwise the type of the loop body can depend on the value of
the parameter at each order.
"""
function capture_types!(ir, body, args)
    # Threads.@threads constructs a function with a keyword argument
    # and a second function holding the range and the captured values.
    definition(v) = v isa Variable && haskey(ir, v) ? ir[v].expr : nothing
    outer = definition(body)
    IRTools.isexpr(outer, :new) && length(outer.args) == 2 || return
    inner = definition(outer.args[2])
    IRTools.isexpr(inner, :new) || return
    ctor = definition(first(inner.args))
    IRTools.isexpr(ctor, :call) && ctor.args[1] === GlobalRef(Core, :apply_type) || return
    for v in @view ctor.args[3:end]
        op = definition(v)
        IRTools.isexpr(op, :call) && length(op.args) == 2 &&
            op.args[1] in (GlobalRef(Core, :typeof), GlobalRef(Core, :_typeof_captured_variable)) ||
            continue
        x = op.args[2]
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
    order_zero_only(f)

Return `true` only if all the methods of `Jet` for `f` compute all orders
at order zero without using temporary expansions or arrays, and do
nothing at higher orders. By default evaluate `f` at each order.
"""
order_zero_only(f) = false

"""
    order_zero_loop(body)

Check whether the body of a `Threads.@threads` loop consists of a single
call to a function with an `order_zero_only` rule. The arguments can
include values captured by the loop, the loop index and entries of a
vector of indices. In all other cases evaluate the loop at every order.
"""
function order_zero_loop end

@dynamo function order_zero_loop(args...)
    F = only(args)
    no = :(return false)
    fieldcount(F) == 1 || return no
    G = fieldtype(F, 1)
    isconcretetype(G) && G <: Function || return no
    # Julia calls the inner function with onethread, the outer function
    # and the index of the group of iterations.
    ir = IR(G, Bool, F, Int)
    (isnothing(ir) || isempty(ir)) && return no
    self = first(IRTools.arguments(ir))
    range, st = first(ir)
    IRTools.isexpr(st.expr, :call) || return no
    r = st.expr.args
    length(r) == 3 && r[1] === GlobalRef(Core, :getfield) &&
        r[2] === self && r[3] isa QuoteNode || return no
    hasfield(G, r[3].value) || return no
    fieldtype(G, r[3].value) <: Union{Base.OneTo{Int},UnitRange{Int}} || return no

    # The first getindex reads the loop index. Require the call and
    # the following iterate to be in the same block, without branches.
    iterator = index = target = nothing
    indices = :(getfield(getfield(args[1], 1), $(r[3])))
    captures = Dict{Variable,QuoteNode}()
    bounds = true
    for (v, st) in ir
        if isnothing(index)
            IRTools.isexpr(st.expr, :call) || continue
            op = st.expr.args
            if op[1] === GlobalRef(Base, :iterate) && length(op) == 2
                iterator = op[2]
            end
            op[1] === GlobalRef(Base, :getindex) || continue
            length(op) == 3 && op[2] === range && iterator isa Variable || return no
            index = v
            continue
        end
        IRTools.block(ir, index) == IRTools.block(ir, v) || return no
        IRTools.isexpr(st.expr, :call) || return no
        op = st.expr.args
        if !isnothing(target)
            op[1] === GlobalRef(Base, :iterate) && length(op) == 3 &&
                op[2] === iterator || return no
            # An empty loop need not resolve the name of the function.
            return :(!isempty($indices) && order_zero_only($target) && $bounds)
        elseif op[1] === GlobalRef(Core, :getfield) && length(op) == 3 &&
                op[2] === self && op[3] isa QuoteNode
            captures[v] = op[3]
        elseif op[1] === GlobalRef(Base, :getindex) && length(op) == 3 &&
                op[3] === index && haskey(captures, op[2])
            field = captures[op[2]]
            hasfield(G, field.value) && fieldtype(G, field.value) === Vector{Int} || return no
            # An index vector may have been resized since order zero.
            a = :(getfield(getfield(args[1], 1), $field))
            bounds = :($bounds && checkbounds(Bool, $a, $indices))
        elseif op[1] isa GlobalRef
            target = op[1]
        else
            return no
        end
    end
    return no
end

"""
    wait_for(worker, ready)

Wait for the next group of iterations or for its completion. Yield to
other tasks if the two tasks share a thread or the wait is long.
"""
@inline function wait_for(worker, ready)
    # Short loops can finish in less time than it takes to yield.
    # Allow garbage collection even while waiting for another thread.
    for _ in 1:16384
        (@atomic :acquire worker.ready) == ready && return nothing
        GC.safepoint()
    end
    while (@atomic :acquire worker.ready) != ready
        # A task that threw an exception cannot signal completion.
        !ready && istaskdone(worker.task) && return nothing
        yield()
    end
    return nothing
end

"""
    run_loop(worker, i)
    run_loop(loop, i)

Execute group `i` of each loop until the end of the call to `jetcoeffs!`.
Report errors to the calling task so it can wait for the other groups.
"""
@noinline run_loop(loop::Vector, i) = loop[1](i)

function run_loop(worker::Worker, i)
    while true
        wait_for(worker, true)
        loop = worker.loop
        isnothing(loop) && return nothing
        run_loop(loop, i)
        # Publish the entries written by this group before the calling
        # task reads them or changes the loop body.
        @atomic :release worker.ready = false
    end
end

"""
    with_workers(f, j)

Allow the first threaded loop of the step to start the tasks. Stop
and wait for all of them before returning, also in case of an error.
The evaluation at order zero during allocation does not use these tasks.
"""
function with_workers(f::F, j) where {F}
    j.in_step = true
    try
        return f()
    finally
        j.in_step = false
        workers = j.workers
        if !isnothing(workers)
            for worker in workers
                isnothing(worker.task) && continue
                wait_for(worker, false)
                worker.loop = nothing
                @atomic :release worker.ready = true
            end
            for worker in workers
                task = worker.task
                isnothing(task) && continue
                # Failed tasks are reported by the threaded loop.
                istaskdone(task) || wait(task)
                @atomic worker.ready = false
                worker.task = nothing
            end
        end
    end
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
    skip = !iszero(k) && order_zero_loop(body)
    if nt == 1 && Threads.threadpool() === :default
        skip && return nothing, n
        return @noinline j(k, n, body, 1)
    end
    tasks = workspace!(j, k, (nt,), Tuple{typeof(j),NTuple{3,Int}})
    function group(i)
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
    # Only the outermost loops can share the same tasks. Julia assigns
    # the tasks of a static loop to specific threads.
    if static && !isnothing(j.parent)
        error("Nested static loops are not supported")
    end
    if static || !j.in_step
        skip || Threads.threading_run(group, static)
        return nothing, n
    end
    # Visit both temporary arrays also when skipping the loop so that
    # subsequent calls use the same arrays at every order.
    loop = workspace!(j, k, (0,), typeof(group))
    skip && return nothing, n
    workers = j.workers
    if isnothing(workers)
        workers = j.workers = [Worker() for _ in 1:nt]
    end
    if isnothing(workers[end].task)
        # On the default thread pool the calling task runs group 1.
        first = Threads.threadpool() === :default ? 2 : 1
        for i in first:nt
            worker = workers[i]
            worker.task = Threads.@spawn :default run_loop(worker, i)
        end
    end
    # The loop can capture different values at each order. Store it once
    # in a vector of its own type, avoiding a copy for each worker. Empty
    # the vector afterwards so the cache does not retain these values.
    push!(loop, group)
    try
        for worker in workers
            isnothing(worker.task) && continue
            # The acquire in wait_for makes the new loop body visible.
            worker.loop = loop
            @atomic :release worker.ready = true
        end
        isnothing(workers[1].task) && group(1)
    finally
        for worker in workers
            wait_for(worker, false)
        end
        empty!(loop)
    end
    for worker in workers
        task = worker.task
        !isnothing(task) && istaskfailed(task) && throw(TaskFailedException(task))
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

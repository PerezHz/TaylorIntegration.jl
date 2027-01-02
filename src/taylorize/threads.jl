# This file is part of the TaylorIntegration.jl package; MIT licensed

"""
    order_zero_loop(body, i)

Check whether the loop in `body(i)` consists of a single
call with an `order_zero_only` rule or an evaluation of a Taylor solution.
The arguments can include values captured by the loop, the loop index
and entries of a vector of indices. In all other cases evaluate the loop
at every order.
"""
function order_zero_loop end

@dynamo function order_zero_loop(args...)
    F = first(args)
    no = :(return false)
    ir = IR(args...)
    (isnothing(ir) || isempty(ir)) && return no
    inputs = IRTools.arguments(ir)
    self = first(inputs)
    range, st = first(ir)
    IRTools.isexpr(st.expr, :call) || return no
    r = st.expr.args
    length(r) == 3 && r[1] === GlobalRef(Core, :getfield) &&
        r[2] === self && r[3] isa QuoteNode || return no
    hasfield(F, r[3].value) || return no
    T = fieldtype(F, r[3].value)
    captured = :(getfield(args[1], $(r[3])))
    # A method with a default keyword argument can simply pass its
    # arguments to another function. Follow only this call, leaving the
    # number and order of the captured variables to Julia.
    if T <: Function && length(ir) == 2 && length(IRTools.blocks(ir)) == 1
        _, (_, call) = ir
        IRTools.isexpr(call.expr, :call) || return no
        op = call.expr.args
        length(op) == length(args) + 2 && op[1] === range &&
            op[2] isa Bool && op[3:end] == inputs || return no
        return :(order_zero_loop($captured, $(op[2]), args...))
    end
    T <: Union{Base.OneTo{Int},UnitRange{Int}} || return no
    indices = captured

    # The first getindex reads the loop index. Require the call and
    # the following iterate to be in the same block, without branches.
    iterator = index = target = nothing
    captures = Dict{Variable,Union{Nothing,QuoteNode}}()
    update = false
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
            captures[v] = nothing
            continue
        end
        IRTools.block(ir, index) == IRTools.block(ir, v) || return no
        IRTools.isexpr(st.expr, :call) || return no
        op = st.expr.args
        if !isnothing(target)
            op[1] === GlobalRef(Base, :iterate) && length(op) == 3 &&
                op[2] === iterator || return no
            # An empty loop need not resolve the name of the function.
            return :(!isempty($indices) && (order_zero_only($target) || $update) && $bounds)
        elseif op[1] === GlobalRef(Core, :getfield) && length(op) == 3 &&
                op[2] === self && op[3] isa QuoteNode
            captures[v] = op[3]
        elseif op[1] === GlobalRef(Base, :getindex) && length(op) == 3 &&
                op[3] === index && haskey(captures, op[2])
            field = captures[op[2]]
            field isa QuoteNode || return no
            captures[v] = nothing
            hasfield(F, field.value) && fieldtype(F, field.value) === Vector{Int} || return no
            # An index vector may have been resized since order zero.
            a = :(getfield(args[1], $field))
            bounds = :($bounds && checkbounds(Bool, $a, $indices))
        elseif op[1] isa GlobalRef
            target = op[1]
            # Only the types are needed. Avoid copying the captured
            # arrays and the other fields of the buffer at each order.
            if length(op) >= 4 && all(x -> haskey(captures, x), op[2:end])
                types = map(op[2:end]) do x
                    field = captures[x]
                    isnothing(field) ? Int : fieldtype(F, field.value)
                end
                # An optional buffer can be captured with its declared
                # type. Skip the loop only when the buffer is present.
                B = first(types)
                if Nothing <: B && isconcretetype(Base.nonnothingtype(B))
                    types[1] = Base.nonnothingtype(B)
                    present = :(getfield(args[1], $(captures[op[2]])) !== nothing)
                else
                    present = true
                end
                if all(isconcretetype, types)
                    update = :($present && solution_update($target, $(Tuple{types...})))
                end
            end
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
    for _ in 1:2
        for _ in 1:16384
            (@atomic :acquire worker.ready) == ready && return nothing
            GC.safepoint()
        end
        # An interactive caller waits for all the groups on the default
        # thread pool. Give them one more chance to finish before yielding.
        (ready || Threads.threadpool() !== :interactive) && break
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
        j.worker_scope = nothing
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
                # The last loop has already finished. Give the worker
                # time to return before yielding the calling task.
                for _ in 1:256
                    istaskdone(task) && break
                    GC.safepoint()
                end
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
`Threads.@threads` loop at successive orders. The thread executing a
group can change between orders.
Each call to the loop, including a call within another loop, has its own
array of auxiliary variables and counts of temporary expansions and arrays.
"""
function (j::Jet)(k, n::Int, run::typeof(Threads.threading_run), body::F, static::Bool) where {F}
    # Threads.@threads calls the internal Julia function run(body, static).
    # It calls body(i) once for each group i in the default thread pool.
    nt = Threads.threadpoolsize(:default)
    skip = !iszero(k) && order_zero_loop(body, 1)
    if nt == 1 && Threads.threadpool() === :default
        skip && return nothing, n
        return @noinline j(k, n, body, 1)
    end
    iszero(k) && (j.nouter = n)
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
        skip || run(group, static)
    else
        # Visit both temporary arrays even when skipping the loop.
        loop = workspace!(j, k, (0,), typeof(group))
        skip || run_loop(j, group, loop, nt)
    end
    # A delayed evaluation after the loop may need expansions constructed
    # inside it. Collect them only after all the groups have finished.
    if iszero(k)
        for (local_jet, count) in tasks
            # A later call may use an entry of a temporary array as its
            # destination, also when the entry came from a nested loop.
            iszero(count[1]) || push!(j.finished, (local_jet, count[1]))
            append!(j.finished, local_jet.finished)
            for id in local_jet.written
                remember!(j, id)
            end
            append!(j.complete, local_jet.complete)
            j.shifts === j.complete || append!(j.shifts, local_jet.shifts)
        end
    end
    return nothing, n
end

"""
    run_loop(j, group, loop, nt)

Run the `nt` groups of iterations using the tasks of the current step.
"""
@inline function run_loop(j::Jet, group::F, loop, nt) where {F}
    # Inlining this part of the threaded loop reduces compilation time
    # for large systems of equations.
    workers = j.workers
    if isnothing(workers)
        workers = j.workers = [Worker() for _ in 1:nt]
    end
    # Tasks inherit scoped values when they are created. Let Julia start
    # new tasks if a subsequent loop runs in a different scope.
    scope = @static isdefined(Core, :current_scope) ? Core.current_scope() : nothing
    if isnothing(workers[end].task)
        j.worker_scope = scope
        # On the default thread pool the calling task runs group 1.
        first = Threads.threadpool() === :default ? 2 : 1
        for i in first:nt
            worker = workers[i]
            worker.task = Threads.@spawn :default run_loop(worker, i)
        end
    elseif scope !== j.worker_scope
        Threads.threading_run(group, false)
        return nothing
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
    return nothing
end

# The greedy scheduler distributes iterations through a channel. An iteration
# can then use a different expansion at the next order. Stop before starting
# the task which fills the channel.
function (j::Jet)(k, n::Int, ::typeof(Core.kwcall), kw::NamedTuple, ::Type{<:Channel},
        f::Function, size::Integer)
    throw(ArgumentError("Use the default or static schedule for threaded loops"))
end

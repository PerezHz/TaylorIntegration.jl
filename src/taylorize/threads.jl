# This file is part of the TaylorIntegration.jl package; MIT licensed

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
    if nt == 1 && Threads.threadpool() === :default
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
        Threads.threading_run(group, static)
        return nothing, n
    end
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
    loop = workspace!(j, k, (0,), typeof(group))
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

# This file is part of the TaylorIntegration.jl package; MIT licensed

using TaylorIntegration, BenchmarkTools, Printf
const TI = TaylorIntegration

module Parsed
import TaylorIntegration: @taylorize_legacy as @taylorize
end

# Use the same equations for the two macros and for the default method.
for (name, mod) in ((:parsed!, Parsed), (:threaded!, TI))
    @eval $mod.@taylorize function $name(dx, x, p, t)
        Threads.@threads for i in eachindex(x)
            dx[i] = sin(x[i]) * cos(x[i] + t) - x[i]^2
        end
        return nothing
    end
end

TI.TaylorizeIR.@taylorize function serial!(dx, x, p, t)
    for i in eachindex(x)
        dx[i] = sin(x[i]) * cos(x[i] + t) - x[i]^2
    end
    return nothing
end

@show VERSION Threads.threadpoolsize() Threads.threadpool() pathof(TI)
println("Median time per call to jetcoeffs! after compilation")
println("order  variables  method      time (μs)       bytes  allocations")
degrees = "--orders" in ARGS ? (4, 16, 32) : (16,)
for degree in degrees, size in (16, 2048)
    x0 = collect(range(0.1, 0.9, length=size))
    ref = TI.init_expansions(0.0, x0, degree)
    TI.jetcoeffs!(serial!, ref..., similar(ref[2]), nothing)
    variants = (parsed!, serial!, threaded!)
    for f in ("--reverse" in ARGS ? reverse(variants) : variants)
        args = TI.init_expansions(0.0, x0, degree)
        rv = TI._allocate_jetcoeffs!(Val(f), args..., nothing)
        @assert rv isa (f === parsed! ? TI.RetAlloc : TI.TaylorizeIR.Jet)
        TI.jetcoeffs!(Val(f), args..., nothing, rv)
        @assert args[2] == ref[2]
        @assert all(a[0:degree-1] == b[0:degree-1] for (a, b) in zip(args[3], ref[3]))
        trial = @benchmark TI.jetcoeffs!(Val($f), $args..., nothing, $rv) samples=501 evals=1 seconds=1
        stats = median(trial)
        @assert args[2] == ref[2]
        @printf("%5d  %9d  %-10s %10.2f %11d %12d\n", degree, size, f,
            stats.time/1000, stats.memory, stats.allocs)
    end
end

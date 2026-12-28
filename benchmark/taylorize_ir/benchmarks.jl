# This file is part of the TaylorIntegration.jl package; MIT licensed

using BenchmarkTools, Logging, Printf
import IRTools
include("problems.jl")

# Keep compilation and cache construction out of the integration timings.
function measure(f::F, x, p, tf) where {F}
    cache = TI.init_cache(Val(false), 0.0, x, 1000, 28, f, p)
    @assert cache.parse_eqs === Val(f !== Parsed.nested!)
    sol = taylorinteg!(Val(false), f, x, 0.0, tf, 1e-18, cache, p;
        copy_solution = Val(false))
    @assert last(sol.t) == tf
    setup = @benchmark TI.init_cache(Val(false), 0.0, $x, 1000, 28, $f, $p) samples=101 evals=1 seconds=0.5
    solve = @benchmark taylorinteg!(Val(false), $f, $x, 0.0, $tf, 1e-18, $cache, $p;
        copy_solution = Val(false)) samples=2001 evals=1 seconds=1
    return (; sol, setup = median(setup), solve = median(solve))
end

@show VERSION Threads.nthreads() pkgversion(TI) pkgversion(TI.TaylorSeries) pkgversion(IRTools)
println("Medians in μs. Each pair is current @taylorize / TaylorizeIR.@taylorize.")
println("The current macro falls back to generic integration for the nested equations.")
println("problem          steps      init μs       init bytes        solve μs      allocations   ratio")
for (label, f, g, x, p, tf) in problems()
    # Suppress the expected warning only for the current macro's fallback.
    # Warming the cache also checks that this is the only fallback.
    reverse_order = "--reverse" in ARGS
    measurements = map(reverse_order ? (g, f) : (f, g)) do rhs
        with_logger(rhs === Parsed.nested! ? NullLogger() : current_logger()) do
            measure(rhs, x, p, tf)
        end
    end
    a, b = reverse_order ? reverse(measurements) : measurements
    @assert a.sol.t == b.sol.t && a.sol.x == b.sol.x
    @printf("%-16s %4d %7.2f/%6.2f %7d/%7d %8.2f/%7.2f %7d/%2d %8.3f\n",
        label, length(a.sol.t)-1, a.setup.time/1000, b.setup.time/1000,
        a.setup.memory, b.setup.memory, a.solve.time/1000, b.solve.time/1000,
        a.solve.allocs, b.solve.allocs, b.solve.time / a.solve.time)
    flush(stdout)
end

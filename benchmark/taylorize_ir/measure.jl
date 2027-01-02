# This file is part of the TaylorIntegration.jl package; MIT licensed

using BenchmarkTools, Logging, Printf
import IRTools

# Keep compilation and cache construction out of the integration timings.
function measure(f::F, x, p, tf, order, abstol) where {F}
    cache = TI.init_cache(Val(false), 0.0, x, 1000, order, f, p)
    specialized = cache.parse_eqs === Val(true)
    sol = taylorinteg!(Val(false), f, x, 0.0, tf, abstol, cache, p;
        copy_solution = Val(false))
    @assert last(sol.t) == tf
    setup = @benchmark TI.init_cache(Val(false), 0.0, $x, 1000, $order, $f, $p) samples=101 evals=1 seconds=0.5
    solve = @benchmark taylorinteg!(Val(false), $f, $x, 0.0, $tf, $abstol, $cache, $p;
        copy_solution = Val(false)) samples=2001 evals=1 seconds=1
    tmp = if hasproperty(cache.rv, :times) && cache.rv.times !== cache.rv.tmp
        string(length(cache.rv.tmp) + length(cache.rv.times))
    elseif hasproperty(cache.rv, :tmp)
        string(length(cache.rv.tmp))
    else
        "-"
    end
    return (; sol, specialized, ir = cache.rv isa TaylorizeIR.Jet, tmp, setup = median(setup), solve = median(solve))
end

@show VERSION Threads.nthreads() pkgversion(TI) pkgversion(TI.TaylorSeries) pkgversion(IRTools)
println("Times in μs. Ratios are relative to the first method for each problem.")
println("An asterisk marks fallback to generic integration.")
println("problem          method     steps    tmp    init μs  init bytes    solve μs  allocations   ratio")
function compare(label, variants, x, p, tf; order=28, abstol=1e-18, parsed=true)
    reverse_order = "--reverse" in ARGS
    functions = values(variants)
    trials = map(reverse_order ? reverse(functions) : functions) do rhs
        with_logger(rhs === variants.ir ? current_logger() : NullLogger()) do
            measure(rhs, x, p, tf, order, abstol)
        end
    end
    results = reverse_order ? reverse(trials) : trials
    ref = first(results)
    @assert ref.specialized == parsed && !ref.ir
    @assert last(results).specialized && last(results).ir
    for (name, result) in zip(keys(variants), results)
        (; sol, specialized, tmp, setup, solve) = result
        @assert sol.t == ref.sol.t && sol.x == ref.sol.x
        method = specialized ? string(name) : string(name, '*')
        @printf("%-16s %-9s %5d %6s %10.2f %11d %11.2f %12d %7.3f\n",
            label, method, length(sol.t)-1, tmp, setup.time/1000, setup.memory,
            solve.time/1000, solve.allocs, solve.time / ref.solve.time)
    end
    flush(stdout)
    return last(results).sol
end

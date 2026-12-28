# This file is part of the TaylorIntegration.jl package; MIT licensed

using BenchmarkTools, Printf, TaylorIntegration
const TI = TaylorIntegration
import TaylorIntegration: TaylorizeIR
include("de430_model.jl")

module Previous
if haskey(ENV, "TAYLORIZE_IR_BASELINE")
    baseline = abspath(ENV["TAYLORIZE_IR_BASELINE"])
    include(baseline)
    model = joinpath(dirname(baseline), "de430_model.jl")
    include(isfile(model) ? model : "de430_model.jl")
end
end

Threads.threadpoolsize() == 1 || error("Run the DE430 benchmark with one thread")
degree = 4
q0 = PE.read_initial_conditions(joinpath(pkgdir(PE), "data", "de430ic_2000Jan1.txt"))
params = PE.DE430Params(PE.J2000, q0, degree)
if "--small" in ARGS
    n, m = params.N, params.N_bwd
    q0 = q0[union(PE.nbodyind(n, 1:m), 6n+1:6n+13)]
    params = PE.DE430Params{Float64}(m, m, params.jd0, params.rv)
end
@show VERSION pkgversion(PE) params.N length(q0) degree
variants = if isdefined(Previous, :TaylorizeIR)
    (current=PE.DE430!, previous=Previous.planet!, ir=planet!)
else
    (current=PE.DE430!, ir=planet!)
end

# Keep only one cache at a time. Compare all computed coefficients
# before timing a short propagation from J2000.
function measure_de430(label, f::F, q, p, degree, reference, solution, setup) where {F}
    cache = setup.value
    parsed = cache.parse_eqs === Val(true)
    label === :previous || @assert parsed
    label === :ir && @assert cache.rv isa TaylorizeIR.Jet
    t, x, dx = TI.init_expansions(0.0, q, degree)
    TI.__jetcoeffs!(cache.parse_eqs, f, t, x, dx, similar(x), p, cache.rv)
    err = 0.0
    for (a, b, last) in ((x, reference[2], degree), (dx, reference[3], degree-1))
        for k in 0:last
            actual = [v[k] for v in a]
            expected = [v[k] for v in b]
            @assert actual ≈ expected
            err = max(err, maximum(abs.(actual .- expected)))
        end
    end
    sol = taylorinteg!(Val(false), f, q, 0.0, 0.001, 1e-10, cache, p; copy_solution=Val(false))
    @assert sol.t == solution.t && sol.x ≈ solution.x
    trial = @benchmark taylorinteg!(Val(false), $f, $q, 0.0, 0.001, 1e-10, $cache, $p;
        copy_solution=Val(false)) samples=5 evals=1 seconds=30
    @assert sol.t == solution.t && sol.x ≈ solution.x
    est = median(trial)
    tmp = hasproperty(cache.rv, :tmp) ? string(length(cache.rv.tmp)) : "-"
    @printf("%-10s %5d %9s %9.2f %10.2f %10.3f %12d %12d %10.2e\n",
        string(label, parsed ? "" : "*"), length(sol.t)-1, tmp, setup.time,
        setup.compile_time, est.time/1e6, est.memory, est.allocs, err)
    flush(stdout)
    return nothing
end

ref = TI.init_expansions(0.0, q0, degree)
TI.jetcoeffs!(PE.DE430!, ref..., similar(ref[2]), params)
sol = taylorinteg(PE.DE430!, q0, 0.0, 0.001, degree, 1e-10, params; parse_eqs=false, dense=false)
@assert last(sol.t) == 0.001
println("An asterisk marks fallback to generic integration.")
println("method     steps       tmp    init s  compile s   solve ms        bytes  allocations  max error")
labels = keys(variants)
for label in ("--reverse" in ARGS ? reverse(labels) : labels)
    GC.gc()
    # Time the first call here, before Julia specializes measure_de430.
    setup = @timed TI.init_cache(Val(false), 0.0, q0, 10, degree, variants[label], params)
    measure_de430(label, variants[label], q0, params, degree, ref, sol, setup)
end

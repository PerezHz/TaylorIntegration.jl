# This file is part of the TaylorIntegration.jl package; MIT licensed

using TaylorIntegration
const TI = TaylorIntegration
import TaylorIntegration: TaylorizeIR
include("measure.jl")
include("neos_model.jl")

module Previous
# The earlier prototype requires scalar coefficients.
if haskey(ENV, "TAYLORIZE_IR_BASELINE") && !("--jet-transport" in ARGS)
    import TaylorIntegration
    include(abspath(ENV["TAYLORIZE_IR_BASELINE"]))
    include("neos_model.jl")
end
end

# Initial conditions of 2023 DW from NEOs.jl, test/propagation.jl.
jd0 = 2460000.5
q0 = [-9.759018085743707E-01, 3.896554445697074E-01, 1.478066121706831E-01,
      -9.071450085084557E-03, -9.353197026254517E-03, -5.610023032269034E-03]
t0 = jd0 - NEOs.JD_J2000
tf = 365.25
params = NEOs.Parameters(order=15, maxsteps=1000, abstol=1e-12, threads=false)
initial_conditions = if "--jet-transport" in ARGS
    # Vary all six coordinates independently, then along a single direction.
    sp = JetSpace(order=2, variables=[:x, :y, :z, :vx, :vy, :vz])
    (("TaylorN", q0 .+ 1e-8 .* variables(sp)),
     ("Taylor1S", q0 .+ 1e-8 * NEOs.Taylor1S(Float64, Val(5))))
else
    (("2023 DW", q0),)
end
variants = if isdefined(Previous, :TaylorizeIR)
    (current=NEOs.newtonian!, previous=Previous.asteroid!, ir=asteroid!)
else
    (current=NEOs.newtonian!, ir=asteroid!)
end

@show pkgversion(NEOs)
for (label, x0) in initial_conditions
    buffer = NEOs.PropagationBuffer(NEOs.newtonian!, x0, jd0, (t0-tf, t0+tf), params)
    p = buffer.dparams
    @show eltype(x0) p.N - 1

    # Compare all coefficients at the initial epoch, including the derivatives
    # through order params.order-1, before timing the preallocated integrations.
    ref = TI.init_expansions(0.0, x0, params.order)
    TI.jetcoeffs!(NEOs.newtonian!, ref..., similar(ref[2]), p)
    methods_to_check = ((NEOs.newtonian!, TI.RetAlloc), (asteroid!, TaylorizeIR.Jet))
    for (f, storage) in ("--reverse" in ARGS ? reverse(methods_to_check) : methods_to_check)
        args = TI.init_expansions(0.0, x0, params.order)
        rv = TI._allocate_jetcoeffs!(Val(f), args..., p)
        @assert rv isa storage
        TI.jetcoeffs!(Val(f), args..., p, rv)
        @assert args[2] == ref[2]
        @assert all(a[0:params.order-1] == b[0:params.order-1] for (a, b) in zip(args[3], ref[3]))
        trial = @benchmark TI.jetcoeffs!(Val($f), $args..., $p, $rv) samples=501 evals=1 seconds=0.5
        stats = median(trial)
        @printf("jetcoeffs! for %s, %s   %.2f μs   allocations %d   %d bytes\n",
            label, f, stats.time/1000, stats.allocs, stats.memory)
    end

    for (direction, stop) in (("forward", tf), ("backward", -tf))
        sol = compare("$label $direction", variants, x0, p, stop;
            order=params.order, abstol=params.abstol)
        reference = taylorinteg(NEOs.newtonian!, x0, 0.0, stop, params.order, params.abstol, p;
            parse_eqs=false, dense=false)
        @assert sol.t == reference.t && sol.x == reference.x
    end
end

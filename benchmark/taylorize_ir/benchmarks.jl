# This file is part of the TaylorIntegration.jl package; MIT licensed

include("problems.jl")

# Load a second revision of the prototype in isolation, if requested.
module Previous
if haskey(ENV, "TAYLORIZE_IR_BASELINE")
    import TaylorIntegration
    include(abspath(ENV["TAYLORIZE_IR_BASELINE"]))
    import .TaylorizeIR: @taylorize
    include("../problems.jl")
    include("pendula.jl")
    include("dynamics.jl")
    include("array_problems.jl")
    include("delays.jl")
end
end

include("measure.jl")

for (label, f, g, x, p, tf) in problems()
    if "--coefficients" in ARGS
        if f === Parsed.scalar_riccati
            label, x = "Complex", x + 0.25im
        elseif f === Parsed.bench_pendulum!
            δ = Taylor1(4)
            label, x = "Taylor1", x + [zero(δ), 1e-4δ]
        else
            continue
        end
    elseif "--jet-transport" in ARGS
        # Use the examples for which both macros generate a specialized method.
        f in (Parsed.scalar_riccati, Parsed.bench_pendulum!, Parsed.lorenz!,
            Parsed.kepler1!, Parsed.kepler2!, Parsed.pcr3bp!) || continue
        sp = JetSpace(order=2, variables=[Symbol(:δ, i) for i in 1:length(x)])
        δ = 1e-4 .* variables(sp)
        x = x isa Number ? x + only(δ) : x + δ
    end
    variants = if isdefined(Previous, :TaylorizeIR)
        (current = f, previous = getfield(Previous, nameof(g)), ir = g)
    else
        (current = f, ir = g)
    end
    parsed = !(f in (Parsed.nested!, Parsed.nbody!, Parsed.kuramoto!))
    sol = compare(label, variants, x, p, tf; parsed)
    if "--jet-transport" in ARGS || "--coefficients" in ARGS
        ref = taylorinteg(f, x, 0.0, tf, 28, 1e-18, p; parse_eqs=false, dense=false)
        @assert sol.t == ref.t && sol.x == ref.x
    end
end

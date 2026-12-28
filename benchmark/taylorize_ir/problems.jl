# This file is part of the TaylorIntegration.jl package; MIT licensed

using TaylorIntegration
const TI = TaylorIntegration
include("TaylorizeIR.jl")

# Expand the same equations with each of the two macros.
module Parsed
include("../problems.jl")
include("pendula.jl")
end

module Derived
import ..TaylorizeIR: @taylorize
include("../problems.jl")
include("pendula.jl")
end

function problems()
    cases = [
        ("Riccati", Parsed.scalar_riccati, Derived.scalar_riccati,
            Parsed.SCALAR_X0, nothing, 10.0),
        ("Pendulum", Parsed.bench_pendulum!, Derived.bench_pendulum!,
            Parsed.PEND_Q0, nothing, 50.0),
        ("Lorenz", Parsed.lorenz!, Derived.lorenz!,
            Parsed.LORENZ_Q0, Parsed.LORENZ_PARS, 1.0),
        ("Kepler", Parsed.kepler1!, Derived.kepler1!,
            Parsed.KEPLER_Q0, Parsed.KEPLER_MU, 2π),
        ("Kepler loops", Parsed.kepler2!, Derived.kepler2!,
            Parsed.KEPLER_Q0, (2, Parsed.KEPLER_MU), 2π),
    ]
    for n in (1, 3, 16)
        x = [0.123*i for i in 1:2n]
        p = (n, 1:n)
        push!(cases, ("Loop × $n", Parsed.pendula!, Derived.pendula!, x, p, 50.0))
        push!(cases, ("Nested × $n", Parsed.nested!, Derived.nested!, x, p, 50.0))
    end
    return cases
end

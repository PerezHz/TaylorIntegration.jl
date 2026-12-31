# This file is part of the TaylorIntegration.jl package; MIT licensed

using TaylorIntegration
const TI = TaylorIntegration
import TaylorIntegration: TaylorizeIR

# Expand the same equations with each of the two macros.
module Parsed
import TaylorIntegration: @taylorize_legacy as @taylorize
include("../problems.jl")
include("pendula.jl")
include("dynamics.jl")
include("array_problems.jl")
include("delays.jl")
end

module Derived
include("../problems.jl")
include("pendula.jl")
include("dynamics.jl")
include("array_problems.jl")
include("delays.jl")
end

# Small masses on inclined, initially circular orbits about a unit mass.
function planetary_system(n)
    q = zeros(6n)
    μ = ones(n)
    for i in 2:n
        μ[i] = 1e-3 / (i-1)
        r = 1.5^(i-2)
        s, c = sincos(i-2)
        si, ci = sincos(0.04 * (i-2))
        q[3i-2:3i] .= (r*c, r*s*ci, r*s*si)
        q[3n+3i-2:3n+3i] .= (-s, c*ci, c*si) ./ sqrt(r)
    end
    return q, μ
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
        ("Driven", Parsed.driven!, Derived.driven!, [0.7, 0.0], (0.8, 0.35, 0.1), 10.0),
        ("PCR3BP", Parsed.pcr3bp!, Derived.pcr3bp!,
            [-0.8, 0.0, 0.0, -0.6276410653920694], [0.01], 10.0),
        ("Oscillators", Parsed.oscillators!, Derived.oscillators!,
            collect(0.1:0.1:1.6), fill(0.125, 8), 20.0),
        ("Kuramoto", Parsed.kuramoto!, Derived.kuramoto!,
            collect(0.1:0.1:1.6), (collect(0.01:0.01:0.16), 1.3), 10.0),
    ]
    for n in (3, 8)
        q, μ = planetary_system(n)
        push!(cases, ("N-body × $n", Parsed.nbody!, Derived.nbody!, q, μ, 2π))
    end
    for n in (1, 3, 16)
        x = [0.123*i for i in 1:2n]
        p = (n, 1:n)
        push!(cases, ("Loop × $n", Parsed.pendula!, Derived.pendula!, x, p, 50.0))
        push!(cases, ("Nested × $n", Parsed.nested!, Derived.nested!, x, p, 50.0))
    end
    x = [0.25, 0.5]
    args = TI.init_expansions(0.0, x, 28)
    rv = TI._allocate_jetcoeffs!(Val(Parsed.oscillator!), args..., nothing)
    push!(cases, ("Time delays", Parsed.delayed!, Derived.delayed!, x, rv, 10.0))
    return cases
end

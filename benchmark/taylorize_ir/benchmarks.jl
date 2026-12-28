# This file is part of the TaylorIntegration.jl package; MIT licensed

include("problems.jl")

# Load a second revision of the prototype in isolation, if requested.
module Previous
if haskey(ENV, "TAYLORIZE_IR_BASELINE")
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
    variants = if isdefined(Previous, :TaylorizeIR)
        (current = f, previous = getfield(Previous, nameof(g)), ir = g)
    else
        (current = f, ir = g)
    end
    parsed = !(f in (Parsed.nested!, Parsed.nbody!, Parsed.kuramoto!))
    compare(label, variants, x, p, tf; parsed)
end

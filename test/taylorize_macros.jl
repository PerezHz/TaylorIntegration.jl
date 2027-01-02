# This file is part of the TaylorIntegration.jl package; MIT licensed

module TestTaylorizeLegacy

using TaylorIntegration: @taylorize_legacy as @taylorize

include("taylorize.jl")

end

module TestTaylorize

using TaylorIntegration
using Test

@test var"@taylorize" === TaylorIntegration.TaylorizeIR.var"@taylorize"

include("taylorize.jl")

end

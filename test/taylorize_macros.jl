# This file is part of the TaylorIntegration.jl package; MIT licensed

module TestTaylorize

include("taylorize.jl")

end

module TestTaylorizeIRExamples

using TaylorIntegration
using TaylorIntegration.TaylorizeIR: @taylorize

include("taylorize.jl")

end

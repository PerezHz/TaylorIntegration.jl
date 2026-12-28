# This file is part of the TaylorIntegration.jl package; MIT licensed

testfiles = (
    "solution.jl",
    "one_ode.jl",
    "many_ode.jl",
    "complex.jl",
    "jettransport.jl",
    "lyapunov.jl",
    "bigfloats.jl",
    "performance.jl",
    "common.jl",
    "rootfinding.jl",
    "taylorize_macros.jl",
    "taylorize_ir.jl",
    "interval.jl",
    "aqua.jl",
)

for file in testfiles
    include(file)
end

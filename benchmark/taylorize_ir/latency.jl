# This file is part of the TaylorIntegration.jl package; MIT licensed

# Run each variant in a fresh process. Load both sets of dependencies before
# timing the definitions, since the two macros do their work at different times.
include("TaylorizeIR.jl")
if only(ARGS) == "ir"
    import .TaylorizeIR: @taylorize
elseif only(ARGS) != "current"
    error("Expected current or ir")
end
using TaylorIntegration

definitions = @timed include("pendula.jl")
q = [0.123*i for i in 1:6]
p = (3, 1:3)
first_solve = @timed begin
    cache = TaylorIntegration.init_cache(Val(false), 0.0, q, 1000, 28, pendula!, p)
    @assert cache.parse_eqs === Val(true)
    sol = taylorinteg!(Val(false), pendula!, q, 0.0, 50.0, 1e-18, cache, p;
        copy_solution = Val(false))
    @assert last(sol.t) == 50.0
end
@show definitions.time first_solve.time first_solve.compile_time

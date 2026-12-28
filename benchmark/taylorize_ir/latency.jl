# This file is part of the TaylorIntegration.jl package; MIT licensed

# Run each variant in a fresh process. Load both sets of dependencies before
# timing the definitions, since the two macros do their work at different times.
variant = only(ARGS)
include(variant == "previous" ? abspath(ENV["TAYLORIZE_IR_BASELINE"]) : "TaylorizeIR.jl")
if variant in ("previous", "ir")
    import .TaylorizeIR: @taylorize
elseif variant != "current"
    error("Expected current, previous or ir")
end
using TaylorIntegration

definitions = @timed include("pendula.jl")
q = [0.123*i for i in 1:6]
p = (3, 1:3)
setup = @timed TaylorIntegration.init_cache(Val(false), 0.0, q, 1000, 28, pendula!, p)
cache = setup.value
@assert cache.parse_eqs === Val(true)
first_solve = @timed taylorinteg!(Val(false), pendula!, q, 0.0, 50.0, 1e-18, cache, p;
    copy_solution = Val(false))
@assert last(first_solve.value.t) == 50.0
@show definitions.time definitions.compile_time setup.time setup.compile_time
@show first_solve.time first_solve.compile_time
@show definitions.time + setup.time + first_solve.time

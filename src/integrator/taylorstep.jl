# This file is part of the TaylorIntegration.jl package; MIT licensed

@doc doc"""
    taylorstep!(cache, f, abstol, params[, reltol, minstepsize, maxstepsize]) -> δt
    taylorstep!(cache, f!, abstol, params[, reltol, minstepsize, maxstepsize]) -> δt

Compute the Taylor coefficients of the solution about the current time and
return the positive step size for the integration. The direction of integration
and the final time are taken into account by [`taylorinteg!`](@ref).

The equations of motion are given by `f(x, params, t)` for one dependent variable
or `f!(dx, x, params, t)` for several variables. The field `cache.parse_eqs`
determines whether to use the specialized method of [`jetcoeffs!`](@ref)
created with [`@taylorize`](@ref).

Use the `cache` returned by [`init_cache`](@ref). If the Taylor expansions and
auxiliary arrays are already available, `cache` may also be the named tuple
`(; t, x, rv, parse_eqs)` for one dependent variable or
`(; t, x, dx, xaux, rv, parse_eqs)` for several dependent variables.
The methods with `parse_eqs` as the first argument are deprecated. For example,
replace `taylorstep!(parse_eqs, f!, t, x, dx, xaux, abstol, params, rv)` with
`taylorstep!(cache, f!, abstol, params)`.

The time step is computed by [`stepsize`](@ref) using the absolute and
relative tolerances `abstol` and `reltol`, respectively, and is bounded
by `minstepsize` and `maxstepsize`.
"""
function taylorstep!(
    cache::Union{ScalarCache,NamedTuple{(:t, :x, :rv, :parse_eqs)}},
    f::F,
    abstol::T,
    params,
    reltol::T = zero(T),
    minstepsize::T = zero(T),
    maxstepsize::T = T(Inf)
) where {F,T<:Real}
    (; t, x, rv, parse_eqs) = cache
    # Compute the Taylor coefficients
    __jetcoeffs!(parse_eqs, f, t, x, params, rv)

    # Use the second stepsize control if the last two coefficients vanish
    δt = stepsize(x, abstol, reltol)
    if isinf(δt)
        δt = _second_stepsize(x, abstol)
    end
    return clamp(δt, minstepsize, maxstepsize)
end

function taylorstep!(
    cache::Union{VectorCache,VectorTRangeCache,NamedTuple{(:t, :x, :dx, :xaux, :rv, :parse_eqs)}},
    f!::F,
    abstol::T,
    params,
    reltol::T = zero(T),
    minstepsize::T = zero(T),
    maxstepsize::T = T(Inf)
) where {F,T<:Real}
    (; t, x, dx, xaux, rv, parse_eqs) = cache
    # Compute the Taylor coefficients
    __jetcoeffs!(parse_eqs, f!, t, x, dx, xaux, params, rv)

    δt = stepsize(x, abstol, reltol)
    return clamp(δt, minstepsize, maxstepsize)
end

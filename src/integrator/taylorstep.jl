# This file is part of the TaylorIntegration.jl package; MIT licensed

@doc doc"""
    taylorstep!(cache::ScalarCache, f, abstol, params, reltol, minstepsize, maxstepsize) -> δt
    taylorstep!(cache::Union{VectorCache,VectorTRangeCache}, f!, abstol, params,
        reltol, minstepsize, maxstepsize) -> δt

Compute the Taylor coefficients of the solution about the current time and
return the positive step size for the integration. The direction of integration
and the final time are taken into account by [`taylorinteg!`](@ref).

The equations of motion are given by `f(x, params, t)` for one dependent variable
or `f!(dx, x, params, t)` for several variables. The field `cache.parse_eqs`
determines whether to use the specialized method of [`jetcoeffs!`](@ref)
created with [`@taylorize`](@ref).

The time step is computed by [`stepsize`](@ref) using the absolute and
relative tolerances `abstol` and `reltol`, respectively, and is bounded
by `minstepsize` and `maxstepsize`.
"""
function taylorstep!(
    cache::ScalarCache,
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
    cache::Union{VectorCache,VectorTRangeCache},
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

# This file is part of the TaylorIntegration.jl package; MIT licensed

# Use the Taylor expansions and auxiliary arrays supplied by the caller.
# No storage for the solution is needed for a single step.
Base.@deprecate(
    taylorstep!(
        parse_eqs::Val,
        f::F,
        t::Taylor1{T},
        x::Taylor1{U},
        abstol::T,
        params,
        rv::RetAlloc{Taylor1{U}},
        reltol::T = zero(T),
        minstepsize::T = zero(T),
        maxstepsize::T = T(Inf),
    ) where {F,T<:Real,U<:Number},
    taylorstep!((; t, x, rv, parse_eqs), f, abstol, params, reltol, minstepsize, maxstepsize),
    false,
)
Base.@deprecate(
    taylorstep!(
        parse_eqs::Val,
        f!::F,
        t::Taylor1{T},
        x::Vector{Taylor1{U}},
        dx::Vector{Taylor1{U}},
        xaux::Vector{Taylor1{U}},
        abstol::T,
        params,
        rv::RetAlloc{Taylor1{U}},
        reltol::T = zero(T),
        minstepsize::T = zero(T),
        maxstepsize::T = T(Inf),
    ) where {F,T<:Real,U<:Number},
    taylorstep!((; t, x, dx, xaux, rv, parse_eqs), f!, abstol, params, reltol,
                minstepsize, maxstepsize),
    false,
)

# Dense and non-dense output
Base.@deprecate(
    init_psol(::Val{true}, maxsteps, dof, x),
    init_psol(DenseOutput(), maxsteps, dof, x),
    false,
)
Base.@deprecate(
    init_psol(::Val{false}, maxsteps, dof, x),
    init_psol(NonDenseOutput(), maxsteps, dof, x),
    false,
)

Base.@deprecate(
    set_psol!(::Val{true}, psol, nsteps, x),
    set_psol!(DenseOutput(), psol, nsteps, x),
    false,
)
Base.@deprecate(
    set_psol!(::Val{false}, args...),
    set_psol!(NonDenseOutput(), args...),
    false,
)

Base.@deprecate(
    _store_state_column!(xv::AbstractMatrix, nsteps::Int, x0::AbstractVector),
    _store_state!(xv, nsteps, x0),
    false,
)

# Root finding
Base.@deprecate(
    _stored_event_tuple(g_tupl::Tuple{Bool,<:Taylor1}),
    (g_tupl[1], _stored_value(g_tupl[2])),
    false,
)

# The previous method also stored the derivatives at the crossing in
# the second half of x_dx_val and returned the next insertion index.
function findroot!(
    t, x, dx, g_tupl_old, g_tupl, eventorder, tvS, xvS, gvS, t0, δt_old,
    x_dx, x_dx_val, g_dg, g_dg_val, evalaux, nrabstol, newtoniter, nevents,
)
    Base.depwarn("The positional `findroot!` method is deprecated. Use " *
                 "`findroot!(events, cache, params, t0, δt, laststep, previous)` instead.", :findroot!)
    surfacecrossing(g_tupl_old, g_tupl, eventorder) || return nevents
    events = (; eventorder, g_dg, g_dg_val, evalaux, nrabstol, newtoniter)
    dt_nr, residual = _refine_root!(events, g_tupl[2], g_tupl_old[2][eventorder], -δt_old)
    dof = length(x)
    copyto!(x_dx, 1, x, 1, dof)
    copyto!(x_dx, dof + 1, dx, 1, dof)
    _evaluate_root!(x_dx, dt_nr, x_dx_val, evalaux)
    tvS[nevents] = t0 + dt_nr
    _store_state!(xvS, nevents, view(x_dx_val, 1:dof))
    gvS[nevents] = _stored_value(residual)
    return nevents + 1
end

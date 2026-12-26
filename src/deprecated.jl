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

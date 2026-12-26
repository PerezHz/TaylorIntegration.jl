# This file is part of the TaylorIntegration.jl package; MIT licensed

# AbstractTaylorIntegrationCache interface

abstract type AbstractTaylorIntegrationCache end

tv(c::AbstractTaylorIntegrationCache) = c.tv
xv(c::AbstractTaylorIntegrationCache) = c.xv
psol(c::AbstractTaylorIntegrationCache) = c.psol
t(c::AbstractTaylorIntegrationCache) = c.t
x(c::AbstractTaylorIntegrationCache) = c.x
rv(c::AbstractTaylorIntegrationCache) = c.rv

# AbstractVectorCache interface

abstract type AbstractVectorCache <: AbstractTaylorIntegrationCache end

xaux(c::AbstractVectorCache) = c.xaux

# ScalarCache

"""
    ScalarCache(tv, xv, psol, t, x, rv, parse_eqs)

Initialize the cache for one dependent variable using `tv` to store the
time at each step. For output at prescribed times, use [`init_cache`](@ref)
with `TimeRangeOutput(trange)` instead.
"""
struct ScalarCache{TV,XV,PSOL,T,X,RV,PARSE_EQS} <: AbstractTaylorIntegrationCache
    tv::TV
    xv::XV
    psol::PSOL
    t::T
    x::X
    rv::RV
    parse_eqs::PARSE_EQS
    # The prescribed times belong to the caller and must not be overwritten.
    borrowed_times::Bool
end

function (C::Type{<:ScalarCache})(tv, xv, psol, t, x, rv, parse_eqs)
    return C(tv, xv, psol, t, x, rv, parse_eqs, false)
end

# VectorCache

"""
    VectorCache(tv, xv, psol, xaux, t, x, dx, rv, parse_eqs)

Initialize the cache for several dependent variables, allocating the auxiliary
vector `x0` with the same element type and number of components as a column
of `xv`.
"""
struct VectorCache{TV,XV,PSOL,XAUX,T,X,DX,RV,PARSE_EQS} <: AbstractVectorCache
    tv::TV
    xv::XV
    psol::PSOL
    xaux::XAUX
    t::T
    x::X
    dx::DX
    rv::RV
    parse_eqs::PARSE_EQS
    x0::Vector
end

function (C::Type{<:VectorCache})(tv, xv, psol, xaux, t, x, dx, rv, parse_eqs)
    # If the type parameters are given, convert xv before allocating x0.
    xv = convert(fieldtype(C, :xv), xv)
    x0 = Vector{eltype(xv)}(undef, size(xv, 1))
    return C(tv, xv, psol, xaux, t, x, dx, rv, parse_eqs, x0)
end

# VectorTRangeCache

struct VectorTRangeCache{TV,XV,PSOL,XAUX,X0,X1,T,X,DX,RV,PARSE_EQS} <: AbstractVectorCache
    tv::TV
    xv::XV
    psol::PSOL
    xaux::XAUX
    x0::X0
    x1::X1
    t::T
    x::X
    dx::DX
    rv::RV
    parse_eqs::PARSE_EQS
end

# LyapunovSpectrumCache

struct LyapunovSpectrumCache{
    TV,
    XV,
    PSOL,
    XAUX,
    X0,
    Λ,
    ΛTSUM,
    ΔX,
    DΔX,
    JAC,
    VARSAUX,
    QQH,
    RRH,
    AJ,
    QI,
    VJ,
    T,
    X,
    DX,
    JT,
    DVARS,
    RV,
    PARSE_EQS,
} <: AbstractVectorCache
    tv::TV
    xv::XV
    psol::PSOL
    xaux::XAUX
    x0::X0
    λ::Λ
    λtsum::ΛTSUM
    δx::ΔX
    dδx::DΔX
    jac::JAC
    varsaux::VARSAUX
    QH::QQH
    RH::RRH
    aⱼ::AJ
    qᵢ::QI
    vⱼ::VJ
    t::T
    x::X
    dx::DX
    jt::JT
    dvars::DVARS
    rv::RV
    parse_eqs::PARSE_EQS
end

# LyapunovSpectrumTRangeCache

struct LyapunovSpectrumTRangeCache{
    TV,
    XV,
    PSOL,
    XAUX,
    X0,
    Q1,
    Λ,
    ΛTSUM,
    ΔX,
    DΔX,
    JAC,
    VARSAUX,
    QQH,
    RRH,
    AJ,
    QI,
    VJ,
    T,
    X,
    DX,
    JT,
    DVARS,
    RV,
    PARSE_EQS,
} <: AbstractVectorCache
    tv::TV
    xv::XV
    psol::PSOL
    xaux::XAUX
    x0::X0
    q1::Q1
    λ::Λ
    λtsum::ΛTSUM
    δx::ΔX
    dδx::DΔX
    jac::JAC
    varsaux::VARSAUX
    QH::QQH
    RH::RRH
    aⱼ::AJ
    qᵢ::QI
    vⱼ::VJ
    t::T
    x::X
    dx::DX
    jt::JT
    dvars::DVARS
    rv::RV
    parse_eqs::PARSE_EQS
end

"""
    _common_order(q0)

For `Taylor1` initial conditions of different orders, extend the shorter
polynomials with zeros to the largest order. Leave `q0` unchanged otherwise.
"""
_common_order(q0) = q0

function _common_order(q0::AbstractVector{<:Taylor1})
    allequal(order(x) for x in q0) && return q0
    m = maximum(order, q0)
    return [Taylor1(x.coeffs, m) for x in q0]
end

"""
    _time_coefficient(t0, x0)

Return `t0` as a constant polynomial in the initial perturbation for `Taylor1`
initial conditions. Otherwise, return `t0`.
"""
@inline _time_coefficient(t0, x0) = t0
@inline _time_coefficient(t0, x0::Taylor1{U}) where {U} = Taylor1(convert(U, t0), order(x0))

@inline function _time_coefficient(t0, q0::AbstractArray{<:Taylor1})
    allequal(order(x) for x in q0) ||
        throw(DimensionMismatch("Inconsistent orders of the initial conditions"))
    return _time_coefficient(t0, first(q0))
end

"""
    timejet(t0, x0, degree)
    timejet(t, x)

Return the Taylor expansion of the independent variable. For jet transport
with `Taylor1` initial conditions, each coefficient of `t` is a constant
polynomial in the initial perturbation.
"""
@inline function timejet(t0, x0, degree)
    c = _time_coefficient(t0, x0)
    # Each coefficient must have its own storage.
    coeffs = TS.FixedSizeVectorDefault{typeof(c)}(undef, degree + 1)
    coeffs[1] = c
    degree > 0 && (coeffs[2] = one(c))
    for i in 3:degree+1
        coeffs[i] = zero(c)
    end
    return Taylor1(coeffs)
end

# A direct call to jetcoeffs! may supply higher order terms in t.
@inline timejet(t, x) = t

@inline function timejet(t::Taylor1{<:Real}, x::Taylor1{<:Taylor1})
    time = Taylor1(map(c -> _time_coefficient(c, x[0]), t.coeffs))
    return timejet(time, x)
end

@inline function timejet(t::Taylor1{<:Taylor1}, x::Taylor1{<:Taylor1})
    m = order(t[0])
    all(c -> order(c) == m, t.coeffs) && all(c -> order(c) == m, x.coeffs) ||
        throw(DimensionMismatch("Inconsistent orders of the Taylor1 coefficients"))
    return t
end

@inline function timejet(t, x::AbstractArray{<:Taylor1{<:Taylor1}})
    time = timejet(t, first(x))
    m = order(time[0])
    for a in Iterators.drop(x, 1)
        all(c -> order(c) == m, a.coeffs) ||
            throw(DimensionMismatch("Inconsistent orders of the Taylor1 coefficients"))
    end
    return time
end

# init_expansions

# Inlining this method introduces extra allocations in the scalar taylorinteg.
@noinline function init_expansions(t0::T, x0::U, order::Int) where {T,U}
    t = timejet(t0, x0, order)
    x = Taylor1(x0, order)
    return t, x
end

function init_expansions(t0::T, q0::Vector{U}, order::Int) where {T,U}
    dof = length(q0)
    t = timejet(t0, q0, order)
    x = Array{Taylor1{U}}(undef, dof)
    dx = Array{Taylor1{U}}(undef, dof)
    init_expansions!(x, dx, q0, order)
    return t, x, dx
end

function init_expansions!(x::Vector{Taylor1{U}}, dx::Vector{Taylor1{U}},
        q0::Vector{U}, order::Int) where {U}
    for ind in eachindex(x)
        x[ind] = Taylor1(q0[ind], order)
        dx[ind] = Taylor1(zero(q0[ind]), order)
    end
    return x, dx
end


# init_cache

"""
    init_cache(output, t0, x0, maxsteps, order, f, params[=nothing]; parse_eqs=true)
    init_cache(output, t0, q0, maxsteps, order, f!, params[=nothing]; parse_eqs=true)
    init_cache(output::TimeRangeOutput, x0, maxsteps, order, f, params[=nothing]; parse_eqs=true)
    init_cache(output::TimeRangeOutput, q0, maxsteps, order, f!, params[=nothing]; parse_eqs=true)
    init_cache(dense::Val, t0, args...; kwargs...)
    init_cache(::Val{false}, trange::AbstractVector, args...; kwargs...)

Initialize the Taylor expansions and the auxiliary arrays needed by
[`taylorinteg!`](@ref) for one or several dependent variables.

For `DenseOutput()` and `NonDenseOutput()`, allocate storage for the initial
conditions and at most `maxsteps` integration steps. For
`TimeRangeOutput(trange)`, the initial time is `first(trange)` and the
solution is stored only at the times specified by `trange`.

The arguments `Val(true)` and `Val(false)` are also accepted for dense and
non-dense output, respectively. A call with `Val(false), trange` is
equivalent to a call with `TimeRangeOutput(trange)`.
"""
init_cache(::Val{D}, t0, args...; kwargs...) where {D} =
    init_cache(_step_output(D), t0, args...; kwargs...)
init_cache(::Val{false}, trange::AbstractVector, args...; kwargs...) =
    init_cache(TimeRangeOutput(trange), args...; kwargs...)

function init_cache(
    output::AbstractStepOutput,
    t0::T,
    x0::U,
    maxsteps::Int,
    order::Int,
    f,
    params = nothing;
    parse_eqs::Bool = true,
) where {U,T}
    # Initialize the Taylor1 expansions
    t, x = init_expansions(t0, x0, order)
    # Determine if specialized jetcoeffs! method exists
    parse_eqs, rv = _determine_parsing!(parse_eqs, f, t, x, params)
    # Initialize cache
    return ScalarCache(
        Array{T}(undef, maxsteps + 1),
        Array{U}(undef, maxsteps + 1),
        init_psol(output, maxsteps, 1, x),
        t,
        x,
        rv,
        _parse_eqs_val(parse_eqs),
    )
end

function init_cache(
    output::TimeRangeOutput{<:AbstractVector{T}},
    x0::U,
    maxsteps::Int,
    order::Int,
    f,
    params = nothing;
    parse_eqs::Bool = true,
) where {U,T}
    # Initialize the Taylor1 expansions
    trange = output.trange
    t0 = first(trange)
    t, x = init_expansions(t0, x0, order)
    # Determine if specialized jetcoeffs! method exists
    parse_eqs, rv = _determine_parsing!(parse_eqs, f, t, x, params)
    # Initialize cache
    nn = length(trange)
    cache = ScalarCache(
        trange,
        Array{U}(undef, nn),
        init_psol(output, maxsteps, 1, x),
        t,
        x,
        rv,
        _parse_eqs_val(parse_eqs),
        true,
    )
    fill!(cache.xv, T(NaN))
    return cache
end

function init_cache(
    output::AbstractStepOutput,
    t0::T,
    q0::Vector{U},
    maxsteps::Int,
    order::Int,
    f!,
    params = nothing;
    parse_eqs::Bool = true,
) where {U,T}
    # Initialize the vector of Taylor1 expansions
    t, x, dx = init_expansions(t0, q0, order)
    # Determine if specialized jetcoeffs! method exists
    parse_eqs, rv = _determine_parsing!(parse_eqs, f!, t, x, dx, params)
    # Initialize cache
    dof = length(q0)
    return VectorCache(
        Array{T}(undef, maxsteps + 1),
        Array{U}(undef, dof, maxsteps + 1),
        init_psol(output, maxsteps, dof, x),
        Array{Taylor1{U}}(undef, dof),
        t,
        x,
        dx,
        rv,
        _parse_eqs_val(parse_eqs),
    )
end

function init_cache(
    output::TimeRangeOutput{<:AbstractVector{T}},
    q0::Vector{U},
    maxsteps::Int,
    order::Int,
    f!,
    params = nothing;
    parse_eqs::Bool = true,
) where {U,T}
    # Initialize the vector of Taylor1 expansions
    trange = output.trange
    t0 = first(trange)
    t, x, dx = init_expansions(t0, q0, order)
    # Determine if specialized jetcoeffs! method exists
    parse_eqs, rv = _determine_parsing!(parse_eqs, f!, t, x, dx, params)
    # Initialize cache
    nn = length(trange)
    dof = length(q0)
    # `xv` and `x0` are initialized *before* building the cache
    xv = Array{U}(undef, dof, nn)
    x0 = zero.(q0)
    fill!(x0, T(NaN))
    for ind = 1:nn
        @inbounds xv[:, ind] .= x0
    end
    return VectorTRangeCache(
        trange,
        xv,
        init_psol(output, maxsteps, dof, x),
        Array{Taylor1{U}}(undef, dof),
        x0,
        zero.(q0),
        t,
        x,
        dx,
        rv,
        _parse_eqs_val(parse_eqs),
    )
end

# The identity matrix for the variational equations must have the same
# polynomial order as the initial conditions.
function _initial_variations(q0)
    return [i == j ? one(q0[i]) : zero(q0[i]) for i in eachindex(q0), j in eachindex(q0)]
end

function init_cache_lyap(
    t0::T,
    q0::Vector{U},
    maxsteps::Int,
    order::Int,
    f!,
    params = nothing;
    parse_eqs::Bool = true,
) where {U,T}
    # Initialize the vector of Taylor1 expansions
    dof = length(q0)
    jt = _initial_variations(q0)
    x0 = similar(q0, dof + dof * dof)
    _copy_state!(x0, q0)
    @views x0[dof+1:end] .= jt[:]
    t, x, dx = init_expansions(t0, x0, order)
    # Determine if specialized jetcoeffs! method exists
    parse_eqs, rv =
        _determine_parsing!(parse_eqs, f!, t, view(x, 1:dof), view(dx, 1:dof), params)
    # Initialize cache
    nx0 = length(x0)
    dvars = Array{TaylorN{Taylor1{U}}}(undef, dof)
    cache = LyapunovSpectrumCache(
        Array{T}(undef, maxsteps + 1),
        Array{U}(undef, dof, maxsteps + 1),
        nothing,
        Array{Taylor1{U}}(undef, nx0),
        x0,
        Array{U}(undef, dof, maxsteps + 1),
        similar(q0),
        Array{TaylorN{Taylor1{U}}}(undef, dof),
        Array{TaylorN{Taylor1{U}}}(undef, dof),
        Array{Taylor1{U}}(undef, dof, dof),
        Array{Taylor1{U}}(undef, dof, dof, dof),
        Array{U}(undef, dof, dof),
        Array{U}(undef, dof, dof),
        Array{U}(undef, dof),
        Array{U}(undef, dof),
        Array{U}(undef, dof),
        t,
        x,
        dx,
        jt,
        dvars,
        rv,
        _parse_eqs_val(parse_eqs),
    )
    fill!(cache.jac, zero(x[1]))
    return cache
end

function init_cache_lyap(
    trange::AbstractVector{T},
    q0::Vector{U},
    maxsteps::Int,
    order::Int,
    f!,
    params = nothing;
    parse_eqs::Bool = true,
) where {U,T}
    # Initialize the vector of Taylor1 expansions
    t0 = trange[1]
    dof = length(q0)
    jt = _initial_variations(q0)
    x0 = similar(q0, dof + dof * dof)
    _copy_state!(x0, q0)
    @views x0[dof+1:end] .= jt[:]
    t, x, dx = init_expansions(t0, x0, order)
    # Determine if specialized jetcoeffs! method exists
    parse_eqs, rv =
        _determine_parsing!(parse_eqs, f!, t, view(x, 1:dof), view(dx, 1:dof), params)
    # Initialize cache
    nn = length(trange)
    nx0 = length(x0)
    dvars = Array{TaylorN{Taylor1{U}}}(undef, dof)
    cache = LyapunovSpectrumTRangeCache(
        trange,
        Array{U}(undef, dof, nn),
        nothing,
        Array{Taylor1{U}}(undef, nx0),
        x0,
        zero.(q0),
        Array{U}(undef, dof, nn),
        similar(q0),
        Array{TaylorN{Taylor1{U}}}(undef, dof),
        Array{TaylorN{Taylor1{U}}}(undef, dof),
        Array{Taylor1{U}}(undef, dof, dof),
        Array{Taylor1{U}}(undef, dof, dof, dof),
        Array{U}(undef, dof, dof),
        Array{U}(undef, dof, dof),
        Array{U}(undef, dof),
        Array{U}(undef, dof),
        Array{U}(undef, dof),
        t,
        x,
        dx,
        jt,
        dvars,
        rv,
        _parse_eqs_val(parse_eqs),
    )
    fill!(cache.xv, U(NaN))
    fill!(cache.λ, U(NaN))
    return cache
end

"""
    _update_time!(t, t0)

Update the constant term of the independent variable.
"""
@inline _update_time!(t, t0) = (t[0] = t0)
@inline _update_time!(t::Taylor1{Taylor1{T}}, t0) where {T} = (t[0][0] = convert(T, t0))

"""
    _update_state!(x, x0)

Update the constant term of `x`. For `Taylor1` initial conditions, reuse
the coefficients of the polynomial in the initial perturbation.
"""
@inline _update_state!(x, x0) = (x[0] = x0)

@inline function _update_state!(x::Taylor1{<:Taylor1}, x0::Taylor1)
    dest, src = x[0].coeffs, x0.coeffs
    for i in eachindex(dest, src)
        @inbounds dest[i] = src[i]
    end
    return nothing
end

# update_cache!

function update_cache!(cache::ScalarCache, t0::T, x0::U) where {T,U}
    (; t, x) = cache
    _update_time!(t, t0)
    _update_state!(x, x0)
    return nothing
end

function update_cache!(cache::AbstractVectorCache, t0::T, x0::Vector{U}) where {T,U}
    (; t, x) = cache
    _update_time!(t, t0)
    for i in eachindex(x, x0)
        _update_state!(x[i], x0[i])
    end
    return nothing
end

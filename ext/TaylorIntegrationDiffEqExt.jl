# This file is part of the TaylorIntegration.jl package; MIT licensed

module TaylorIntegrationDiffEqExt

using TaylorIntegration

using DiffEqBase: DynamicalODEFunction
import DiffEqBase
using SciMLBase:
    ODEFunction,
    ODEProblem,
    DynamicalODEProblem,
    unwrapped_f
using OrdinaryDiffEqCore: @cache
import OrdinaryDiffEqCore

using StaticArrays: SVector, SizedArray
using RecursiveArrayTools: ArrayPartition, copyat_or_push!

# TODO: check which keywords work fine
const ODEqCore = OrdinaryDiffEqCore


abstract type TaylorAlgorithm <: ODEqCore.OrdinaryDiffEqAdaptiveAlgorithm end
struct TaylorMethodParams <: TaylorAlgorithm
    order::Int
    parse_eqs::Bool
end

using TaylorIntegration: RetAlloc
import TaylorIntegration: TaylorMethod, update_jetcoeffs_cache!

TaylorMethod(order; parse_eqs = true) = TaylorMethodParams(order, parse_eqs) # set `parse_eqs` to `true` by default

ODEqCore.alg_order(alg::TaylorMethodParams) = alg.order

TaylorMethod() = error("Maximum order must be specified for the Taylor method")

# overload DiffEqBase.ODE_DEFAULT_NORM for Taylor1 arrays
DiffEqBase.ODE_DEFAULT_NORM(x::AbstractArray{<:AbstractSeries}, y) = norm(x, Inf)

### cache stuff
struct TaylorMethodCache{uType,rateType,tTType,uTType,PE,RV} <: ODEqCore.OrdinaryDiffEqMutableCache
    u::uType
    uprev::uType
    tmp::uType
    k::rateType
    fsalfirst::rateType
    tT::tTType
    uT::uTType
    duT::uTType
    uauxT::uTType
    parse_eqs::PE
    rv::RV
end

struct TaylorMethodConstantCache{tTType,uTType,PE} <: ODEqCore.OrdinaryDiffEqConstantCache
    tT::tTType
    uT::uTType
    parse_eqs::PE
    rv::RetAlloc{uTType}
end

function ODEqCore.alg_cache(
    alg::TaylorMethodParams,
    u,
    rate_prototype,
    uEltypeNoUnits,
    uBottomEltypeNoUnits,
    tTypeNoUnits,
    uprev,
    uprev2,
    f,
    t,
    dt,
    reltol,
    p,
    calck,
    ::Val{true},
    ::ODEqCore.DEVerbosity
)
    order = alg.order
    tT = Taylor1(typeof(t), order)
    tT[0] = t
    uT = Taylor1.(u, order)
    tT = TaylorIntegration._jet_time(tT, uT)
    duT = zero.(Taylor1.(u, order))
    uauxT = similar(uT)
    parse_eqs, rv = TaylorIntegration._determine_parsing!(alg.parse_eqs, f, tT, uT, duT, p)
    return TaylorMethodCache(
        u,
        uprev,
        similar(u),
        zero(rate_prototype),
        zero(rate_prototype),
        tT,
        uT,
        duT,
        uauxT,
        TaylorIntegration._parse_eqs_val(parse_eqs),
        rv,
    )
end

# This method is used for DynamicalODEFunction's (`parse_eqs=false`): tmpT1 and arrT1
# must have the proper type to build `TaylorMethodCache`
function ODEqCore.alg_cache(
    alg::TaylorMethodParams,
    u::ArrayPartition,
    rate_prototype,
    uEltypeNoUnits,
    uBottomEltypeNoUnits,
    tTypeNoUnits,
    uprev,
    uprev2,
    f,
    t,
    dt,
    reltol,
    p,
    calck,
    ::Val{true},
    ::ODEqCore.DEVerbosity
)
    order = alg.order
    tT = Taylor1(typeof(t), order)
    tT[0] = t
    uT = Taylor1.(u, order)
    tT = TaylorIntegration._jet_time(tT, uT)
    duT = zero.(Taylor1.(u, order))
    uauxT = similar(uT)
    parse_eqs, rv = TaylorIntegration._determine_parsing!(alg.parse_eqs, f, tT, uT, duT, p)
    return TaylorMethodCache(
        u,
        uprev,
        similar(u),
        zero(rate_prototype),
        zero(rate_prototype),
        tT,
        uT,
        duT,
        uauxT,
        TaylorIntegration._parse_eqs_val(parse_eqs),
        rv,
    )
end

function ODEqCore.alg_cache(
    alg::TaylorMethodParams,
    u,
    rate_prototype,
    uEltypeNoUnits,
    uBottomEltypeNoUnits,
    tTypeNoUnits,
    uprev,
    uprev2,
    f,
    t,
    dt,
    reltol,
    p,
    calck,
    ::Val{false},
    ::ODEqCore.DEVerbosity
)
    order = alg.order
    tT, uT = TaylorIntegration.init_expansions(t, u, order)
    parse_eqs, rv = TaylorIntegration._determine_parsing!(alg.parse_eqs, f, tT, uT, p)
    return TaylorMethodConstantCache(
        tT,
        uT,
        TaylorIntegration._parse_eqs_val(parse_eqs),
        rv,
    )
end

function ODEqCore.initialize!(integrator, c::TaylorMethodConstantCache)
    (; u, t, f, p) = integrator
    tT = c.tT
    TaylorIntegration._update_time!(tT, t, u)
    TaylorSeries.zero!(c.uT)
    c.uT[0] = u
    TaylorIntegration.__jetcoeffs!(c.parse_eqs, f, tT, c.uT, p, c.rv)
    # FSAL stuff
    integrator.kshortsize = 2
    integrator.k = typeof(integrator.k)(undef, integrator.kshortsize)
    integrator.fsalfirst = integrator.f(integrator.uprev, integrator.p, integrator.t) # Pre-start fsal
    integrator.stats.nf += 1
    # Avoid undefined entries if k is an array of arrays
    integrator.fsallast = zero(integrator.fsalfirst)
    integrator.k[1] = integrator.fsalfirst
    integrator.k[2] = integrator.fsallast
end

function ODEqCore.perform_step!(integrator, cache::TaylorMethodConstantCache)
    (; u, t, dt, f, p) = integrator
    tT = cache.tT
    u = evaluate(cache.uT, dt)
    TaylorIntegration._update_time!(tT, t + dt, u)
    cache.uT[0] = u
    TaylorIntegration.__jetcoeffs!(cache.parse_eqs, f, tT, cache.uT, p, cache.rv)
    k = f(u, p, t + dt) # For the interpolation, needs k at the updated point
    integrator.stats.nf += 1
    integrator.fsallast = k
    integrator.k[1] = integrator.fsalfirst
    integrator.k[2] = integrator.fsallast
    integrator.u = u
end

function ODEqCore.initialize!(integrator, cache::TaylorMethodCache)
    (; u, t, dt, f, p) = integrator
    (; k, fsalfirst, tT, uT, duT, uauxT, parse_eqs, rv) = cache
    TaylorIntegration.__jetcoeffs!(parse_eqs, f, tT, uT, duT, uauxT, p, rv)
    # FSAL for interpolation
    integrator.fsalfirst = fsalfirst
    integrator.fsallast = k
    integrator.kshortsize = 1
    resize!(integrator.k, integrator.kshortsize)
    integrator.k[1] = integrator.fsalfirst
    # integrator.f(integrator.fsalfirst,integrator.uprev,integrator.p,integrator.t)
    integrator.fsalfirst = constant_term.(duT)
    integrator.stats.nf += 1
end

function ODEqCore.perform_step!(integrator, cache::TaylorMethodCache)
    (; t, dt, u, f, p) = integrator
    (; k, tT, uT, duT, uauxT, parse_eqs, rv) = cache
    evaluate!(uT, dt, u)
    TaylorIntegration._update_time!(tT, t + dt, u)
    for i in eachindex(u)
        @inbounds uT[i][0] = u[i]
        @inbounds TaylorSeries.zero!(duT[i], 0)
    end
    TaylorIntegration.__jetcoeffs!(parse_eqs, f, tT, uT, duT, uauxT, p, rv)
    k = constant_term.(duT) # For the interpolation, needs k at the updated point
    integrator.stats.nf += 1
end

ODEqCore.get_fsalfirstlast(cache::TaylorMethodCache, u) = (cache.fsalfirst, cache.k)

ODEqCore.stepsize_controller!(integrator, alg::TaylorMethodParams) =
    clamp(TaylorIntegration.stepsize(integrator.cache.uT, integrator.opts.abstol,
        integrator.opts.reltol), abs(integrator.opts.dtmin), abs(integrator.opts.dtmax))
# Step proposed by the Taylor series, made exact w.r.t. the time variable (`t + dt` exact; see
# `TaylorIntegration._exact_step`), as in `taylorinteg`. OrdinaryDiffEqCore calls
# `step_accept_controller!` after updating `integrator.t`, so `t` is the new time; since the step
# is already exact, the rounding of `dtpropose` in `calc_dt_propose!` leaves it unchanged.
_exact_dt(integrator, q) = abs(TaylorIntegration._exact_step(integrator.t, integrator.tdir * q,
    last(integrator.sol.prob.tspan), Int(integrator.tdir)))

ODEqCore.step_accept_controller!(integrator, alg::TaylorMethodParams, q) = _exact_dt(integrator, q)

function DiffEqBase.solve(
    prob::DiffEqBase.AbstractODEProblem{uType,tupType,isinplace},
    alg::TaylorMethodParams,
    args...;
    verbose = true,
    kwargs...,
) where {uType,tupType,isinplace}

    # SciMLBase.unwrapped_f(prob.f)

    f = prob.f
    parse_eqs = haskey(kwargs, :parse_eqs) ? kwargs[:parse_eqs] : true # `true` is the default
    if !isinplace && typeof(prob.u0) <: AbstractArray
        ### TODO: allow `parse_eqs=true` for DynamicalODEFunction
        if prob.f isa DynamicalODEFunction
            f1! = (dv, v, u, p, t) -> (dv .= prob.f.f1(v, u, p, t); 0)
            f2! = (du, v, u, p, t) -> (du .= prob.f.f2(v, u, p, t); 0)
            _alg = TaylorMethod(alg.order, parse_eqs = false)
            ### workaround use of `SVector` with oop `DynamicalODEProblem`
            ### TODO: add proper support for oop problems with arrays
            if eltype(prob.u0.x) <: SVector
                _u0 = ArrayPartition(SizedArray{Tuple{length(prob.u0.x[1])}}.(prob.u0.x))
            else
                _u0 = prob.u0
            end
            _prob = DynamicalODEProblem(
                f1!,
                f2!,
                _u0.x[1],
                _u0.x[2],
                prob.tspan,
                prob.p;
                prob.kwargs...,
            )
        else
            f! = (du, u, p, t) -> (du .= f(u, p, t); 0)
            _alg = TaylorMethod(alg.order; parse_eqs)
            _prob = ODEProblem(f!, prob.u0, prob.tspan, prob.p; prob.kwargs...)
        end
    else
        _alg = TaylorMethod(alg.order; parse_eqs)
        _prob = prob
    end

    # Change default val of reltol (to zero), dtmin (to zero(T)) and
    # dtmax (to T(Inf)), if not explicitly specified
    kwargspairs = Pair{Symbol, Number}[]
    if !haskey(kwargs, :reltol)
        # kwargs = (kwargs..., :reltol => zero(kwargs[:abstol]))
        push!(kwargspairs, :reltol => zero(kwargs[:abstol]))
    end
    integrator = DiffEqBase.__init(_prob, _alg, args...)
    TType = TS.numtype(integrator.t)
    if !haskey(kwargs, :dtmin)
        # kwargs = (kwargs..., :dtmin => zero(TType))
        push!(kwargspairs, :dtmin => zero(TType))
    end
    if !haskey(kwargs, :dtmax)
        # kwargs = (kwargs..., :dtmax => TType(Inf))
        push!(kwargspairs, :dtmax => integrator.tdir * TType(Inf))
    end
    integrator = DiffEqBase.__init(_prob, _alg, args...; kwargs..., kwargspairs...)
    # Override handle_dt! setting of initial dt
    integrator.dt =
        integrator.tdir * _exact_dt(integrator,
            clamp(TaylorIntegration.stepsize(integrator.cache.uT, integrator.opts.abstol,
                integrator.opts.reltol), abs(integrator.opts.dtmin), abs(integrator.opts.dtmax)))
    DiffEqBase.solve!(integrator)
    integrator.sol
end

# used in continuous callbacks and related methods to update Taylor expansions cache
function update_jetcoeffs_cache!(u, f, p, cache::TaylorMethodCache)
    (; tT, uT, duT, uauxT, parse_eqs, rv) = cache
    @inbounds for i in eachindex(u)
        @inbounds uT[i][0] = u[i]
        @inbounds TaylorSeries.zero!(duT[i], 0)
    end
    TaylorIntegration.__jetcoeffs!(parse_eqs, f, tT, uT, duT, uauxT, p, rv)
    return nothing
end

# This function was modified from OrdinaryDiffEq.jl; MIT-licensed
# _ode_addsteps! overload for ::TaylorMethodCache to handle continuous
# and vector callbacks with TaylorIntegration.jl via the common interface
function ODEqCore._ode_addsteps!(
    k,
    t,
    uprev,
    u,
    dt,
    f,
    p,
    cache::TaylorMethodCache,
    always_calc_begin = false,
    allow_calc_end = true,
    force_calc_end = false,
)
    ### TODO: check, and if necessary, reset timestep after callback (!)
    if length(k) < 2 || always_calc_begin
        if typeof(cache) <: ODEqCore.OrdinaryDiffEqMutableCache
            rtmp = similar(u, eltype(eltype(k)))
            f(rtmp, uprev, p, t)
            copyat_or_push!(k, 1, rtmp)
            f(rtmp, u, p, t + dt)
            copyat_or_push!(k, 2, rtmp)
        else
            copyat_or_push!(k, 1, f(uprev, p, t))
            copyat_or_push!(k, 2, f(u, p, t + dt))
        end
    end
    TaylorIntegration._update_time!(cache.tT, t + dt, u)
    update_jetcoeffs_cache!(u, f, p, cache)
    nothing
end

function DiffEqBase.interp_summary(
    ::Type{cacheType},
    dense::Bool,
) where {cacheType<:TaylorMethodCache}
    dense ? "Taylor series polynomial evaluation" : "1st order linear"
end

# used when idxs gives back multiple values
function ODEqCore._ode_interpolant!(
    out,
    Θ,
    dt,
    y₀,
    y₁,
    k,
    cache::TaylorMethodCache,
    idxs,
    T::Type{Val{TI}},
    differential_vars,
) where {TI}
    Θm1 = Θ - 1
    @inbounds for i in eachindex(out)
        out[i] = cache.uT[i](Θm1 * dt)
    end
    out
end
# used when idxs gives back a single value
function ODEqCore._ode_interpolant(
    Θ,
    dt,
    y₀,
    y₁,
    k,
    cache::TaylorMethodCache,
    idxs,
    T::Type{Val{TI}},
    differential_vars,
) where {TI}
    Θm1 = Θ - 1
    return cache.uT[idxs](Θm1 * dt)
end

# `SciMLBase.init` (unlike the `solve` method above, which calls `DiffEqBase.__init`)
# wraps `f.f` of in-place problems in a `FunctionWrappersWrapper` (AutoSpecialize). That
# wrapper is not `isbits`, so `Val(f)` / `Val{f}` in TaylorIntegration (parsed `jetcoeffs!`)
# throws a `TypeError`. `unwrapped_f` recovers the user's function (identity if not wrapped).
@inline TaylorIntegration.__jetcoeffs!(
    ::Val{false},
    f::ODEFunction,
    t,
    x::Taylor1{U},
    params,
    rv::RetAlloc{Taylor1{U}},
) where {U} = TaylorIntegration.__jetcoeffs!(Val(false), unwrapped_f(f.f), t, x, params, rv)
@inline TaylorIntegration.__jetcoeffs!(
    ::Val{true},
    f::ODEFunction,
    t,
    x::Taylor1{U},
    params,
    rv::RetAlloc{Taylor1{U}},
) where {U} = TaylorIntegration.__jetcoeffs!(Val(true), unwrapped_f(f.f), t, x, params, rv)
@inline TaylorIntegration.__jetcoeffs!(
    ::Val{false},
    f::ODEFunction,
    t,
    x::AbstractArray{Taylor1{U},N},
    dx,
    xaux,
    params,
    rv::RetAlloc{Taylor1{U}},
) where {U,N} = TaylorIntegration.__jetcoeffs!(Val(false), unwrapped_f(f.f), t, x, dx, xaux, params, rv)
@inline TaylorIntegration.__jetcoeffs!(
    ::Val{true},
    f::ODEFunction,
    t,
    x::AbstractArray{Taylor1{U},N},
    dx,
    xaux,
    params,
    rv::RetAlloc{Taylor1{U}},
) where {U,N} = TaylorIntegration.__jetcoeffs!(Val(true), unwrapped_f(f.f), t, x, dx, xaux, params, rv)

# NOTE: DynamicalODEFunction assumes x is a vector
# @inline TaylorIntegration.__jetcoeffs!(::Val{false}, f::DynamicalODEFunction, t, x::Taylor1{U}, params,
#     rv::RetAlloc{Taylor1{U}}) where {U} = TaylorIntegration.__jetcoeffs!(Val(false), f, t, x, params)
# @inline TaylorIntegration.__jetcoeffs!(::Val{true},  f::DynamicalODEFunction, t, x::Taylor1{U}, params,
#     rv::RetAlloc{Taylor1{U}}) where {U} = TaylorIntegration.__jetcoeffs!(Val(true), f, t, x, params, rv)
@inline TaylorIntegration.__jetcoeffs!(
    ::Val{false},
    f::DynamicalODEFunction,
    t,
    x::ArrayPartition,
    dx,
    xaux,
    params,
    rv::RetAlloc,
) = TaylorIntegration.jetcoeffs!(f, t, vec(x), vec(dx), xaux, params)
# NOTE: `parse_eqs=true` not implemented for `DynamicalODEFunction`
# @inline TaylorIntegration.__jetcoeffs!(::Val{true},  f::DynamicalODEFunction, t, x::ArrayPartition, dx, xaux, params,
#     rv::RetAlloc) = TaylorIntegration.__jetcoeffs!(Val(true), f, t, vec(x), vec(dx), params, rv)

TaylorIntegration._determine_parsing!(parse_eqs::Bool, f::ODEFunction, t, x, params) =
    TaylorIntegration._determine_parsing!(parse_eqs, unwrapped_f(f.f), t, x, params)
TaylorIntegration._determine_parsing!(parse_eqs::Bool, f::ODEFunction, t, x, dx, params) =
    TaylorIntegration._determine_parsing!(parse_eqs, unwrapped_f(f.f), t, x, dx, params)
end
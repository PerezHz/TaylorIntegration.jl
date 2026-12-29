# This file is part of the TaylorIntegration.jl package; MIT licensed

"""
    _stored_value(x::Taylor1)
    _stored_value(x::TaylorN)
    _stored_value(x::T) where {T<:Number}

Return a value suitable for storage in solution arrays and integration caches.

Taylor polynomials are copied into fresh coefficient storage with
`TaylorSeries.identity!`, `isbits` numbers are stored directly, and other
`Number` subtypes fall back to `deepcopy`. This gives mutable number-like
values snapshot semantics while avoiding unnecessary copies for immutable scalar
values.
"""
@inline function _stored_value(x::Taylor1{U}) where {U<:Number}
    y = zero(x)
    TS.identity!(y, x)
    return y
end

@inline function _stored_value(x::TaylorN{U}) where {U<:Number}
    y = zero(x)
    TS.identity!(y, x)
    return y
end

@inline _stored_value(x::T) where {T<:Number} =
    Base.isbitstype(T) ? x : deepcopy(x)

"""
    _copy_value!(dest::Taylor1{U}, src::Taylor1{U}) where {U<:Number}
    _copy_value!(dest::TaylorN{U}, src::TaylorN{U}) where {U<:Number}
    _copy_value!(dest::T, src::T) where {T<:Number}

Copy `src` into reusable storage `dest` when possible and return the stored
value.

Matching `Taylor1` and `TaylorN` values with compatible lengths are updated in
place with `TaylorSeries.identity!`, preserving the object already held by the
cache. If the Taylor polynomial storage is incompatible, or if the value is an
immutable scalar-like number, the method returns a fresh [`_stored_value`](@ref)
instead. Use [`_store_value!`](@ref) when the caller has an array slot that can
be updated directly.
"""
@inline function _copy_value!(dest::Taylor1{U}, src::Taylor1{U}) where {U<:Number}
    # Several unsaved entries may share the same Taylor1(NaN, 0).
    length(dest) == length(src) > 1 || return _stored_value(src)
    TS.identity!(dest, src)
    return dest
end

@inline function _copy_value!(dest::TaylorN{U}, src::TaylorN{U}) where {U<:Number}
    length(dest) == length(src) || return _stored_value(src)
    TS.identity!(dest, src)
    return dest
end

@inline _copy_value!(dest::T, src::T) where {T<:Number} = _stored_value(src)

"""
    _store_value!(dest::AbstractVector{U}, src::U, i) where {U<:Number}
    _store_value!(dest::AbstractMatrix{U}, src::U, i, j) where {U<:Number}

Store `src` in `dest[i]` or `dest[i, j]`, reusing an already assigned mutable
Taylor slot when possible.

This is the slot-aware wrapper around [`_copy_value!`](@ref). If the element
type is `isbits` or the slot has not been assigned yet, a fresh
[`_stored_value`](@ref) is assigned. Otherwise, the existing slot value is
updated in place when possible, and replaced only when necessary.
"""
@inline function _store_value!(dest::AbstractVector{U}, src::U, i) where {U<:Number}
    if Base.isbitstype(U) || !isassigned(dest, i)
        @inbounds dest[i] = _stored_value(src)
    else
        @inbounds dest[i] = _copy_value!(dest[i], src)
    end
    return nothing
end

@inline function _store_value!(dest::AbstractMatrix{U}, src::U, i, j) where {U<:Number}
    if Base.isbitstype(U) || !isassigned(dest, i, j)
        @inbounds dest[i, j] = _stored_value(src)
    else
        @inbounds dest[i, j] = _copy_value!(dest[i, j], src)
    end
    return nothing
end

"""
    _stored_state(q0::AbstractVector{U}) where {U<:Number}

Return a freshly allocated state vector whose entries are independent stored
values copied from `q0`.

This is used for working initial conditions that may contain mutable Taylor
polynomials. It preserves the values from `q0` without aliasing the user's input
or later cache mutations.
"""
function _stored_state(q0::AbstractVector{U}) where {U<:Number}
    return _copy_state!(similar(q0), q0)
end

"""
    _copy_state!(dest::AbstractVector{U}, src::AbstractVector{U}) where {U<:Number}

Copy `src` into the reusable state vector `dest`.

Each element is stored through [`_store_value!`](@ref), so compatible Taylor
entries are updated in place and incompatible or scalar entries are replaced in
the vector slot.
"""
function _copy_state!(dest::AbstractVector{U}, src::AbstractVector{U}) where {U<:Number}
    @inbounds for i in eachindex(dest, src)
        _store_value!(dest, src[i], i)
    end
    return dest
end

"""
    _store_state!(xv::AbstractVector, nsteps::Int, x0::Number)
    _store_state!(
        xv::AbstractMatrix{U},
        nsteps::Int,
        x0::AbstractVector{U},
    ) where {U<:Number}

Store the scalar `x0` in `xv[nsteps]` or the state vector `x0` in column
`nsteps` of `xv`. For vector-valued states, previously assigned
non-isbits entries are reused when possible, so cache reuse does not require
allocating new Taylor polynomial objects for every stored state.

The integrator stores vector-valued states internally as `variables x steps`.
For immutable `isbits` element types, values are assigned directly. For mutable
Taylor-valued states, unassigned slots receive independent stored copies and
assigned slots are updated in place through [`_store_value!`](@ref).
"""
function _store_state!(xv::AbstractVector, nsteps::Int, x0::Number)
    xv[nsteps] = x0
    return nothing
end

function _store_state!(xv::AbstractMatrix{U}, nsteps::Int,
        x0::AbstractVector{U}) where {U<:Number}
    @inbounds for i in eachindex(x0)
        _store_value!(xv, x0[i], i, nsteps)
    end
    return nothing
end

"""
    _promote_state(x0::Number, t0)
    _promote_state(q0::Vector, t0)

Return the initial condition `x0` promoted with `t0`. For several dependent
variables, convert the components of `q0` to the type obtained by promoting
`first(q0)` with `t0`.
"""
_promote_state(x0::Number, t0) = first(promote(x0, t0))
function _promote_state(q0::Vector, t0)
    U = typeof(_promote_state(first(q0), t0))
    return convert(Vector{U}, q0)
end

# taylorinteg
function taylorinteg(
    f,
    q0::Union{U,Vector{U}},
    t0::T,
    tmax::S,
    order::Int,
    abstol::V,
    params = nothing;
    maxsteps::Int = 500,
    parse_eqs::Bool = true,
    dense::Bool = true,
    g::G = nothing,
    eventorder::Int = 0,
    newtoniter::Int = 10,
    nrabstol::Union{Nothing,Real} = nothing,
    reltol::V = zero(V),
    minstepsize::V = zero(V),
    maxstepsize::V = V(Inf)
) where {G,U<:Number,T<:Real,S<:Real,V<:Real}

    # Promote integer initial conditions and mixed time and tolerance types
    if U <: Integer || T !== S || T !== V
        t0, tmax, abstol, reltol, minstepsize, maxstepsize, _ = promote(
            t0, tmax, abstol, reltol, minstepsize, maxstepsize, one(Float64))
        q0 = _promote_state(q0, t0)
    end

    # Allocation
    output = _step_output(dense)
    q0 = _common_order(q0)
    cache = init_cache(output, t0, q0, maxsteps, order, f, params; parse_eqs)
    return taylorinteg!(output, f, q0, t0, tmax, abstol, cache, params; maxsteps,
                        g, eventorder, newtoniter, nrabstol, reltol, minstepsize,
                        maxstepsize, copy_solution=Val(false))
end

@doc doc"""
    taylorinteg(f, x0, t0, tmax, order, abstol, params[=nothing]; kwargs... )

General-purpose Taylor integrator for the explicit ODE ``\dot{x}=f(x, p, t)``,
where `p` are the parameters encoded in `params`.
The initial conditions are specified by `x0` at time `t0`; `x0` may be of type `T<:Number`
or `Vector{T}`, with `T` including `TaylorN{T}`; the latter case
is of interest for [jet transport applications](@ref jettransport).

The equations of motion are specified by the function `f`; we follow the same
convention of `DifferentialEquations.jl` to define this function, i.e.,
`f(x, p, t)` or `f!(dx, x, p, t)`; see the examples below.

The functions returns a `TaylorSolution`, whose fields are `t` and `x`; they represent,
respectively, a vector with the values of time (independent variable),
and a vector with the computed values of
the dependent variable(s). When the keyword argument `dense` is set to `true`, it also
outputs in the field `p` the Taylor polynomial expansion computed at each time step.
The integration stops when time is larger than `tmax`, in which case the last returned
value(s) correspond to `tmax`, or when the number of saved steps is larger
than `maxsteps`.

The integration method uses polynomial expansions on the independent variable
of order `order`; the parameter `abstol` serves to define the
time step using the last two Taylor coefficients of the expansions.
Make sure you use a *large enough* `order` to assure convergence.

Currently, the recognized keyword arguments are:
- `maxsteps[=500]`: maximum number of integration steps.
- `parse_eqs[=true]`: use the specialized method of `jetcoeffs!` created
    with [`@taylorize`](@ref).
- `dense[=true]`: output the Taylor polynomial expansion at each time step.
- `g[=nothing]`: event function for root finding with vector initial conditions.
- `eventorder[=0]`: order of the derivative of the event function whose roots are computed.
- `newtoniter[=10]`: maximum number of Newton-Raphson iterations per detected root.
- `nrabstol[=eps(T)]`: allowed tolerance for the Newton-Raphson process, where
    `T` is the type of `abstol` after promotion.

For root finding, the function `g(dx, x, params, t)` returns a tuple
`(cond1, cond2)`, where `cond1` is a `Bool` and `cond2` is a `Taylor1`.
If `cond1` is `true` at both ends of a step and `cond2` changes sign,
`taylorinteg` finds the crossing using a Newton-Raphson process. With
`eventorder=n`, it searches for the roots of the `n`-th derivative of `cond2`.
The fields `tevents`, `xevents` and `gresids` of the solution contain the
times, states and residuals at the crossings, respectively.

A root within machine precision of the final time, relative to the length of
the integration interval, is treated as an endpoint. At most one crossing per
step is detected. Decrease `maxstepsize` if several crossings may occur within a step.

## Examples

For one dependent variable the function `f` defines the RHS of the equation of
motion, returning the value of ``\dot{x}``. The arguments of
this function are `(x, p, t)`, where `x` are the dependent variables, `p` are
the paremeters and `t` is the independent variable.

For several (two or more) dependent variables, the function `f!` defines
the RHS of the equations of motion, mutating (in-place) the (preallocated) vector
with components of ``\dot{x}``. The arguments of this function are `(dx, x, p, t)`,
where `dx` is the preallocated vector of ``\dot{x}``, `x` are the dependent
variables, `p` are the paremeters entering the ODEs and `t` is the independent
variable. The function may return this vector or simply `nothing`.

```julia
using TaylorIntegration

f(x, p, t) = x^2

sol = taylorinteg(f, 3, 0.0, 0.3, 25, 1.0e-20, maxsteps=100 )

function f!(dx, x, p, t)
    for i in eachindex(x)
        dx[i] = x[i]^2
    end
    return nothing
end

sol = taylorinteg(f!, [3, 3], 0.0, 0.3, 25, 1.0e-20, maxsteps=100 )

# Find the times at which the first component reaches 6.
g(dx, x, p, t) = (true, x[1] - 6)
sol = taylorinteg(f!, [3, 3], 0.0, 0.3, 25, 1.0e-20; g)
sol.tevents
```

""" taylorinteg


# Integrate and return results evaluated at given time
@doc doc"""
    taylorinteg(f, x0, trange, order, abstol, params[=nothing]; kwargs... )

General-purpose Taylor integrator for the explicit ODE
``\dot{x}=f(x,p,t)`` with initial condition specified by `x0::{T<:Number}`
or `x0::Vector{T}` at time `t0`.

The method returns a `TaylorSolution` whose field `x` represents the computed values of
the dependent variable(s), evaluated *only* at the times specified by
the range `trange`. With the keyword argument `g`, the search for crossings
is performed at each integration step, independently of `trange`.

## Examples

```julia
sol = taylorinteg(f, 3, 0.0:0.001:0.3, 25, 1.0e-20, maxsteps=100 )

sol = taylorinteg(f!, [3, 3], 0.0:0.001:0.3, 25, 1.0e-20; g, maxsteps=100 );

```

"""
function taylorinteg(
    f,
    q0::Union{U,Vector{U}},
    trange::AbstractVector{T},
    order::Int,
    abstol::V,
    params = nothing;
    maxsteps::Int = 500,
    parse_eqs::Bool = true,
    g::G = nothing,
    eventorder::Int = 0,
    newtoniter::Int = 10,
    nrabstol::Union{Nothing,Real} = nothing,
    reltol::V = zero(V),
    minstepsize::V = zero(V),
    maxstepsize::V = V(Inf)
) where {G,U<:Number,T<:Real,V<:Real}

    # Root finding also accepts, e.g., trange = Real[0f0, 1.0] with abstol::Float64.
    # Keep the prescribed times in this case.
    promote_times = isnothing(g) ? T !== V : !(abstol isa T)
    if U <: Integer || promote_times
        t0, abstol, reltol, minstepsize, maxstepsize, _ = promote(
            first(trange), abstol, reltol, minstepsize, maxstepsize, one(Float64))
        q0 = _promote_state(q0, t0)
        trange = trange .* one(t0)
    end

    # Check if trange is increasingly or decreasingly sorted
    @assert (issorted(trange) || issorted(trange, rev = true)) "`trange` or `reverse(trange)` must be sorted"

    # Allocation
    q0 = _common_order(q0)
    cache = init_cache(TimeRangeOutput(trange), q0, maxsteps, order, f, params; parse_eqs)
    return taylorinteg!(f, q0, trange, abstol, cache, params; maxsteps,
                        g, eventorder, newtoniter, nrabstol, reltol, minstepsize,
                        maxstepsize, copy_solution=Val(false))
end

"""
    _working_state!(::ScalarCache, output, x0::Number)
    _working_state!(cache::VectorCache, ::AbstractStepOutput, q0::Vector)
    _working_state!(cache::VectorTRangeCache, ::TimeRangeOutput, q0::Vector)

For one dependent variable, return `(x0, nothing)`. For several dependent
variables, copy the initial conditions `q0` into `cache.x0` and return
`(cache.x0, nothing)` or `(cache.x0, cache.x1)`. The auxiliary vector
`cache.x1` is used to evaluate the solution at the times specified by `trange`.
"""
function _working_state!(cache::ScalarCache, output, x0::Number)
    if output isa AbstractStepOutput && cache.borrowed_times
        throw(ArgumentError("Expected a range of output times"))
    end
    return x0, nothing
end
function _working_state!(cache::VectorCache, ::AbstractStepOutput, q0::Vector)
    # Specify the type of x0 here to keep the type parameters of VectorCache.
    x0 = cache.x0::typeof(q0)
    return _copy_state!(x0, q0), nothing
end
_working_state!(cache::VectorTRangeCache, ::TimeRangeOutput, q0::Vector) =
    (_copy_state!(cache.x0, q0), cache.x1)

"""
    _evaluate_step!(x::Taylor1, δt, dest)
    _evaluate_step!(x::Vector, δt, dest)

Evaluate the Taylor expansion(s) `x` at `δt`. For one dependent variable,
return `evaluate(x, δt)`. For several dependent variables, store the result
in the preallocated vector `dest` and return it.
"""
_evaluate_step!(x::Taylor1, δt, dest) = evaluate(x, δt)

function _evaluate_step!(x::Vector, δt, dest)
    evaluate!(x, δt, dest)
    return dest
end

"""
    _final_time(t0, tmax)

Return `tmax` in the type of `t0` so that [`_exact_step`](@ref) uses the
same type for both endpoints. Throw an `ArgumentError` if the conversion
changes the integration interval.
"""
function _final_time(t0::T, tmax::Real) where {T<:Real}
    tmax isa T && return tmax
    tf = convert(T, tmax)
    tf == tmax || throw(ArgumentError("The final time must be exactly representable as $T"))
    return tf
end

# taylorinteg!
function taylorinteg!(::Val{D}, f::F, q0, t0, tmax, abstol, cache, params; kwargs...) where {D,F}
    return taylorinteg!(_step_output(D), f, q0, t0, tmax, abstol, cache, params; kwargs...)
end

function taylorinteg!(
    f::F,
    q0::Union{U,Vector{U}},
    trange::AbstractVector{T},
    abstol::T,
    cache::Union{ScalarCache,VectorTRangeCache},
    params;
    kwargs...
) where {F,T<:Real,U<:Number}
    return taylorinteg!(TimeRangeOutput(trange), f, q0, first(trange), last(trange),
                        abstol, cache, params; kwargs...)
end

function taylorinteg!(
    output::AbstractOutput,
    f::F,
    q0::Union{U,Vector{U}},
    t0::Real,
    tmax::Real,
    abstol::T,
    cache::AbstractTaylorIntegrationCache,
    params;
    maxsteps::Int = 500,
    reltol::T = zero(T),
    minstepsize::T = zero(T),
    maxstepsize::T = T(Inf),
    copy_solution::Val = Val(true),
    g::G = nothing,
    eventorder::Int = 0,
    newtoniter::Int = 10,
    nrabstol::Union{Nothing,Real} = nothing,
    step_kwargs::NamedTuple = (;)
) where {F,G,T<:Real,U<:Number}

    # Initial conditions
    tmax = _final_time(t0, tmax)
    events = if !isnothing(g)
        tol = isnothing(nrabstol) ? eps(T) : nrabstol
        RootFindingCache(g, cache, q0, t0, maxsteps, eventorder, newtoniter, tol)
    end
    x0, sample = _working_state!(cache, output, q0)
    update_cache!(cache, t0, x0)
    init_output!(output, cache, t0, tmax, q0)
    sign_tstep = copysign(1, tmax - t0)

    # Integration
    nsteps = 1
    iter = 2 # next index in cache.xv
    previous = nothing
    while sign_tstep * t0 < sign_tstep * tmax
        δt = taylorstep!(cache, f, abstol, params, reltol, minstepsize, maxstepsize;
                         step_kwargs...)
        if iszero(δt)
            @warn("""The step-size is zero; aborting integration.""")
            break
        end
        # Below, δt has the proper sign according to the direction of the integration
        δt = _exact_step(t0, sign_tstep * δt, tmax, sign_tstep)
        if iszero(δt)
            @warn("""The step-size is below the resolution of the time variable; aborting integration.""")
            break
        end

        x0 = _evaluate_step!(cache.x, δt, x0) # new initial condition
        tnext = t0 + δt
        # Several values of trange may correspond to the same integration step
        iter, done = save_step!(output, cache, iter, t0, tnext, sign_tstep, x0, sample)
        if !isnothing(events)
            laststep = tnext == tmax || nsteps == maxsteps
            previous = findroot!(events, cache, params, t0, δt, laststep, previous)
        end
        done && break

        t0 = tnext
        update_cache!(cache, t0, x0)
        nsteps += 1
        if nsteps > maxsteps
            @warn("""
            Maximum number of integration steps reached; exiting.
            """)
            break
        end
    end

    if !isnothing(events)
        return build_solution(copy_solution, output, cache, iter - 1, events)
    end
    return build_solution(copy_solution, output, cache, iter - 1)
end

@doc doc"""
    taylorinteg!(output, f, x0, t0, tmax, abstol, cache, params; kwargs...)
    taylorinteg!(output, f!, q0, t0, tmax, abstol, cache, params; kwargs...)
    taylorinteg!(f, x0, trange, abstol, cache, params; kwargs...)
    taylorinteg!(f!, q0, trange, abstol, cache, params; kwargs...)

Integrate using a preallocated `cache`, returning a [`TaylorSolution`](@ref).
This is the in-place, cache-mutating counterpart of [`taylorinteg`](@ref); callers
that pass the same cache repeatedly can avoid rebuilding the working Taylor polynomials.
For vector initial conditions, use the keyword argument `g` for root finding
as in [`taylorinteg`](@ref).

Use `TaylorIntegration.DenseOutput()` to store the Taylor polynomials at each
step or `TaylorIntegration.NonDenseOutput()` to save only the times and states.
The arguments `Val(true)` and `Val(false)` are also accepted, respectively.
With a `trange`, the solution is evaluated only at the prescribed times.
This uses `TaylorIntegration.TimeRangeOutput(trange)` internally. If the
integration stops early, unsaved values are set to `NaN`. If the
initial and final times are of different types, the final time must be
exactly representable in the type of the initial time.

The keyword `copy_solution` controls whether the returned solution owns its
storage:
- `copy_solution=Val(true)`: copy the returned arrays and dense polynomials out
  of the cache. This is the default for `taylorinteg!` and is safe when the cache
  will be reused while earlier solutions are still needed.
- `copy_solution=Val(false)`: return views or borrowed arrays backed by the
  cache. This avoids the final solution copy, but the returned solution may be
  overwritten by later reuse of the same cache.

Use [`taylorinteg`](@ref) for one-shot runs; it creates a private cache
and uses `copy_solution=Val(false)` internally to minimize allocations.
""" taylorinteg!

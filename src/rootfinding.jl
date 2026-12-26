# This file is part of the TaylorIntegration.jl package; MIT licensed

### `build_solution` methods for root-finding

@doc doc"""
    build_solution(t, x, p, tevents, xevents, gresids, nsteps, nevents)
    build_solution(t, x, tevents, xevents, gresids, nsteps, nevents)
    build_solution(copy_solution::Val, t, x, p, tevents, xevents, gresids, nsteps, nevents)
    build_solution(copy_solution::Val, t, x, tevents, xevents, gresids, nevents)

Helper function to build a [`TaylorSolution`](@ref) from a call to a
root-finding method of [`taylorinteg`](@ref).

When `copy_solution` is `Val(false)`, the returned solution borrows views of the
given arrays. When `copy_solution` is `Val(true)`, `t`, `x`, `p`, `tevents`,
`xevents` and `gresids` are copied into independent owned storage.

The step arrays are trimmed to `nsteps`, dense-output polynomial arrays are
trimmed to `nsteps - 1`, and event arrays are trimmed to `nevents - 1` because
`nevents` is maintained as the next insertion index. Vector state arrays are
stored internally as `variables x steps` and exposed through
[`TaylorSolution`](@ref) as `steps x variables`.
"""
build_solution(
    t::AbstractVector{T},
    x::Matrix{U},
    p::P,
    tevents::AbstractVector{U},
    xevents::Matrix{U},
    gresids::AbstractVector{U},
    nsteps::Int,
    nevents::Int,
) where {T,U,P<:Union{Nothing,Matrix{Taylor1{U}}}} = TaylorSolution(
    arraysol(t, nsteps),
    arraysol(x, nsteps),
    arraysol(p, nsteps - 1),
    arraysol(tevents, nevents - 1),
    arraysol(xevents, nevents - 1),
    arraysol(gresids, nevents - 1),
    nothing,
)

build_solution(
    copy_solution::Val{C},
    t::AbstractVector{T},
    x::Matrix{U},
    p::P,
    tevents::AbstractVector{U},
    xevents::Matrix{U},
    gresids::AbstractVector{U},
    nsteps::Int,
    nevents::Int,
) where {C,T,U,P<:Union{Nothing,Matrix{Taylor1{U}}}} = TaylorSolution(
    solution_array(copy_solution, t, nsteps),
    solution_array(copy_solution, x, nsteps),
    solution_array(copy_solution, p, nsteps - 1),
    solution_array(copy_solution, tevents, nevents - 1),
    solution_array(copy_solution, xevents, nevents - 1),
    solution_array(copy_solution, gresids, nevents - 1),
    nothing,
)

#### `build_solution` method for root-finding with time-ranges

build_solution(
    t::AbstractVector{T},
    x::Matrix{U},
    tevents::AbstractVector{U},
    xevents::Matrix{U},
    gresids::AbstractVector{U},
    nevents::Int,
) where {T,U} = TaylorSolution(
    t,
    transpose(x),
    nothing,
    arraysol(tevents, nevents - 1),
    arraysol(xevents, nevents - 1),
    arraysol(gresids, nevents - 1),
    nothing,
)

build_solution(
    copy_solution::Val{C},
    t::AbstractVector{T},
    x::Matrix{U},
    tevents::AbstractVector{U},
    xevents::Matrix{U},
    gresids::AbstractVector{U},
    nevents::Int,
) where {C,T,U} = TaylorSolution(
    solution_array(copy_solution, t),
    solution_array(copy_solution, transpose(x)),
    nothing,
    solution_array(copy_solution, tevents, nevents - 1),
    solution_array(copy_solution, xevents, nevents - 1),
    solution_array(copy_solution, gresids, nevents - 1),
    nothing,
)


"""
    RootFindingCache(g, q0, t0, n, eventorder, newtoniter, nrabstol)

Allocate the auxiliary arrays for the Newton-Raphson process and storage
for `n` crossings of the surface defined by `g`. The first component of
`g_old` indicates whether to look for a crossing in the previous step.
The second component is the coefficient of order `eventorder` of `g`.
"""
mutable struct RootFindingCache{G,T,U}
    g::G
    eventorder::Int
    newtoniter::Int
    nrabstol::T
    g_old::Tuple{Bool,U}
    tstart::T
    δt_old::T
    g_dg::Vector{Taylor1{U}}
    g_dg_val::Vector{U}
    x_val::Vector{U}
    evalaux::U
    tvS::Vector{U}
    xvS::Matrix{U}
    gvS::Vector{U}
    nevents::Int
end

function RootFindingCache(g::G, q0::Vector{U}, t0, n, eventorder, newtoniter, nrabstol) where {G,U}
    z = zero(first(q0))
    return RootFindingCache(g, eventorder, newtoniter, nrabstol, (false, z), t0, zero(t0),
        Vector{Taylor1{U}}(undef, 2), [zero(z), zero(z)], zero(q0), zero(z),
        similar(q0, n), similar(q0, length(q0), n), similar(q0, n), 1)
end

"""
    build_solution(copy_solution, output, cache, nsteps, events)

Build a [`TaylorSolution`](@ref) with the times, states and residuals at
the crossings found during the integration.
"""
function build_solution(copy_solution::Val, output::AbstractStepOutput, cache, nsteps,
                        events::RootFindingCache)
    (; tvS, xvS, gvS, nevents) = events
    return build_solution(copy_solution, cache.tv, cache.xv, psol(output, cache),
                          tvS, xvS, gvS, nsteps, nevents)
end

function build_solution(copy_solution::Val, output::TimeRangeOutput, cache, nsaved,
                        events::RootFindingCache)
    (; tvS, xvS, gvS, nevents) = events
    return build_solution(copy_solution, output, cache, nsaved, tvS, xvS, gvS, nevents)
end

"""
    surfacecrossing(g_old, g_now, eventorder::Int)
    surfacecrossing(a::Number, b::Number)

Return `true` if the first component of both event tuples is `true`
and the coefficients of order `eventorder` have constant terms of
opposite signs. If the coefficients `a` and `b` are given, check only
the signs of their constant terms.
"""
function surfacecrossing(
    g_old::Tuple{Bool,Taylor1{T}},
    g_now::Tuple{Bool,Taylor1{T}},
    eventorder::Int,
) where {T<:Number}
    (g_old[1] && g_now[1]) || return false
    return surfacecrossing(g_old[2][eventorder], g_now[2][eventorder])
end

function surfacecrossing(a::Number, b::Number)
    g_product = constant_term(a) * constant_term(b)
    return g_product < zero(g_product)
end

"""
    nrconvergencecriterion(g_val, nrabstol::T, nriter::Int, newtoniter::Int) where {T<:Real}

A rudimentary convergence criterion for the Newton-Raphson root-finding process.
`g_val` may be either a `Real`, `Taylor1{T}` or a `TaylorN{T}`, where `T<:Real`.
Returns `true` if: 1) the absolute value of `g_val`, the value of the event function
`g` evaluated at the
current estimated root by the Newton-Raphson process, is less than the `nrabstol`
tolerance; and 2) the number of iterations `nriter` of the Newton-Raphson process
is less than the maximum allowed number of iterations, `newtoniter`; otherwise,
returns `false`.
"""
nrconvergencecriterion(
    g_val::U,
    nrabstol::T,
    nriter::Int,
    newtoniter::Int,
) where {U<:Number,T<:Real} = abs(constant_term(g_val)) > nrabstol && nriter ≤ newtoniter

# Evaluating at an ordinary number needs no auxiliary. When the Newton iterate
# is itself a Taylor series, reuse the pre-allocated auxiliary supplied by the
# calling integration routine to avoid allocations during evaluation.
@inline _evaluate_root!(a, x, dest, evalaux) = evaluate!(a, x, dest)

@inline function _evaluate_root!(
    a::AbstractArray{Taylor1{U}},
    x::U,
    dest::AbstractArray{U},
    evalaux::U,
) where {U<:Union{Taylor1,TaylorN}}
    return evaluate!(a, x, dest, evalaux)
end

"""
    _shifted_polynomial(a, δt)

Expand `a` about `δt` by Horner's rule. This is used to evaluate the
event function at the end of the last step without evaluating the
equations of motion again.
"""
function _shifted_polynomial(a, δt)
    b = _stored_value(a)
    for j in 1:order(b), k in order(b):-1:j
        b[k-1] += δt * b[k]
    end
    return b
end

"""
    findroot!(events, cache, params, t0, δt, laststep)

Look for a sign change of the derivative of order `eventorder` of the
event function in the step ending at `t0`. Both values of the first
component of the event function must be `true`. Use the Taylor expansion
about `t0` for the Newton-Raphson process.
"""
function findroot!(events::RootFindingCache{G,T,U}, cache, params, t0, δt, laststep) where {G,T,U}
    (; g, eventorder, g_old, δt_old) = events
    flag, g_val = g(cache.dx, cache.x, params, cache.t)
    if !flag
        events.g_old = (false, g_old[2])
        return nothing
    end

    # An event depending only on time need not have the same coefficients as x.
    if !(g_val isa Taylor1{U})
        g_val = Taylor1(U[c + zero(first(cache.x)[0]) for c in g_val.coeffs], order(g_val))
    end
    coeff = g_val[eventorder]
    if g_old[1] && surfacecrossing(g_old[2], coeff)
        findroot!(events, cache.x, g_val, t0, g_old[2], -δt_old, false)
    end

    if laststep
        # There is no next expansion at the final time. Check the sign
        # before evaluating the first component of g at the other endpoint.
        p = iszero(eventorder) ? g_val : derivative(g_val, eventorder)
        g_end = evaluate(p, δt)
        if surfacecrossing(p[0], g_end)
            x = _shifted_polynomial.(cache.x, δt)
            dx = _shifted_polynomial.(cache.dx, δt)
            if first(g(dx, x, params, cache.t + δt))
                findroot!(events, cache.x, p, t0, g_end, δt, true)
            end
        end
    else
        # The coefficients of g may be those of x or dx, which are reused.
        events.g_old = (true, _copy_value!(g_old[2], coeff))
        events.δt_old = δt
    end
    return nothing
end

"""
    _refine_root!(events, g_val, other, δt, laststep)

Refine the estimate of a crossing by the Newton-Raphson method. Return
the time relative to the center of the Taylor expansion and leave the
residual in `events.g_dg_val[1]`.
"""
function _refine_root!(events, g_val, other, δt, laststep)
    (; eventorder, g_dg, g_dg_val, evalaux, nrabstol, newtoniter) = events
    # For the last step g_val is already the derivative of order eventorder.
    # Use linear interpolation for the first guess.
    coeff = laststep ? g_val[0] : g_val[eventorder]
    slope = (other - coeff) / δt
    dt_nr = -coeff / slope
    g_dg[1] = laststep ? g_val : derivative(g_val, eventorder)
    g_dg[2] = derivative(g_dg[1])

    # Newton-Raphson iterations
    nriter = 1
    lo, hi = minmax(zero(δt), δt)
    _evaluate_root!(g_dg, dt_nr, g_dg_val, evalaux)
    while nrconvergencecriterion(g_dg_val[1], nrabstol, nriter, newtoniter)
        # Bisect the interval if the Newton iterate leaves it.
        same_sign = constant_term(g_dg_val[1]) * constant_term(coeff) > 0
        if same_sign == (δt > 0)
            lo = constant_term(dt_nr)
        else
            hi = constant_term(dt_nr)
        end
        dt_nr = dt_nr - g_dg_val[1] / g_dg_val[2]
        if !(lo <= constant_term(dt_nr) <= hi)
            dt_nr = (lo + hi) / 2 + zero(dt_nr)
        end
        _evaluate_root!(g_dg, dt_nr, g_dg_val, evalaux)
        nriter += 1
    end
    nriter == newtoniter + 1 && @warn("""
      Newton-Raphson did not converge for prescribed tolerance and maximum allowed iterations.
      """)
    return dt_nr
end

"""
    findroot!(events, x, g_val, t0, other, δt, laststep)

Refine the estimate of a crossing between `t0` and `t0 + δt` and store
the time, the value of the solution and the residual at the crossing.
"""
function findroot!(events::RootFindingCache, x, g_val, t0, other, δt, laststep)
    (; x_val, evalaux, g_dg_val, nevents) = events
    dt_nr = _refine_root!(events, g_val, other, δt, laststep)

    # A zero at the final time is not a crossing. Allow for roundoff in
    # the elapsed time, also when integrating backwards to zero.
    tevent = t0 + dt_nr
    tf = t0 + δt
    if laststep && tf isa AbstractFloat &&
       abs(constant_term(tevent) - tf) <= eps(one(tf)) * abs(tf - events.tstart)
        return nothing
    end

    # The number of crossings can exceed the number of prescribed times.
    if nevents > length(events.tvS)
        n = 2 * length(events.tvS)
        resize!(events.tvS, n)
        resize!(events.gvS, n)
        events.xvS = copyto!(similar(events.xvS, length(x), n), events.xvS)
    end
    _evaluate_root!(x, dt_nr, x_val, evalaux)
    events.tvS[nevents] = tevent
    _store_state!(events.xvS, nevents, x_val)
    events.gvS[nevents] = _stored_value(g_dg_val[1])
    events.nevents += 1
    return nothing
end

"""
    taylorinteg(f, g, x0, t0, tmax, order, abstol, params[=nothing]; kwargs... )
    taylorinteg(f, g, x0, trange, order, abstol, params[=nothing]; kwargs... )

Root-finding method of `taylorinteg`.

Given a function `g(dx, x, params, t)::Tuple{Bool, Taylor1{T}}`,
called the event function, `taylorinteg` checks for the occurrence of a root
or event defined by `cond2 == 0` (`cond2::Taylor1{T}`)
if `cond1::Bool` is satisfied (`true`); `g` is thus assumed to return the
tuple (cond1, cond2). Then, `taylorinteg` attempts to find that
root (or event, or crossing) by performing a Newton-Raphson process. When
called with the `eventorder=n` keyword argument, `taylorinteg` searches for the
roots of the `n`-th derivative of `cond2`, which is computed via automatic
differentiation.

A crossing requires a change of sign and `cond1` must be `true` at both
ends of the step. A root within machine precision of the final time,
relative to the length of the integration interval, is treated as an
endpoint. At most one crossing per step is detected. Decrease `maxstepsize`
if several crossings may occur within a step.

The keyword arguments are:
- `maxsteps[=500]`: maximum number of integration steps.
- `parse_eqs[=true]`: use the specialized method of `jetcoeffs!` created
    with [`@taylorize`](@ref).
- `eventorder[=0]`: order of the derivative of `g` whose roots are computed.
- `newtoniter[=10]`: maximum Newton-Raphson iterations per detected root.
- `nrabstol[=eps(T)]`: allowed tolerance for the Newton-Raphson process; T is the common
    type of `t0`, `tmax` (or `eltype(trange)`) and `abstol`.
- `dense[=true]`: output the Taylor polynomial expansion at each time step.


## Examples:

```julia
using TaylorIntegration

function pendulum!(dx, x, params, t)
    dx[1] = x[2]
    dx[2] = -sin(x[1])
    nothing
end

g(dx, x, params, t) = (true, x[2])

x0 = [1.3, 0.0]

# find the roots of `g` along the solution
sol = taylorinteg(pendulum!, g, x0, 0.0, 22.0, 28, 1.0E-20)

# find the roots of the 2nd derivative of `g` along the solution
sol = taylorinteg(pendulum!, g, x0, 0.0, 22.0, 28, 1.0E-20; eventorder=2)

# find the roots of `g` along the solution, with dense solution output
sol = taylorinteg(pendulum!, g, x0, 0.0, 22.0, 28, 1.0E-20, dense=true)

# times at which the solution will be returned
tv = 0.0:1.0:22.0

# find the roots of `g` along the solution; return the solution *only* at each value of `tv`
sol = taylorinteg(pendulum!, g, x0, tv, 28, 1.0E-20)

# find the roots of the 2nd derivative of `g` along the solution; return the solution *only* at each value of `tv`
sol = taylorinteg(pendulum!, g, x0, tv, 28, 1.0E-20; eventorder=2)
```

"""
function taylorinteg(
    f!,
    g,
    q0::Array{U,1},
    t0::T,
    tmax::T,
    order::Int,
    abstol::T,
    params = nothing;
    maxsteps::Int = 500,
    parse_eqs::Bool = true,
    dense::Bool = true,
    eventorder::Int = 0,
    newtoniter::Int = 10,
    nrabstol::T = eps(T),
    reltol::T = zero(T),
    minstepsize::T = zero(T),
    maxstepsize::T = T(Inf)
) where {T<:Real,U<:Number}

    @assert order ≥ eventorder "`eventorder` must be less than or equal to `order`"

    # Allocation
    output = _step_output(dense)
    q0 = _common_order(q0)
    cache = init_cache(output, t0, q0, maxsteps, order, f!, params; parse_eqs)

    return taylorinteg!(
        output,
        f!,
        g,
        q0,
        t0,
        tmax,
        abstol,
        cache,
        params;
        maxsteps,
        eventorder,
        newtoniter,
        nrabstol,
        reltol,
        minstepsize,
        maxstepsize,
        copy_solution=Val(false)
    )
end

function taylorinteg!(::Val{D}, f!::F, g, q0, t0, tmax, abstol, cache, params; kwargs...) where {D,F}
    return taylorinteg!(_step_output(D), f!, g, q0, t0, tmax, abstol, cache, params; kwargs...)
end

function taylorinteg!(
    output::AbstractOutput,
    f!::F,
    g::G,
    q0::Vector{U},
    t0::T,
    tmax::Real,
    abstol::T,
    cache::Union{VectorCache,VectorTRangeCache},
    params;
    maxsteps::Int = 500,
    eventorder::Int = 0,
    newtoniter::Int = 10,
    nrabstol::T = eps(T),
    kwargs...
) where {F,G,T<:Real,U<:Number}
    n = min(size(cache.xv, 2), maxsteps + 1)
    events = RootFindingCache(g, q0, t0, n, eventorder, newtoniter, nrabstol)
    return taylorinteg!(output, f!, q0, t0, tmax, abstol, cache, params;
                        maxsteps, events, kwargs...)
end

function taylorinteg(
    f!,
    g,
    q0::Array{U,1},
    trange::AbstractVector{T},
    order::Int,
    abstol::T,
    params = nothing;
    maxsteps::Int = 500,
    parse_eqs::Bool = true,
    eventorder::Int = 0,
    newtoniter::Int = 10,
    nrabstol::T = eps(typeof(abstol)),
    reltol::T = zero(abstol),
    minstepsize::T = zero(abstol),
    maxstepsize::T = oftype(abstol, Inf)
) where {T<:Real,U<:Number}

    @assert order ≥ eventorder "`eventorder` must be less than or equal to `order`"

    # Check if trange is increasingly or decreasingly sorted
    @assert (issorted(trange) || issorted(trange, rev = true)) "`trange` or `reverse(trange)` must be sorted"

    # Allocation
    q0 = _common_order(q0)
    cache = init_cache(TimeRangeOutput(trange), q0, maxsteps, order, f!, params; parse_eqs)

    return taylorinteg!(
        f!,
        g,
        q0,
        trange,
        abstol,
        cache,
        params;
        maxsteps,
        eventorder,
        newtoniter,
        nrabstol,
        reltol,
        minstepsize,
        maxstepsize,
        copy_solution=Val(false)
    )
end

function taylorinteg!(
    f!::F,
    g::G,
    q0::Vector{U},
    trange::AbstractVector{T},
    abstol::T,
    cache::VectorTRangeCache,
    params;
    kwargs...
) where {F,G,T<:Real,U<:Number}
    return taylorinteg!(TimeRangeOutput(trange), f!, g, q0, first(trange), last(trange),
                        abstol, cache, params; kwargs...)
end

### `build_solution` method for root-finding

"""
    _stored_event_tuple(g_tupl::Tuple{Bool,<:Taylor1})

Return an event tuple whose polynomial component is independent of `g_tupl`.
This keeps root-finding state snapshots from aliasing the mutable Taylor
polynomials used by the integration cache.

The Boolean crossing-direction flag is immutable and is reused directly. The
Taylor polynomial residual is copied through [`_stored_value`](@ref).
"""
@inline _stored_event_tuple(g_tupl::Tuple{Bool,<:Taylor1}) =
    (g_tupl[1], _stored_value(g_tupl[2]))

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
    surfacecrossing(g_old, g_now, eventorder::Int)

Detect if the solution crossed a root of event function `g`. `g_old` represents
the last-before-current value of event function `g`, and `g_now` represents the
current one; these are `Tuple{Bool,Taylor1{T}}`s. `eventorder` is the order of the derivative
of the event function `g` whose root we are trying to find. Returns `true` if
the constant terms of `g_old[2]` and `g_now[2]` have different signs (i.e.,
if one is positive and the other
one is negative). Otherwise, if `g_old[2]` and `g_now[2]` have the same sign or if
the first component of either of them is `false`, then it returns `false`.
"""
function surfacecrossing(
    g_old::Tuple{Bool,Taylor1{T}},
    g_now::Tuple{Bool,Taylor1{T}},
    eventorder::Int,
) where {T<:Number}
    (g_old[1] && g_now[1]) || return false
    g_product = constant_term(g_old[2][eventorder]) * constant_term(g_now[2][eventorder])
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
    findroot!(t, x, dx, g_tupl_old, g_tupl, eventorder, tvS, xvS, gvS,
        t0, δt_old, x_dx, x_dx_val, g_dg, g_dg_val, evalaux, nrabstol,
        newtoniter, nevents) -> nevents

Internal root-finding subroutine, based on Newton-Raphson process. If there is
a crossing, then the crossing data is stored in `tvS`, `xvS` and `gvS` and
`nevents`, the number of events/crossings, is updated. Here
`t` is a `Taylor1` polynomial which represents the independent
variable; `x` is an array of `Taylor1` variables which represent the vector of
dependent variables; `dx` is an array of `Taylor1` variables which represent the
LHS of the ODE; `g_tupl_old` is the last-before-current value returned by event function
`g` and `g_tupl` is the current one; `eventorder` is
the order of the derivative of `g` whose roots the user is interested in finding;
`tvS` stores the surface-crossing instants; `xvS` stores the value of the
solution at each of the crossings; `gvS` stores the values of the event function
`g` (or its `eventorder`-th derivative) at each of the crossings; `t0` is the
current time; `δt_old` is the last time-step size; `x_dx`, `x_dx_val`, `g_dg`,
`g_dg_val` are auxiliary variables; `evalaux` is a pre-allocated auxiliary for
series-valued evaluation; `nrabstol` is the Newton-Raphson process tolerance;
`newtoniter` is the maximum allowed number of Newton-Raphson iteration;
`nevents` is the current number of detected events/crossings.
"""
function findroot!(
    t,
    x,
    dx,
    g_tupl_old,
    g_tupl,
    eventorder,
    tvS,
    xvS,
    gvS,
    t0,
    δt_old,
    x_dx,
    x_dx_val,
    g_dg,
    g_dg_val,
    evalaux,
    nrabstol,
    newtoniter,
    nevents,
)

    if surfacecrossing(g_tupl_old, g_tupl, eventorder)
        #auxiliary variables
        g_val = g_tupl[2]
        g_val_old = g_tupl_old[2]
        nriter = 1
        dof = length(x)

        #first guess: linear interpolation
        slope = (g_val[eventorder] - g_val_old[eventorder]) / δt_old
        dt_li = -(g_val[eventorder] / slope)

        x_dx[1:dof] = x
        x_dx[dof+1:2dof] = dx
        g_dg[1] = derivative(g_val, eventorder)
        g_dg[2] = derivative(g_dg[1])

        #Newton-Raphson iterations
        dt_nr = dt_li
        _evaluate_root!(g_dg, dt_nr, g_dg_val, evalaux)

        while nrconvergencecriterion(g_dg_val[1], nrabstol, nriter, newtoniter)
            dt_nr = dt_nr - g_dg_val[1] / g_dg_val[2]
            _evaluate_root!(g_dg, dt_nr, g_dg_val, evalaux)
            nriter += 1
        end
        nriter == newtoniter + 1 && @warn("""
          Newton-Raphson did not converge for prescribed tolerance and maximum allowed iterations.
          """)
        _evaluate_root!(x_dx, dt_nr, x_dx_val, evalaux)

        tvS[nevents] = t0 + dt_nr
        _store_state!(xvS, nevents, view(x_dx_val, 1:dof))
        gvS[nevents] = _stored_value(g_dg_val[1])

        nevents += 1
    end

    return nevents
end

"""
    taylorinteg(f, g, x0, t0, tmax, order, abstol, params[=nothing]; kwargs... )
    taylorinteg(f, g, x0, t0, tmax, order, abstol, params[=nothing]; kwargs... )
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

The current keyword argument are:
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
    output::AbstractStepOutput,
    f!::F,
    g,
    q0::Array{U,1},
    t0::T,
    tmax::Real,
    abstol::T,
    cache::VectorCache,
    params;
    maxsteps::Int = 500,
    eventorder::Int = 0,
    newtoniter::Int = 10,
    nrabstol::T = eps(T),
    reltol::T = zero(T),
    minstepsize::T = zero(T),
    maxstepsize::T = T(Inf),
    copy_solution::Val = Val(true)
) where {F,T<:Real,U<:Number}

    (; tv, xv, t, x, dx) = cache

    # Initial conditions
    tmax = _final_time(t0, tmax)
    x0, sample = _working_state!(cache, output, q0)
    update_cache!(cache, t0, x0)
    init_output!(output, cache, t0, tmax, q0)
    sign_tstep = copysign(1, tmax - t0)

    # Some auxiliary arrays for root-finding/event detection/Poincaré surface of section evaluation
    g_tupl = g(dx, x, params, t)
    g_tupl_old = _stored_event_tuple(g_tupl)
    δt = zero(x[1])
    δt_old = zero(x[1])

    x_dx = vcat(x, dx)
    g_dg = vcat(g_tupl[2], g_tupl_old[2])
    x_dx_val = _stored_state(evaluate(x_dx))
    g_dg_val = _stored_state(vcat(evaluate(g_tupl[2]), evaluate(g_tupl_old[2])))
    evalaux = zero(first(x_dx_val))

    tvS = Array{U}(undef, maxsteps + 1)
    xvS = similar(xv)
    gvS = similar(tvS)

    # Integration
    nsteps = 1
    nevents = 1 #number of detected events
    while sign_tstep * t0 < sign_tstep * tmax
        δt_old = δt
        δt = taylorstep!(cache, f!, abstol, params, reltol, minstepsize, maxstepsize)
        # Below, δt has the proper sign according to the direction of the integration
        δt = _exact_step(t0, sign_tstep * δt, tmax, sign_tstep)
        if iszero(δt)
            @warn("""The step-size is below the resolution of the time variable; aborting integration.""")
            break
        end
        evaluate!(x, δt, x0) # new initial condition
        tnext = t0 + δt
        save_step!(output, cache, nsteps + 1, t0, tnext, sign_tstep, x0, sample)
        g_tupl = g(dx, x, params, t)
        nevents = findroot!(
            t,
            x,
            dx,
            g_tupl_old,
            g_tupl,
            eventorder,
            tvS,
            xvS,
            gvS,
            t0,
            δt_old,
            x_dx,
            x_dx_val,
            g_dg,
            g_dg_val,
            evalaux,
            nrabstol,
            newtoniter,
            nevents,
        )
        g_tupl_old = _stored_event_tuple(g_tupl)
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

    return build_solution(copy_solution, tv, xv, psol(output, cache), tvS, xvS, gvS, nsteps, nevents)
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
    g,
    q0::Array{U,1},
    trange::AbstractVector{T},
    abstol::T,
    cache::VectorTRangeCache,
    params;
    maxsteps::Int = 500,
    eventorder::Int = 0,
    newtoniter::Int = 10,
    nrabstol::T = eps(typeof(abstol)),
    reltol::T = zero(abstol),
    minstepsize::T = zero(abstol),
    maxstepsize::T = oftype(abstol, Inf),
    copy_solution::Val = Val(true)
) where {F,T<:Real,U<:Number}

    (; xv, t, x, dx) = cache

    # Initial conditions
    output = TimeRangeOutput(trange)
    t0 = first(trange)
    tmax = _final_time(t0, last(trange))
    sign_tstep = copysign(1, tmax - t0)
    x0, sample = _working_state!(cache, output, q0)
    update_cache!(cache, t0, x0)
    init_output!(output, cache, t0, tmax, q0)

    # Some auxiliary arrays for root-finding/event detection/Poincaré surface of section evaluation
    g_tupl = g(dx, x, params, t)
    g_tupl_old = _stored_event_tuple(g_tupl)
    δt = zero(U)
    δt_old = zero(U)

    x_dx = vcat(x, dx)
    g_dg = vcat(g_tupl[2], g_tupl_old[2])
    x_dx_val = _stored_state(evaluate(x_dx))
    g_dg_val = _stored_state(vcat(evaluate(g_tupl[2]), evaluate(g_tupl_old[2])))
    evalaux = zero(first(x_dx_val))

    tvS = Vector{U}(undef, min(length(trange), maxsteps + 1))
    xvS = similar(xv, size(xv, 1), length(tvS))
    gvS = similar(tvS)

    # Integration
    iter = 2
    nsteps = 1
    nevents = 1 #number of detected events
    while sign_tstep * t0 < sign_tstep * tmax
        δt_old = δt
        δt = taylorstep!(cache, f!, abstol, params, reltol, minstepsize, maxstepsize)
        # Below, δt has the proper sign according to the direction of the integration
        δt = _exact_step(t0, sign_tstep * δt, tmax, sign_tstep)
        if iszero(δt)
            @warn("""The step-size is below the resolution of the time variable; aborting integration.""")
            break
        end
        evaluate!(x, δt, x0) # new initial condition
        tnext = t0 + δt
        iter, done = save_step!(output, cache, iter, t0, tnext, sign_tstep, x0, sample)
        done && break
        g_tupl = g(dx, x, params, t)
        # The number of crossings can exceed the number of prescribed times.
        if nevents > length(tvS)
            n = min(2 * length(tvS), maxsteps + 1)
            resize!(tvS, n)
            resize!(gvS, n)
            xvS = copyto!(similar(xv, size(xv, 1), n), xvS)
        end
        nevents = findroot!(
            t,
            x,
            dx,
            g_tupl_old,
            g_tupl,
            eventorder,
            tvS,
            xvS,
            gvS,
            t0,
            δt_old,
            x_dx,
            x_dx_val,
            g_dg,
            g_dg_val,
            evalaux,
            nrabstol,
            newtoniter,
            nevents,
        )
        g_tupl_old = _stored_event_tuple(g_tupl)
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

    return build_solution(copy_solution, output, cache, iter - 1, tvS, xvS, gvS, nevents)
end

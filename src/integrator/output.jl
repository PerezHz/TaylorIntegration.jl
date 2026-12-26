# This file is part of the TaylorIntegration.jl package; MIT licensed

"""Abstract type for the output of [`taylorinteg!`](@ref)."""
abstract type AbstractOutput end

"""Abstract type for the output at each integration step."""
abstract type AbstractStepOutput <: AbstractOutput end

"""Save the time, state and Taylor polynomial at each integration step."""
struct DenseOutput <: AbstractStepOutput end

"""Save the time and state at each integration step."""
struct NonDenseOutput <: AbstractStepOutput end

"""Evaluate the solution at the times specified by `trange`."""
struct TimeRangeOutput{V<:AbstractVector} <: AbstractOutput
    trange::V
end

"""
    _step_output(dense::Bool)

Return `DenseOutput()` if `dense` is `true` and `NonDenseOutput()` otherwise.
"""
_step_output(dense::Bool) = dense ? DenseOutput() : NonDenseOutput()

"""
    psol(::DenseOutput, cache)
    psol(::NonDenseOutput, cache)

For dense output, return `cache.psol` or throw an `ArgumentError` if it
is `nothing`. For non-dense output, return `nothing` even if the cache
was initialized with `DenseOutput()`.
"""
function psol(::DenseOutput, cache)
    isnothing(cache.psol) && throw(ArgumentError("Dense output requires a dense cache"))
    return cache.psol
end
psol(::NonDenseOutput, cache) = nothing

"""
    init_psol(output, maxsteps, dof, x)

Allocate storage for the Taylor polynomials of a dense solution. Scalar
integrations store one polynomial per step, vector integrations one per
component and step. The other output types return `nothing`.
"""
init_psol(::DenseOutput, maxsteps::Int, ::Int, ::Taylor1{U}) where {U} =
    Vector{Taylor1{U}}(undef, maxsteps)
init_psol(::DenseOutput, maxsteps::Int, dof::Int, ::Vector{Taylor1{U}}) where {U} =
    Matrix{Taylor1{U}}(undef, dof, maxsteps)
init_psol(::Union{NonDenseOutput,TimeRangeOutput}, maxsteps, dof, x) = nothing

"""
    set_psol!(output, psol, nsteps, x)

Store the current Taylor polynomial(s) for dense output, reusing previously
assigned entries of `psol` when possible. See also [`init_psol`](@ref).
"""
@inline set_psol!(::DenseOutput, psol, nsteps, x::Taylor1) = _store_value!(psol, x, nsteps)
@inline set_psol!(::DenseOutput, psol, nsteps, x::Vector) = _store_state!(psol, nsteps, x)
@inline set_psol!(::NonDenseOutput, args...) = nothing

"""
    init_output!(output::AbstractStepOutput, cache, t0, tmax, q0)
    init_output!(output::TimeRangeOutput, cache, t0, tmax, q0)

Store the initial conditions `q0` in `cache.xv`. For output at each
integration step, store `t0` in `cache.tv[1]`. For `TimeRangeOutput(trange)`,
check the length of `trange` and the initial and final times.
"""
function init_output!(output::AbstractStepOutput, cache, t0, tmax, q0)
    # Check for dense output before writing to cache.tv.
    psol(output, cache)
    cache.tv[1] = t0
    _store_state!(cache.xv, 1, q0)
end

function init_output!(output::TimeRangeOutput, cache, t0, tmax, q0)
    trange = output.trange
    length(trange) == last(size(cache.xv)) ||
        throw(DimensionMismatch("The length of trange must match the cache"))
    first(trange) == t0 && last(trange) == tmax ||
        throw(ArgumentError("The endpoints of trange must match the integration interval"))
    _store_state!(cache.xv, 1, q0)
end

"""
    save_step!(output, cache, iter, t0, tnext, sign_tstep, x0, sample)

Save the solution `x0` at time `tnext` and, for dense output, the Taylor
polynomial(s) computed at `t0`. For `TimeRangeOutput(trange)`, evaluate
the solution only at the times specified by `trange` within the step.

Return the next output index and whether the last prescribed time has been reached.
"""
function save_step!(output::AbstractStepOutput, cache, iter, t0, tnext, sign_tstep, x0, sample)
    cache.tv[iter] = tnext
    # The first entry of cache.xv corresponds to the initial conditions
    set_psol!(output, cache.psol, iter - 1, cache.x)
    _store_state!(cache.xv, iter, x0)
    return iter + 1, false
end

@inline function save_step!(output::TimeRangeOutput, cache, iter, t0, tnext, sign_tstep, x0, sample)
    trange = output.trange
    while sign_tstep * trange[iter] < sign_tstep * tnext
        x1 = _evaluate_step!(cache.x, trange[iter] - t0, sample)
        _store_state!(cache.xv, iter, x1)
        iter += 1
    end
    # Save all occurrences of the step endpoint, also if maxsteps is reached.
    while iter <= length(trange) && trange[iter] == tnext
        _store_state!(cache.xv, iter, x0)
        iter += 1
    end
    return iter, iter > length(trange)
end

"""
    _clear_unsaved!(xv, trange, nsaved)

If no step was taken, save all occurrences of the initial time.
Set the entries at the remaining unsaved times to `NaN`.
A previous integration may have reached more of the prescribed times.
"""
function _clear_unsaved!(xv, trange, nsaved)
    if nsaved == 1
        q0 = xv isa AbstractVector ? xv[1] : view(xv, :, 1)
        while nsaved < length(trange) && trange[nsaved+1] == first(trange)
            nsaved += 1
            _store_state!(xv, nsaved, q0)
        end
    end
    if nsaved < length(trange)
        fill!(selectdim(xv, ndims(xv), nsaved+1:length(trange)), NaN)
    end
    return nothing
end

"""
    build_solution(copy_solution::Val, output::AbstractStepOutput, cache, nsteps)
    build_solution(copy_solution::Val, output::TimeRangeOutput, cache, nsaved, events...)

Build a [`TaylorSolution`](@ref) from the first `nsteps` stored values
and, for dense output, the first `nsteps - 1` Taylor expansions.
For `TimeRangeOutput(trange)`, set the values after the first `nsaved`
prescribed times to `NaN` if the integration stopped early.
"""
build_solution(copy_solution::Val, output::AbstractStepOutput, cache, nsteps) =
    build_solution(copy_solution, cache.tv, cache.xv, psol(output, cache), nsteps)

function build_solution(copy_solution::Val, output::TimeRangeOutput, cache, nsaved, events...)
    trange, xv = output.trange, cache.xv
    _clear_unsaved!(xv, trange, nsaved)
    return build_solution(copy_solution, trange, xv, events...)
end

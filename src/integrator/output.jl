# This file is part of the TaylorIntegration.jl package; MIT licensed

abstract type AbstractOutput end
abstract type AbstractStepOutput <: AbstractOutput end

"""Save the time, state and Taylor polynomial at each integration step."""
struct DenseOutput <: AbstractStepOutput end

"""Save the time and state at each integration step."""
struct NonDenseOutput <: AbstractStepOutput end

"""Evaluate the solution at the times specified by `trange`."""
struct TimeRangeOutput{V<:AbstractVector} <: AbstractOutput
    trange::V
end

_step_output(dense::Bool) = dense ? DenseOutput() : NonDenseOutput()

# A dense cache can also be used for a run that only saves the states.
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
@inline set_psol!(::NonDenseOutput, psol, nsteps, x) = nothing

function init_output!(::AbstractStepOutput, cache, t0, tmax, q0)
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

Save the solution on the step from `t0` to `tnext`. Return the next output
index and whether the last prescribed time has been reached.
"""
function save_step!(output::AbstractStepOutput, cache, iter, t0, tnext, sign_tstep, x0, sample)
    cache.tv[iter] = tnext
    set_psol!(output, psol(output, cache), iter - 1, cache.x)
    _store_state!(cache.xv, iter, x0)
    return iter + 1, false
end

function save_step!(output::TimeRangeOutput, cache, iter, t0, tnext, sign_tstep, x0, sample)
    trange = output.trange
    # Use the next expansion for samples exactly at an interior step boundary.
    while sign_tstep * trange[iter] < sign_tstep * tnext
        x1 = _evaluate_step!(cache.x, trange[iter] - t0, sample)
        _store_state!(cache.xv, iter, x1)
        iter += 1
    end
    if tnext == last(trange)
        _store_state!(cache.xv, iter, x0)
        return iter + 1, true
    end
    return iter, false
end

build_solution(copy_solution::Val, output::AbstractStepOutput, cache, nsteps) =
    build_solution(copy_solution, cache.tv, cache.xv, psol(output, cache), nsteps)
build_solution(copy_solution::Val, output::TimeRangeOutput, cache, nsteps) =
    build_solution(copy_solution, output.trange, cache.xv)

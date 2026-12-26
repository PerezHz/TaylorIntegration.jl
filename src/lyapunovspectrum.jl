# This file is part of the TaylorIntegration.jl package; MIT licensed

"""
    build_solution(copy_solution, t, x, λ, nsteps)
    build_solution(copy_solution, trange, x, λ)
    build_solution(copy_solution, output, cache::LyapunovSpectrumCache, nsteps)
    build_solution(copy_solution, output, cache::LyapunovSpectrumTRangeCache, nsaved)

Build a [`TaylorSolution`](@ref) from a call to [`lyap_taylorinteg`](@ref).
For prescribed times, set the unsaved values of the trajectory and the
Lyapunov spectrum to `NaN` if the integration stopped early.
"""
function build_solution(copy_solution::Val, ::NonDenseOutput, cache::LyapunovSpectrumCache, nsteps)
    return build_solution(copy_solution, cache.tv, cache.xv, cache.λ, nsteps)
end

function build_solution(copy_solution::Val, t::AbstractVector, x::Matrix{U},
                        λ::Matrix{U}, nsteps::Int) where {U}
    return TaylorSolution(
        solution_array(copy_solution, t, nsteps),
        solution_array(copy_solution, x, nsteps),
        nothing, nothing, nothing, nothing,
        solution_array(copy_solution, λ, nsteps),
    )
end

function build_solution(copy_solution::Val, output::TimeRangeOutput,
                        cache::LyapunovSpectrumTRangeCache, nsaved)
    if nsaved == 1 && first(output.trange) == last(output.trange)
        # No integration step is needed for a repeated initial time.
        for iter in 2:length(output.trange)
            _store_state!(cache, iter, cache.x0, zero(first(output.trange)))
        end
    else
        _clear_unsaved!(cache.xv, nsaved)
        _clear_unsaved!(cache.λ, nsaved)
    end
    return build_solution(copy_solution, output.trange, cache.xv, cache.λ)
end

function build_solution(copy_solution::Val, t::AbstractVector, x::Matrix{U},
                        λ::Matrix{U}) where {U}
    return TaylorSolution(
        solution_array(copy_solution, t),
        solution_array(copy_solution, transpose(x)),
        nothing, nothing, nothing, nothing,
        solution_array(copy_solution, transpose(λ)),
    )
end

# stabilitymatrix!

"""
    stabilitymatrix!(eqsdiff!, t, x, δx, dδx, jac, dvars, params[, jacobianfunc!=nothing])

Updates the matrix `jac::Matrix{Taylor1{U}}` (linearized equations of motion)
computed from the equations of motion (`eqsdiff!`), at time `t` at `x`; `x` is
of type `Vector{Taylor1{U}}`, where `U<:Number`. `δx`, `dδx` and `dvars` are
auxiliary arrays of type `Vector{TaylorN{Taylor1{U}}}` to avoid allocations.
Optionally, the user may provide a Jacobian function `jacobianfunc!` to compute
`jac`. Otherwise, `jac` is computed via automatic differentiation using
`TaylorSeries.jl`.

"""
function stabilitymatrix!(
    eqsdiff!,
    t::Taylor1{T},
    x::Vector{Taylor1{U}},
    δx::Vector{TaylorN{Taylor1{U}}},
    dδx::Vector{TaylorN{Taylor1{U}}},
    jac::Matrix{Taylor1{U}},
    dvars::Vector{TaylorN{Taylor1{U}}},
    params,
    ::Nothing,
) where {T<:Union{Real,Taylor1},U<:Number}
    # Set δx equal to current value of x plus 1st-order variations
    for ind in eachindex(δx)
        @inbounds δx[ind] = x[ind] + dvars[ind]
    end
    # Equations of motion
    eqsdiff!(dδx, δx, params, t)
    TaylorSeries.jacobian!(jac, dδx)
    nothing
end
function stabilitymatrix!(
    eqsdiff!,
    t::Taylor1{T},
    x::Vector{Taylor1{U}},
    δx::Vector{TaylorN{Taylor1{U}}},
    dδx::Vector{TaylorN{Taylor1{U}}},
    jac::Matrix{Taylor1{U}},
    dvars::Vector{TaylorN{Taylor1{U}}},
    params,
    jacobianfunc!::J,
) where {T<:Union{Real,Taylor1},U<:Number,J}
    jacobianfunc!(jac, x, params, t)
    nothing
end
stabilitymatrix!(eqsdiff!, t, x, δx, dδx, jac, dvars, params) =
    stabilitymatrix!(eqsdiff!, t, x, δx, dδx, jac, dvars, params, nothing)

# For jet transport expand the length of the vector in the initial perturbation.
# norm(v) would instead take the norm of all its Taylor coefficients.
_variation_norm(v) = norm(v)
_variation_norm(v::AbstractVector{<:Taylor1}) = sqrt(real(dot(v, v)))

# Modified from `cgs` and `mgs`, obtained from:
# http://nbviewer.jupyter.org/url/math.mit.edu/~stevenj/18.335/Gram-Schmidt.ipynb
# Classical Gram–Schmidt (Trefethen algorithm 7.1), implemented in the simplest way
# (We could make it faster by unrolling loops to avoid temporaries arrays etc.)
function classicalGS!(A, Q, R, aⱼ, qᵢ, vⱼ)
    m, n = size(A)
    fill!(R, zero(eltype(A)))
    for j = 1:n
        # aⱼ = A[:,j]
        for ind = 1:m
            @inbounds aⱼ[ind] = A[ind, j]
            @inbounds vⱼ[ind] = aⱼ[ind]
        end
        # vⱼ = copy(aⱼ) # use copy so that modifying vⱼ doesn't change aⱼ
        for i = 1:j-1
            # qᵢ = Q[:,i]
            for ind = 1:m
                @inbounds qᵢ[ind] = Q[ind, i]
            end
            @inbounds R[i, j] = dot(qᵢ, aⱼ)
            # vⱼ -= R[i,j] * qᵢ
            @inbounds for ind = 1:m
                vⱼ[ind] -= R[i, j] * qᵢ[ind]
            end
        end
        @inbounds R[j, j] = _variation_norm(vⱼ)
        # Q[:,j] = vⱼ / R[j,j]
        for ind = 1:m
            @inbounds Q[ind, j] = vⱼ[ind] / R[j, j]
        end
    end
    return nothing
end

# Modified Gram–Schmidt (Trefethen algorithm 8.1); see also
# http://nbviewer.jupyter.org/url/math.mit.edu/~stevenj/18.335/Gram-Schmidt.ipynb
function modifiedGS!(A, Q, R, aⱼ, qᵢ, vⱼ)
    m, n = size(A)
    fill!(R, zero(eltype(A)))
    for j = 1:n
        # aⱼ = A[:,j]
        for ind = 1:m
            @inbounds aⱼ[ind] = A[ind, j]
            @inbounds vⱼ[ind] = aⱼ[ind]
        end
        # vⱼ = copy(aⱼ) # use copy so that modifying vⱼ doesn't change aⱼ
        for i = 1:j-1
            # qᵢ = Q[:,i]
            for ind = 1:m
                @inbounds qᵢ[ind] = Q[ind, i]
            end
            @inbounds R[i, j] = dot(qᵢ, vⱼ) # ⟵ NOTICE: mgs has vⱼ, clgs has aⱼ
            # vⱼ -= R[i,j] * qᵢ
            @inbounds for ind = 1:m
                vⱼ[ind] -= R[i, j] * qᵢ[ind]
            end
        end
        @inbounds R[j, j] = _variation_norm(vⱼ)
        # Q[:,j] = vⱼ / R[j,j]
        for ind = 1:m
            @inbounds Q[ind, j] = vⱼ[ind] / R[j, j]
        end
    end
    return nothing
end

@doc doc"""
    lyap_jetcoeffs!(t, x, dx, jac, varsaux)

Similar to [`jetcoeffs!`](@ref) for the calculation of the Lyapunov spectrum.
Updates *only* the elements of `x` which correspond to the solution of the 1st-order
variational equations ``\dot{\xi}=J \cdot \xi``, where ``J`` is the Jacobian
matrix, i.e., the linearization of the equations of motion. `jac` is the Taylor
expansion of ``J`` wrt the independent variable, around the current initial
condition. `varsaux` is an auxiliary array of type `Array{eltype(jac),3}` to
avoid allocations. Calling this method assumes that `jac` has been computed
previously using [`stabilitymatrix!`](@ref).

"""
function lyap_jetcoeffs!(
    t::Taylor1{T},
    x::AbstractVector{Taylor1{S}},
    dx::AbstractVector{Taylor1{S}},
    jac::Matrix{Taylor1{S}},
    varsaux::Array{Taylor1{S},3},
) where {T<:Union{Real,Taylor1},S<:Number}
    torder = order(t)
    # `dofrange` behaves like 1:dof, where `dof = size(jac, 1)`. Used to initialize `b` and `li`
    dofrange = axes(jac, 1)
    # The `view` below allows us to obtain CartesianIndices from `varsaux` when calling `eachindex(b)`
    # `varsaux` is an array with size n×n×n
    b = view(varsaux, dofrange, dofrange, dofrange)
    # We use `li` to map between cartesian and linear indices
    li = LinearIndices((dofrange, dofrange))

    # 0-th order evaluation of variational equations `dx = jac * x`
    # Initialize LHS of variational equations at zero
    dx .= zero(x[1])
    # Compute 0-th Taylor coefficients of matrix product `jac * x` and save into `dx`
    for i in eachindex(b)
        varsaux[i] = Taylor1(
            constant_term(jac[i[1], i[3]]) * constant_term(x[li[i[3], i[2]]]),
            torder,
        )
        lin_indx = li[i[1], i[2]] # map from cartesian to linear index
        dx[lin_indx] =
            Taylor1(constant_term(dx[lin_indx]) + constant_term(varsaux[i]), torder)
    end
    # Recursion relations, 0-th order
    for __idx in eachindex(x)
        (x[__idx]).coeffs[2] = (dx[__idx]).coeffs[1]
    end

    # Compute Taylor coefficients of variational equations `dx = jac * x` up to order `torder`
    for ord = 1:torder-1
        ordnext = ord + 1
        # Compute `ord`-th Taylor coefficients of matrix product `jac * x` and save into `dx`
        for i in eachindex(b)
            TaylorSeries.mul!(varsaux[i], jac[i[1], i[3]], x[li[i[3], i[2]]], ord)
            lin_indx = li[i[1], i[2]] # map from cartesian to linear index
            TaylorSeries.add!(dx[lin_indx], dx[lin_indx], varsaux[i], ord)
        end
        # Recursion relations, `ord`-th torder
        for __idx in eachindex(x)
            (x[__idx]).coeffs[ordnext+1] = (dx[__idx]).coeffs[ordnext] / ordnext
        end
    end

    return nothing
end

"""
    taylorstep!(cache::AbstractLyapunovCache, f!, abstol, params[, reltol, minstepsize, maxstepsize];
                jacobianfunc! = nothing)

Compute the Taylor coefficients of the trajectory and the variational
equations and return the positive step size for the integration. The
Jacobian is computed by automatic differentiation unless `jacobianfunc!`
is supplied. The method `lyap_taylorstep!` with `parse_eqs` as the first
argument is deprecated. Use `taylorstep!(cache, f!, abstol, params; jacobianfunc!)`
instead.

Use the cache returned by [`init_cache_lyap`](@ref). If the Taylor expansions
and auxiliary arrays are already available, `cache` may also be the named
tuple `(; t, x, dx, xaux, δx, dδx, jac, dvars, varsaux, rv, parse_eqs)`.
"""
function taylorstep!(
    cache::Union{
        AbstractLyapunovCache,
        NamedTuple{(:t, :x, :dx, :xaux, :δx, :dδx, :jac, :dvars, :varsaux, :rv, :parse_eqs)},
    },
    f!::F,
    abstol::T,
    params,
    reltol::T = zero(T),
    minstepsize::T = zero(T),
    maxstepsize::T = T(Inf);
    jacobianfunc! = nothing,
    parse_eqs::Val = cache.parse_eqs,
    rv = cache.rv,
) where {F,T<:Real}
    (; t, x, dx, xaux, δx, dδx, jac, dvars, varsaux) = cache
    dof = length(δx)
    isnothing(jacobianfunc!) && _init_dvars!(dvars, x)

    # Compute the Taylor coefficients associated to the trajectory
    __jetcoeffs!(parse_eqs, f!, t, view(x, 1:dof), view(dx, 1:dof),
                 view(xaux, 1:dof), params, rv)

    # Compute the Jacobian and the Taylor coefficients of the variational equations
    stabilitymatrix!(f!, t, x, δx, dδx, jac, dvars, params, jacobianfunc!)
    lyap_jetcoeffs!(t, view(x, dof+1:length(x)), view(dx, dof+1:length(x)), jac, varsaux)

    δt = stepsize(view(x, 1:dof), abstol, reltol)
    return clamp(δt, minstepsize, maxstepsize)
end

"""
    _init_dvars!(dvars, x)

Initialize the first-order variations used by [`stabilitymatrix!`](@ref)
to compute the Jacobian by automatic differentiation. Reuse the variations
already stored in `dvars`, also when the number of variables has changed.
"""
function _init_dvars!(dvars, x::Vector{Taylor1{U}}) where {U}
    isassigned(dvars, 1) && return nothing
    @assert get_numvars() == length(dvars) "`length(q0)` must be equal to number of variables set by `TaylorN`"
    for i in eachindex(dvars)
        dvars[i] = one(x[1]) * TaylorN(Taylor1{U}, i, order = 1)
    end
    return nothing
end

"""
    _working_state!(cache::AbstractLyapunovCache, output, q0)

Initialize the trajectory at `q0` and the solution of the variational
equations at the identity matrix. Set the initial exponents and the
accumulated sums to zero, also when reusing the cache.
"""
function _working_state!(cache::AbstractLyapunovCache, output, q0::Vector{U}) where {U}
    if cache isa LyapunovSpectrumCache && !(output isa NonDenseOutput)
        throw(ArgumentError("Expected output at each step"))
    elseif cache isa LyapunovSpectrumTRangeCache && !(output isa TimeRangeOutput)
        throw(ArgumentError("Expected a range of output times"))
    end
    (; jt, x0, λ, λtsum) = cache
    dof = length(λtsum)
    length(q0) == dof || throw(DimensionMismatch("The length of q0 must match the cache"))
    copyto!(jt, I)
    copyto!(x0, 1, q0, 1, dof)
    copyto!(x0, dof + 1, jt, 1, length(jt))
    fill!(view(λ, :, 1), zero(U))
    fill!(λtsum, zero(U))
    return x0, output isa TimeRangeOutput ? cache.q1 : nothing
end

"""
    modifiedGS!(cache::AbstractLyapunovCache)

Apply the modified Gram-Schmidt procedure to the solution of the
variational equations stored in `cache.jt`.
"""
function modifiedGS!(cache::AbstractLyapunovCache)
    (; jt, QH, RH, aⱼ, qᵢ, vⱼ) = cache
    return modifiedGS!(jt, QH, RH, aⱼ, qᵢ, vⱼ)
end

"""
    lyap_step!(cache, x0)

Accumulate the logarithms of the diagonal entries of `RH` once per
integration step. Use the columns of `QH` as the initial conditions of
the variational equations for the next step.
"""
function lyap_step!(cache::AbstractLyapunovCache, x0)
    (; λtsum, jt, QH, RH) = cache
    copyto!(jt, 1, x0, length(λtsum) + 1, length(jt))
    modifiedGS!(cache)
    for i in eachindex(λtsum)
        λtsum[i] += log(RH[i, i])
    end
    copyto!(x0, length(λtsum) + 1, QH, 1, length(QH))
    return nothing
end

"""
    _store_state!(cache::AbstractLyapunovCache, iter, x0, tspan)

Save the trajectory and the Lyapunov spectrum after an integration
time `tspan`. The initial values of the exponents are zero.
"""
function _store_state!(cache::AbstractLyapunovCache, iter, x0, tspan)
    (; xv, λ, λtsum) = cache
    for i in eachindex(λtsum)
        xv[i, iter] = x0[i]
        λ[i, iter] = iszero(tspan) ? zero(tspan) : λtsum[i] / tspan
    end
    return nothing
end

"""
    save_step!(output, cache::AbstractLyapunovCache, iter, t0, tnext, sign_tstep, x0, sample)

Save the trajectory and the Lyapunov spectrum at the end of each step
or at the times specified by `trange`. For times within a step, evaluate
both the trajectory and the variational equations at the prescribed time
without changing the accumulated sums.
"""
function save_step!(::NonDenseOutput, cache::LyapunovSpectrumCache, iter, t0, tnext,
                    sign_tstep, x0, sample)
    lyap_step!(cache, x0)
    cache.tv[iter] = tnext
    _store_state!(cache, iter, x0, tnext - first(cache.tv))
    return iter + 1, false
end

function save_step!(output::TimeRangeOutput, cache::LyapunovSpectrumTRangeCache, iter,
                    t0, tnext, sign_tstep, x0, sample)
    (; xv, λ, λtsum, RH, jt, x) = cache
    dof = length(λtsum)
    trange = output.trange
    while sign_tstep * trange[iter] < sign_tstep * tnext
        tspan = trange[iter] - first(trange)
        δt = trange[iter] - t0
        evaluate!(view(x, 1:dof), δt, sample)
        for j in eachindex(jt)
            jt[j] = evaluate(x[dof+j], δt)
        end
        modifiedGS!(cache)
        for i in eachindex(λtsum)
            xv[i, iter] = sample[i]
            λ[i, iter] = iszero(tspan) ? zero(tspan) : (λtsum[i] + log(RH[i, i])) / tspan
        end
        iter += 1
    end

    lyap_step!(cache, x0)
    # At a step boundary the orthogonalization has already been done.
    while iter <= length(trange) && trange[iter] == tnext
        _store_state!(cache, iter, x0, tnext - first(trange))
        iter += 1
    end
    return iter, iter > length(trange)
end

"""
    lyap_taylorinteg(f!, q0, t0, tmax, order, abstol[, params, jacobianfunc!];
        maxsteps::Int=500, parse_eqs::Bool=true)
    lyap_taylorinteg(f!, q0, trange, order, abstol[, params, jacobianfunc!];
        maxsteps::Int=500, parse_eqs::Bool=true)

Similar to [`taylorinteg`](@ref) for the calculation of the Lyapunov
spectrum. The Jacobian is computed by automatic differentiation using
`TaylorSeries.jl`, unless the user provides `jacobianfunc!`. For automatic
differentiation the number of `TaylorN` variables set by the user with
`TaylorSeries.variables!` must be equal to `length(q0)`. For `Taylor1`
initial conditions, supply the Jacobian function `jacobianfunc!`.

For each time in `trange`, the trajectory and the solution of the
variational equations are evaluated at that time. The orthonormalization
of the variational equations for the next step is done at each integration
step, independently of the choice of `trange`.

"""
function lyap_taylorinteg(
    f!,
    q0::Array{U,1},
    t0::T,
    tmax::T,
    order::Int,
    abstol::T,
    params = nothing,
    (jacobianfunc!) = nothing;
    maxsteps::Int = 500,
    parse_eqs::Bool = true,
    reltol::T = zero(T),
    minstepsize::T = zero(T),
    maxstepsize::T = T(Inf)
) where {T<:Real,U<:Number}

    q0 = _common_order(q0)
    cache = init_cache_lyap(t0, q0, maxsteps, order, f!, params; parse_eqs)
    return lyap_taylorinteg!(f!, q0, t0, tmax, abstol, cache.rv, cache, params,
                             jacobianfunc!; maxsteps, reltol, minstepsize, maxstepsize)
end

function lyap_taylorinteg(
    f!,
    q0::Array{U,1},
    trange::AbstractVector{T},
    order::Int,
    abstol::T,
    params = nothing,
    (jacobianfunc!) = nothing;
    maxsteps::Int = 500,
    parse_eqs::Bool = true,
    reltol::T = zero(T),
    minstepsize::T = zero(T),
    maxstepsize::T = T(Inf)
) where {T<:Real,U<:Number}

    @assert (issorted(trange) || issorted(trange, rev = true)) "`trange` or `reverse(trange)` must be sorted"
    q0 = _common_order(q0)
    cache = init_cache_lyap(trange, q0, maxsteps, order, f!, params; parse_eqs)
    return lyap_taylorinteg!(f!, q0, trange, abstol, cache.rv, cache, params,
                             jacobianfunc!; maxsteps, reltol, minstepsize, maxstepsize)
end

"""
    lyap_taylorinteg!(f!, q0, t0, tmax, abstol, rv, cache, params, jacobianfunc!; kwargs...)
    lyap_taylorinteg!(f!, q0, trange, abstol, rv, cache, params, jacobianfunc!; kwargs...)

In-place version of [`lyap_taylorinteg`](@ref) using a preallocated
`cache`. The first-order variations for automatic differentiation are
reused. If `jacobianfunc!` is supplied, the entries of the Jacobian are
set to zero at the beginning of the integration. The returned solution
uses the arrays in `cache`.
"""
function lyap_taylorinteg!(
    f!::F,
    q0::Vector{U},
    trange::AbstractVector{T},
    abstol::T,
    rv::RetAlloc{Taylor1{U}},
    cache::LyapunovSpectrumTRangeCache,
    params,
    jacobianfunc!;
    kwargs...
) where {F,T<:Real,U<:Number}
    return lyap_taylorinteg!(f!, q0, first(trange), last(trange), abstol, rv, cache,
                             params, jacobianfunc!; output = TimeRangeOutput(trange), kwargs...)
end

function lyap_taylorinteg!(
    f!::F,
    q0::Vector{U},
    t0::T,
    tmax::T,
    abstol::T,
    rv::RetAlloc{Taylor1{U}},
    cache::AbstractLyapunovCache,
    params,
    jacobianfunc!::J;
    output::AbstractOutput = NonDenseOutput(),
    parse_eqs::Val = cache.parse_eqs,
    kwargs...
) where {F,T<:Real,U<:Number,J}
    if isnothing(jacobianfunc!)
        _init_dvars!(cache.dvars, cache.x)
    else
        # A previous Jacobian may contain Taylor polynomials from x or params.
        # Restore the original entries before setting their coefficients to zero.
        (; jac, xaux) = cache
        copyto!(jac, 1, xaux, length(cache.λtsum) + 1, length(jac))
        foreach(TaylorSeries.zero!, jac)
    end
    # Pass the Jacobian function and the caller's auxiliary variables to taylorstep!.
    step_kwargs = (; jacobianfunc!, parse_eqs, rv)
    return taylorinteg!(output, f!, q0, t0, tmax, abstol, cache, params;
                        step_kwargs, copy_solution = Val(false), kwargs...)
end

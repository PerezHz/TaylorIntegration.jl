# This file is part of the TaylorIntegration.jl package; MIT licensed

module TaylorIntegration

using Reexport
@reexport using TaylorSeries
using AutoHashEquals
using JLD2
using LinearAlgebra
using Markdown
using InteractiveUtils #: methodswith
using Parameters

export TaylorSolution, DensePropagation1, DensePropagation2
export firsttime, lasttime
export taylorinteg, lyap_taylorinteg, @taylorize, taylorinteg!

import Base: convert, flipsign, iszero, join, reverse, zero
import JLD2: readas, writeas

include("parse_eqs.jl")
include("integrator/output.jl")
include("integrator/cache.jl")
include("integrator/jetcoeffs.jl")
include("integrator/stepsize.jl")
include("integrator/taylorstep.jl")
include("integrator/taylorsolution.jl")
include("integrator/taylorinteg.jl")
include("lyapunovspectrum.jl")
include("rootfinding.jl")
include("common.jl")


@inline function solcoeff!(
    a::Taylor1{T},
    b::Taylor1{T},
    k::Int,
) where {T<:TaylorSeries.NumberNotSeries}
    @inbounds a[k] = b[k-1] / k
    return nothing
end

# The orders of a, b and dx have been checked in coefficients!. The
# coefficient of order k-1 is the k-th entry of the array of coefficients.
@inline function solcoeff!(
    a::Taylor1{T}, b::Taylor1{T}, k::Int, dx::Taylor1{T},
) where {T<:TaylorSeries.NumberNotSeries}
    @inbounds begin
        v = b.coeffs[k]
        a.coeffs[k+1] = v / k
        dx.coeffs[k] = v
    end
    return nothing
end

"""
    solcoeff!(dest, src, k, deriv)

Divide the coefficients in `src` by `k` and store them in `dest`.
When `deriv` is supplied, save the coefficients of the derivative in
the same loop.
"""
@inline function solcoeff!(dest::AbstractVector, src::AbstractVector, k::Int, deriv)
    # The equations may return a polynomial of a different order.
    indices = isnothing(deriv) ? eachindex(dest, src) : eachindex(dest, src, deriv)
    @inbounds for i in indices
        dest[i] = src[i] / k
        isnothing(deriv) || (deriv[i] = src[i])
    end
    return nothing
end

@inline function solcoeff!(
    res::Taylor1{Taylor1{T}},
    a::Taylor1{Taylor1{T}},
    k::Int,
    dx = nothing,
) where {T<:TaylorSeries.NumberNotSeriesN}
    deriv = isnothing(dx) ? nothing : dx[k-1].coeffs
    return solcoeff!(res[k].coeffs, a[k-1].coeffs, k, deriv)
end

@inline function solcoeff!(
    res::Taylor1{TaylorN{T}},
    a::Taylor1{TaylorN{T}},
    k::Int,
    dx = nothing,
) where {T<:TaylorSeries.NumberNotSeries}
    dest, src = res[k], a[k-1]
    for l in eachindex(src)
        deriv = isnothing(dx) ? nothing : dx[k-1][l].coeffs
        solcoeff!(dest[l].coeffs, src[l].coeffs, k, deriv)
    end
    return nothing
end

include("taylorize/TaylorizeIR.jl")
using .TaylorizeIR: @taylorize

end #module

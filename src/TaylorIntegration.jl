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

@inline function solcoeff!(
    res::Taylor1{Taylor1{T}},
    a::Taylor1{Taylor1{T}},
    k::Int,
    dx = nothing,
) where {T<:TaylorSeries.NumberNotSeriesN}
    # The equations may return a polynomial of a different order.
    dest, src = res[k].coeffs, a[k-1].coeffs
    # When requested, save the derivative in the same loop.
    deriv = isnothing(dx) ? nothing : dx[k-1].coeffs
    indices = isnothing(deriv) ? eachindex(dest, src) : eachindex(dest, src, deriv)
    @inbounds for i in indices
        dest[i] = src[i] / k
        isnothing(deriv) || (deriv[i] = src[i])
    end
    return nothing
end

@inline function solcoeff!(
    res::Taylor1{TaylorN{T}},
    a::Taylor1{TaylorN{T}},
    k::Int,
) where {T<:TaylorSeries.NumberNotSeries}
    @inbounds for l in eachindex(a[k-1])
        for m in eachindex(a[k-1][l])
            res[k][l][m] = a[k-1][l][m] / k
        end
    end
    return nothing
end

include("taylorize/TaylorizeIR.jl")
using .TaylorizeIR: @taylorize

end #module

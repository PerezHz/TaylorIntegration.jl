# This file is part of the TaylorIntegration.jl package; MIT licensed

import PlanetaryEphemeris as PE
using TaylorIntegration
import .TaylorizeIR: Jet

# The four delayed positions are known to all orders. Use the functions
# of PlanetaryEphemeris for the inertia and rotation matrices.
@inline function (j::Jet)(k, n::Int, f::Union{typeof(PE.nbodyind),typeof(PE.ITM),
        typeof(PE.c2t_jpl_de430),typeof(PE.pole_rotation),typeof(PE.ordpres_differentiate),
        typeof(PE.Rz)}, args...)
    return f(args...), n
end

@inline (j::Jet)(k, n::Int, f::Union{typeof(*),typeof(+)}, a::AbstractMatrix,
    b::AbstractVecOrMat) = (f(a, b), n)

# Some zeros in the inverse of the diagonal inertia matrix have order
# zero. Restore the order before multiplying by the unit expansion.
@inline function (j::Jet)(k, n::Int, ::typeof(inv), a::Matrix{<:Taylor1})
    b = inv(a)
    for i in eachindex(b)
        order(b[i]) == j.degree || (b[i] = Taylor1(b[i].coeffs, j.degree))
    end
    return b, n
end

# Compile the equations once, separately from the loop over the orders.
# Inlining DE430! in the wrapper below nearly doubles compilation time.
@inline TaylorizeIR.apply(j, k, n, ::typeof(PE.DE430!), args...) =
    @noinline j(k, n, PE.DE430!, args...)

TaylorizeIR.@taylorize planet!(dq, q, p, t) = PE.DE430!(dq, q, p, t)

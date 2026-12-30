# This file is part of the TaylorIntegration.jl package; MIT licensed

using BenchmarkTools, TaylorIntegration
import PlanetaryEphemeris as PE
import PlanetaryEphemeris: Rx, Ry, Rz
import TaylorIntegration.TaylorizeIR: @taylorize
const TI = TaylorIntegration

# The degrees of the polynomials in the DE430 model are fixed.
const coeffs_Zeta = Tuple(PE.coeffs_Zeta)
const coeffs_Theta = Tuple(PE.coeffs_Theta)
const coeffs_zeta = Tuple(PE.coeffs_zeta)
const coeffs_ϵ̄ = Tuple(PE.coeffs_ϵ̄)
const coeffs_Ω_A = Tuple(PE.coeffs_Ω_A)

# Use the equations of c2t_jpl_de430(::Real) also for Taylor expansions.
# Group matrix products as in the in-place method c2t_jpl_de430!.
function orientation(t)
    y = t / PE.yr
    c = t / (100 * PE.yr)
    ζ = deg2rad(evalpoly(c, coeffs_Zeta) / 3600)
    θ = deg2rad(evalpoly(c, coeffs_Theta) / 3600)
    z = deg2rad(evalpoly(c, coeffs_zeta) / 3600)
    precession = (Rz(-z) * Ry(θ)) * Rz(-ζ)
    ϕx = deg2rad(y * PE.Dt_phi_x + PE.phi_x0)
    ϕy = deg2rad(y * PE.Dt_phi_y + PE.phi_y0)
    corrections = Ry(ϕy) * Rx(ϕx)
    ϵ = deg2rad(evalpoly(c, coeffs_ϵ̄))
    sinΩ, cosΩ = sincos(deg2rad(evalpoly(c, coeffs_Ω_A)))
    Δψ = deg2rad((PE.coeff_Δψ / 3600) * sinΩ)
    Δϵ = deg2rad((PE.coeff_Δϵ / 3600) * cosΩ)
    nutation = Rx(-(ϵ + Δϵ)) * (Rz(-Δψ) * Rx(ϵ))
    return (nutation * corrections) * precession
end

@taylorize function rotation!(dx, x, p, t)
    M = orientation(t)
    for i in eachindex(M)
        dx[i] = M[i]
    end
    return nothing
end

degree = 15
t, x, dx = TI.init_expansions(8455.5, zeros(9), degree)
buffer = PE.allocate_c2t_jpl_de430(t)
rv = TI._allocate_jetcoeffs!(Val(rotation!), t, x, dx, nothing)
@assert rv isa TI.TaylorizeIR.Jet
TI.jetcoeffs!(Val(rotation!), t, x, dx, nothing, rv)
ref = PE.c2t_jpl_de430(t)
@assert all(dx[i][k] == ref[i][k] for i in eachindex(ref) for k in 0:degree-1)

# The second timing includes the computation of the nine solution components.
@show VERSION pkgversion(PE) degree
@btime PE.c2t_jpl_de430!($t, $buffer)
@btime TI.jetcoeffs!(Val(rotation!), $t, $x, $dx, nothing, $rv)

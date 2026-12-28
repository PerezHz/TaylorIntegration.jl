# This file is part of the TaylorIntegration.jl package; MIT licensed

import NEOs

# The serial method of newtonian! evaluates the ephemeris one component
# at a time. Each call computes all orders, and only the constant term of
# the time is needed to select the segment and shift its expansion.
@inline (j::TaylorizeIR.Jet)(k, n::Int, ::typeof(NEOs.ephemeristime), y, t) =
    (NEOs.ephemeristime(y, t), n)

# neos.jl can also load the earlier prototype for comparison.
if isdefined(TaylorizeIR, :order_zero_only)
    TaylorizeIR.order_zero_only(::typeof(NEOs._evaluate_ephemeris_component!)) = true
end

@inline function (j::TaylorizeIR.Jet)(k, n::Int, ::typeof(NEOs._evaluate_ephemeris_component!),
        y, ind, δt, i)
    iszero(k) && NEOs._evaluate_ephemeris_component!(y, ind, δt, i)
    return nothing, n
end

TaylorizeIR.@taylorize asteroid!(dq, q, p, t) = NEOs.newtonian!(Val(false), dq, q, p, t)

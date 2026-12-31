# This file is part of the TaylorIntegration.jl package; MIT licensed

import NEOs

# Each shift of an ephemeris component computes all its coefficients.
@static if isdefined(TaylorizeIR, Symbol("@order_zero"))
    TaylorizeIR.@order_zero NEOs._evaluate_ephemeris_component!
else
    # neos.jl can also load the earlier prototype for comparison.
    @inline (j::TaylorizeIR.Jet)(k, n::Int, ::typeof(NEOs.ephemeristime), y, t) =
        (NEOs.ephemeristime(y, t), n)

    if isdefined(TaylorizeIR, :order_zero_only)
        TaylorizeIR.order_zero_only(::typeof(NEOs._evaluate_ephemeris_component!)) = true
    end
    @inline function (j::TaylorizeIR.Jet)(k, n::Int, ::typeof(NEOs._evaluate_ephemeris_component!),
            y, ind, δt, i)
        iszero(k) && NEOs._evaluate_ephemeris_component!(y, ind, δt, i)
        return nothing, n
    end
end

TaylorizeIR.@taylorize asteroid!(dq, q, p, t) = NEOs.newtonian!(Val(false), dq, q, p, t)

# This file is part of the TaylorIntegration.jl package; MIT licensed

import TaylorIntegration.TaylorSeries

# As in DE430!, use an existing method of jetcoeffs! to compute the
# expansion needed for the time delays.
TaylorIntegration.@taylorize function oscillator!(dx, x, p, t)
    dx[1] = x[2]
    dx[2] = t - x[1]
    return nothing
end

@taylorize function delayed!(dx, x, rv, t)
    local u = Taylor1(TaylorSeries.numtype(t), TaylorSeries.order(t))
    local q = [Taylor1(constant_term(x[i]), TaylorSeries.order(t)) for i in eachindex(x)]
    local dq = [Taylor1(constant_term(dx[i]), TaylorSeries.order(t)) for i in eachindex(x)]
    local _ = TaylorIntegration.jetcoeffs!(Val(oscillator!), t, q, dq, nothing, rv)
    local a = evaluate(q, u - 0.25)
    local b = evaluate(q, u - 0.5)
    dx[1] = a[1] + x[2]
    dx[2] = b[2] - x[1]
    return nothing
end

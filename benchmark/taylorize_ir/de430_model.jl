# This file is part of the TaylorIntegration.jl package; MIT licensed

import PlanetaryEphemeris as PE
using TaylorIntegration

# The delayed positions and the time are known to all orders at the
# beginning of each step, as are the entries of the inertia matrix.
TaylorizeIR.@order_zero PE.ITM::Matrix
TaylorizeIR.@order_zero PE.c2t_jpl_de430::Matrix
TaylorizeIR.@order_zero PE.ordpres_differentiate::Taylor1

TaylorizeIR.@taylorize planet!(dq, q, p, t) = PE.DE430!(dq, q, p, t)

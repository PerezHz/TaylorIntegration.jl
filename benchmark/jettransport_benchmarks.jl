# ==========
# Jet transport (dense output), pendulum
# ==========
# The `TaylorN` initial condition is built in `setup`, since the number of `TaylorN` variables is
# global state (also changed by other benchmarks).

let
    q0, t0, tf = PEND_Q0, 0.0, JT_TF
    order, abstol, maxsteps = JT_ORDER, PEND_ABSTOL, JT_MAXSTEPS
    jo = JT_JETORDER
    q0T1 = [Taylor1([q0[1], 1.0], jo), Taylor1([q0[2], 1.0], jo)]
    steps(q) = nsteps(taylorinteg(bench_pendulum!, q, t0, tf, order, abstol; maxsteps, dense = true))

    add!("JetTransport", "Float64 dense", @benchmarkable(
        taylorinteg(bench_pendulum!, $q0, $t0, $tf, $order, $abstol; maxsteps = $maxsteps, dense = true)),
        steps = steps(q0))
    add!("JetTransport", "Taylor1 dense", @benchmarkable(
        taylorinteg(bench_pendulum!, $q0T1, $t0, $tf, $order, $abstol; maxsteps = $maxsteps, dense = true)),
        steps = steps(q0T1))
    qTN = q0 + variables!("ξ", numvars = 2, order = jo, nowarn = true)
    add!("JetTransport", "TaylorN dense", @benchmarkable(
        taylorinteg(bench_pendulum!, qTN, $t0, $tf, $order, $abstol; maxsteps = $maxsteps, dense = true),
        setup = (qTN = $q0 + variables!("ξ", numvars = 2, order = $jo, nowarn = true)), evals = 1),
        steps = steps(qTN))
end

# Jet transport with explicit time dependence. On older versions we
# construct the nested expansion of time in the equations of motion.
function bench_modulated(x, p, t)
    if t isa Taylor1{<:Real}
        u = Taylor1(zero(x[0]), order(t))
        for i in eachindex(t)
            u[i][0] = t[i]
        end
        return sin(u) * x
    end
    return sin(t) * x
end

function bench_modulated!(dx, x, p, t)
    dx[1] = bench_modulated(x[1], p, t)
    return nothing
end

let
    for m in (2, 16)
        q = 1 + Taylor1(m)
        for (label, rhs, x0) in (("scalar", bench_modulated, q), ("vector", bench_modulated!, [q]))
            sol = taylorinteg(rhs, x0, 0.0, 1.0, 16, 1e-14; parse_eqs = false, dense = false)
            @assert last(sol.x) ≈ q * exp(1 - cos(1.0))
            add!("JetTransport", "Taylor1 time $label $m", @benchmarkable(
                taylorinteg($rhs, $x0, 0.0, 1.0, 16, 1e-14; parse_eqs = false, dense = false)),
                steps = nsteps(sol))
        end
    end
end

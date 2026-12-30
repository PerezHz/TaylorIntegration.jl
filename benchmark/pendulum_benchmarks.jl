# ==========
# Pendulum with root finding (events: velocity = 0)
# ==========

let
    q0, t0, tf = PEND_Q0, PEND_T0, PEND_TF
    order, abstol, maxsteps = PEND_ORDER, PEND_ABSTOL, PEND_MAXSTEPS
    pe = true
    n = nsteps(taylorinteg(bench_pendulum!, q0, t0, tf, order, abstol;
        g = pendulum_event, maxsteps, parse_eqs = pe, dense = false))

    for dense in (false, true)
        label = "parsed" * (dense ? " dense" : "")
        add!("Pendulum", "events/$label", @benchmarkable(
            taylorinteg(bench_pendulum!, $q0, $t0, $tf, $order, $abstol;
                g = pendulum_event, maxsteps = $maxsteps, parse_eqs = $pe, dense = $dense)), steps = n)
    end

    trange = collect(range(t0, tf, length = 1001))
    add!("Pendulum", "events/parsed trange", @benchmarkable(
        taylorinteg(bench_pendulum!, $q0, $trange, $order, $abstol;
            g = pendulum_event, maxsteps = $maxsteps, parse_eqs = $pe)), steps = n)

    cache = TI.init_cache(Val(false), t0, q0, maxsteps, order, bench_pendulum!)
    add!("Pendulum", "events/parsed inplace", @benchmarkable(
        taylorinteg!(Val(false), bench_pendulum!, $q0, $t0, $tf, $abstol, $cache, nothing;
            g = pendulum_event, maxsteps = $maxsteps)), steps = n)
    cache = TI.init_cache(Val(false), trange, q0, maxsteps, order, bench_pendulum!)
    add!("Pendulum", "events/parsed trange inplace", @benchmarkable(
        taylorinteg!(bench_pendulum!, $q0, $trange, $abstol, $cache, nothing;
            g = pendulum_event, maxsteps = $maxsteps)), steps = n)
end

# Only two prescribed times and no crossings of x[2] = 0. A large maxsteps
# makes the cost of allocating storage for unused event states apparent.
let
    q0, trange = ones(64), [0.0, 1.0]
    order, abstol, maxsteps, maxstepsize = 8, 1.0e-12, 50_000, 0.25
    n = nsteps(taylorinteg(bench_unit_rate!, q0, first(trange), last(trange), order, abstol;
        g = pendulum_event, maxstepsize, parse_eqs = false, dense = false))
    add!("Pendulum", "events/trange no crossings", @benchmarkable(
        taylorinteg(bench_unit_rate!, $q0, $trange, $order, $abstol;
            g = pendulum_event, maxsteps = $maxsteps, maxstepsize = $maxstepsize,
            parse_eqs = false)), steps = n)
end

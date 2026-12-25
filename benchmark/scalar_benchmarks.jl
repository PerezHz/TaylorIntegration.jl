# ==========
# Scalar problem: x' = b - x^2
# ==========
# Very short integrations: dominated by the cost per call (cache construction, parsing check).

let
    x0, t0, tf = SCALAR_X0, SCALAR_T0, SCALAR_TF
    order, abstol, maxsteps = SCALAR_ORDER, SCALAR_ABSTOL, SCALAR_MAXSTEPS
    steps(f, pe) = nsteps(taylorinteg(f, x0, t0, tf, order, abstol; maxsteps, parse_eqs = pe, dense = false))

    for pe in (true, false)
        label = pe ? "parsed" : "noparse"
        add!("Scalar", "riccati/$label", @benchmarkable(
            taylorinteg(scalar_riccati, $x0, $t0, $tf, $order, $abstol;
                maxsteps = $maxsteps, parse_eqs = $pe, dense = false)), steps = steps(scalar_riccati, pe))
    end
    add!("Scalar", "riccati/plain", @benchmarkable(
        taylorinteg(scalar_plain, $x0, $t0, $tf, $order, $abstol; maxsteps = $maxsteps, dense = false)),
        steps = steps(scalar_plain, false))
    add!("Scalar", "riccati/parsed dense", @benchmarkable(
        taylorinteg(scalar_riccati, $x0, $t0, $tf, $order, $abstol;
            maxsteps = $maxsteps, parse_eqs = true, dense = true)), steps = steps(scalar_riccati, true))

    trange = collect(range(t0, tf, length = 101))
    n = steps(scalar_riccati, true)
    add!("Scalar", "riccati/parsed trange", @benchmarkable(
        taylorinteg(scalar_riccati, $x0, $trange, $order, $abstol; maxsteps = $maxsteps)), steps = n)

    cache = TI.init_cache(Val(false), t0, x0, maxsteps, order, scalar_riccati)
    add!("Scalar", "riccati/parsed inplace", @benchmarkable(
        TI.taylorinteg!(Val(false), scalar_riccati, $x0, $t0, $tf, $abstol, $cache, nothing;
            maxsteps = $maxsteps, copy_solution = Val(false))), steps = n)
    cachet = TI.init_cache(Val(false), trange, x0, maxsteps, order, scalar_riccati)
    add!("Scalar", "riccati/parsed trange inplace", @benchmarkable(
        TI.taylorinteg!(scalar_riccati, $x0, $trange, $abstol, $cachet, nothing;
            maxsteps = $maxsteps, copy_solution = Val(false))), steps = n)
end

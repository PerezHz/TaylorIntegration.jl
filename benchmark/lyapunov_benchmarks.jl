# ==========
# Lyapunov spectrum of the Lorenz system
# ==========
# `lyap_taylorinteg` needs the number of `TaylorN` variables to be the dimension of the system; it is
# set in `setup`, since other benchmarks (jet transport) change this global state.

using LinearAlgebra: I

let
    q0, t0, tf = LORENZ_Q0, LORENZ_T0, LORENZ_TF
    order, abstol, maxsteps = LORENZ_ORDER, LORENZ_ABSTOL, LORENZ_MAXSTEPS
    pars = LORENZ_PARS
    variables!("δ", order = 1, numvars = 3, nowarn = true)

    sol = lyap_taylorinteg(lorenz!, q0, t0, tf, order, abstol, pars; maxsteps, parse_eqs = true)
    n = nsteps(sol)
    add!("Lyapunov", "lorenz/parsed", @benchmarkable(
        lyap_taylorinteg(lorenz!, $q0, $t0, $tf, $order, $abstol, $pars;
            maxsteps = $maxsteps, parse_eqs = true),
        setup = (variables!("δ", order = 1, numvars = 3, nowarn = true)), evals = 1), steps = n)

    trange = collect(range(t0, tf, length = 1001))
    add!("Lyapunov", "lorenz/parsed trange", @benchmarkable(
        lyap_taylorinteg(lorenz!, $q0, $trange, $order, $abstol, $pars;
            maxsteps = $maxsteps, parse_eqs = true),
        setup = (variables!("δ", order = 1, numvars = 3, nowarn = true)), evals = 1), steps = n)

    # A single step isolates the cost of reusing the cache for short integrations.
    for (times, label, steps) in (
        ((t0, tf), "parsed inplace", n),
        ((trange,), "parsed trange inplace", n),
        ((t0, sol.t[2]), "parsed one step inplace", 1),
    )
        cache = TI.init_cache_lyap(first(times), q0, maxsteps, order, lorenz!, pars)
        # Earlier versions require the caller to initialize the first-order
        # variations and restore the identity matrix before each integration.
        for i in eachindex(cache.dvars)
            cache.dvars[i] = one(cache.x[1]) * TaylorN(Taylor1{eltype(q0)}, i, order = 1)
        end
        add!("Lyapunov", "lorenz/$label", @benchmarkable(
            TI.lyap_taylorinteg!(lorenz!, $q0, $times..., $abstol, $(cache.rv), $cache,
                                 $pars, nothing; maxsteps = $maxsteps, parse_eqs = $(cache.parse_eqs)),
            setup = (copyto!($(cache.jt), I)), evals = 1), steps = steps)
    end
end

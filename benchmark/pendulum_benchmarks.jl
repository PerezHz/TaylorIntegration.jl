# ==========
# Pendulum with root finding (events: velocity = 0)
# ==========

# CI also runs this suite on the base branch, which may still require a positional g.
if hasmethod(taylorinteg, Tuple{typeof(bench_pendulum!),Vector{Float64},Float64,
                               Float64,Int,Float64,Nothing}, (:g,))
    const EVENT_ARGS = ()
    const EVENT_KWARGS = (; g = pendulum_event)
else
    const EVENT_ARGS = (pendulum_event,)
    const EVENT_KWARGS = (;)
end

let
    q0, t0, tf = PEND_Q0, PEND_T0, PEND_TF
    order, abstol, maxsteps = PEND_ORDER, PEND_ABSTOL, PEND_MAXSTEPS
    pe = true
    n = nsteps(taylorinteg(bench_pendulum!, EVENT_ARGS..., q0, t0, tf, order, abstol;
        EVENT_KWARGS..., maxsteps, parse_eqs = pe, dense = false))

    for dense in (false, true)
        label = "parsed" * (dense ? " dense" : "")
        add!("Pendulum", "events/$label", @benchmarkable(
            taylorinteg(bench_pendulum!, EVENT_ARGS..., $q0, $t0, $tf, $order, $abstol;
                EVENT_KWARGS..., maxsteps = $maxsteps, parse_eqs = $pe, dense = $dense)), steps = n)
    end

    trange = collect(range(t0, tf, length = 1001))
    add!("Pendulum", "events/parsed trange", @benchmarkable(
        taylorinteg(bench_pendulum!, EVENT_ARGS..., $q0, $trange, $order, $abstol;
            EVENT_KWARGS..., maxsteps = $maxsteps, parse_eqs = $pe)), steps = n)

    cache = TI.init_cache(Val(false), t0, q0, maxsteps, order, bench_pendulum!)
    add!("Pendulum", "events/parsed inplace", @benchmarkable(
        taylorinteg!(Val(false), bench_pendulum!, EVENT_ARGS..., $q0, $t0, $tf,
                     $abstol, $cache, nothing; EVENT_KWARGS..., maxsteps = $maxsteps)),
        steps = n)
    cache = TI.init_cache(Val(false), trange, q0, maxsteps, order, bench_pendulum!)
    add!("Pendulum", "events/parsed trange inplace", @benchmarkable(
        taylorinteg!(bench_pendulum!, EVENT_ARGS..., $q0, $trange, $abstol, $cache,
                     nothing; EVENT_KWARGS..., maxsteps = $maxsteps)), steps = n)
end

# Only two prescribed times and no crossings of x[2] = 0. A large maxsteps
# makes the cost of allocating storage for unused event states apparent.
let
    q0, trange = ones(64), [0.0, 1.0]
    order, abstol, maxsteps, maxstepsize = 8, 1.0e-12, 50_000, 0.25
    n = nsteps(taylorinteg(bench_unit_rate!, EVENT_ARGS..., q0, first(trange), last(trange),
        order, abstol; EVENT_KWARGS..., maxstepsize, parse_eqs = false, dense = false))
    add!("Pendulum", "events/trange no crossings", @benchmarkable(
        taylorinteg(bench_unit_rate!, EVENT_ARGS..., $q0, $trange, $order, $abstol;
            EVENT_KWARGS..., maxsteps = $maxsteps, maxstepsize = $maxstepsize, parse_eqs = false)), steps = n)
end

# This file is part of the TaylorIntegration.jl package; MIT licensed

# Run each method in a fresh Julia process. With more than one thread
# use the threaded equations of motion distributed with NEOs.jl.
using BenchmarkTools, TaylorIntegration
const TI = TaylorIntegration
import TaylorIntegration: TaylorizeIR
include("neos_model.jl")

TaylorizeIR.@order_zero NEOs.t2c_earth! 1

const threaded = Threads.threadpoolsize() > 1
if "--direct" in ARGS
    # Let the model choose between its serial and threaded methods.
    TaylorizeIR.@taylorize nongravs!(dx, x, p, t) = NEOs.nongravs!(dx, x, p, t)
else
    TaylorizeIR.@taylorize nongravs!(dx, x, p, t) = NEOs.nongravs!(Val(threaded), dx, x, p, t)
end

# Build the dynamical parameters without compiling either specialized
# method of jetcoeffs! in the constructor of PropagationBuffer.
reference!(dx, x, p, t) = NEOs.nongravs!(Val(false), dx, x, p, t)
for fn in (:numberofbodies, :gm, :bodyindices, :velocitybodies)
    @eval NEOs.$fn(::Val{reference!}) = NEOs.$fn(Val(NEOs.nongravs!))
end

variant = first(ARGS)
variant in ("current", "ir") || error("Expected current or ir")
f = variant == "ir" ? nongravs! : NEOs.nongravs!
# Initial conditions of 2023 DW with zero non-gravitational parameters.
jd0 = 2460000.5
q0 = [-9.759018085743707E-01, 3.896554445697074E-01, 1.478066121706831E-01,
      -9.071450085084557E-03, -9.353197026254517E-03, -5.610023032269034E-03,
      0.0, 0.0, 0.0]
x0 = if "--taylor1s" in ARGS
    q0 .+ 1e-8 * NEOs.Taylor1S(Float64, Val(5))
elseif "--jet-transport" in ARGS
    sp = JetSpace(order=2, variables=[Symbol(:u, i) for i in eachindex(q0)])
    q0 .+ 1e-8 .* variables(sp)
else
    q0
end
t0 = jd0 - NEOs.JD_J2000
tf = 36.525
params = NEOs.Parameters(order=15, maxsteps=100, abstol=1e-12, threads=threaded, parse_eqs=false)
p = NEOs.PropagationBuffer(reference!, x0, jd0, (t0, t0+tf), params).dparams
@show VERSION Threads.threadpoolsize() pkgversion(NEOs) pathof(TI) variant eltype(x0) p.N
GC.gc()

setup = @timed TI.init_cache(Val(false), 0.0, x0, params.maxsteps, params.order, f, p)
cache = setup.value
@assert cache.parse_eqs === Val(true)
@assert cache.rv isa (variant == "ir" ? TaylorizeIR.Jet : TI.RetAlloc)
first_solve = @timed taylorinteg!(Val(false), f, x0, 0.0, tf, params.abstol, cache, p;
    copy_solution=Val(false))
@show setup.time setup.compile_time setup.bytes first_solve.time first_solve.compile_time
@show setup.time + first_solve.time setup.compile_time + first_solve.compile_time
flush(stdout)

sol = first_solve.value
ref = taylorinteg(reference!, x0, 0.0, tf, params.order, params.abstol, p;
    parse_eqs=false, dense=false)
@assert sol.t == ref.t && sol.x == ref.x && last(sol.t) == tf
args = TI.init_expansions(0.0, x0, params.order)
expected = TI.init_expansions(0.0, x0, params.order)
TI.jetcoeffs!(Val(f), args..., p, cache.rv)
TI.jetcoeffs!(reference!, expected..., similar(expected[2]), p)
@assert args[2] == expected[2]
@assert all(a[0:params.order-1] == b[0:params.order-1] for (a, b) in zip(args[3], expected[3]))

coeffs = @benchmark TI.jetcoeffs!(Val($f), $args..., $p, $(cache.rv)) samples=501 evals=1 seconds=1
solve = @benchmark taylorinteg!(Val(false), $f, $x0, 0.0, $tf, $(params.abstol), $cache, $p;
    copy_solution=Val(false)) samples=501 evals=1 seconds=1
@assert sol.t == ref.t && sol.x == ref.x
@show length(sol.t)-1 median(coeffs).time/1e3 median(coeffs).allocs
@show median(solve).time/1e3 median(solve).allocs

if "--ephemeris" in ARGS
    # Use the coefficients of each polynomial in the active segment.
    TaylorizeIR.@taylorize function ephemeris!(dx, x, polynomials, t)
        for i in eachindex(dx)
            dx[i] = evalpoly(t, polynomials[i])
        end
        return nothing
    end

    y = p.sseph
    time = first(TI.init_expansions(t0, q0, params.order))
    ind, δt = NEOs.ephemeristime(y, time)
    polynomials = [collect(y.eph.p[ind, i].coeffs) for i in y.active]
    state = TI.init_expansions(δt, zeros(length(y.active)), params.order)
    rv = TI._allocate_jetcoeffs!(Val(ephemeris!), state..., polynomials)
    @assert rv isa TaylorizeIR.Jet
    TI.jetcoeffs!(Val(ephemeris!), state..., polynomials, rv)
    NEOs._evaluate_ephemeris!(Val(false), y, ind, δt)
    @assert all(state[3][i][k] == y.ephT[col][k]
        for (i, col) in enumerate(y.active) for k in 0:params.order-1)

    @show length(y.active) length(rv.tmp)
    @btime NEOs._evaluate_ephemeris!(Val(false), $y, $ind, $δt)
    @btime TI.jetcoeffs!(Val(ephemeris!), $state..., $polynomials, $rv)
end

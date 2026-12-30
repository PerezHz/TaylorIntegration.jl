# This file is part of the TaylorIntegration.jl package; MIT licensed

using TaylorIntegration
using Test
using LinearAlgebra: norm
using Logging
import Logging: Warn

module TestSurfaceCrossing
using TaylorIntegration, Test, Logging
import TaylorIntegration: surfacecrossing

# NEOs.jl extends surfacecrossing for its own event type.
struct RootFindingEvent{U<:Number}
    flag::Bool
    func::Taylor1{U}
end

surfacecrossing(old::RootFindingEvent, new::RootFindingEvent, eventorder::Int) =
    surfacecrossing((old.flag, old.func), (new.flag, new.func), eventorder)

@testset "Extending `surfacecrossing`" begin
    u, v = variables(JetSpace(order = 2, variables = [:u, :v]))
    for x in (0.0, Taylor1(2), u + v)
        a = RootFindingEvent(true, Taylor1([x - 1, x + 1], 1))
        b = RootFindingEvent(true, Taylor1([x + 1, x + 1], 1))
        c = RootFindingEvent(true, Taylor1([x - 1, x - 1], 1))
        z = RootFindingEvent(true, Taylor1([x, x], 1))
        @test (@test_logs min_level = Logging.Warn surfacecrossing(a, b, 0))
        @test surfacecrossing(b, a, 0)
        @test !surfacecrossing(a, b, 1)
        @test !surfacecrossing(a, c, 0)
        @test surfacecrossing(a, c, 1)
        @test !surfacecrossing(a, z, 0)
        @test !surfacecrossing(z, b, 0)
        @test !surfacecrossing(RootFindingEvent(false, a.func), b, 0)
        @test !surfacecrossing(a, RootFindingEvent(false, b.func), 0)
    end
end
end

struct PositionEvent{T}
    position::T
end
(g::PositionEvent)(dx, x, p, t) = (true, x[1] - g.position)

@testset "Optional event function" begin
    local TI = TaylorIntegration
    f(x, p, t) = one(x)
    function f!(dx, x, p, t)
        dx[1] = one(x[1])
        return nothing
    end
    g = PositionEvent(0.25)
    for times in ((0, 1.0), (Float32[0, 1],))
        for (rhs, q0) in ((f, 0), (f!, [0]))
            sol = taylorinteg(rhs, q0, times..., 6, 1e-16)
            @test taylorinteg(rhs, q0, times..., 6, 1e-16; g = nothing) == sol
            @test isnothing(sol.tevents) && isnothing(sol.xevents) && isnothing(sol.gresids)
        end
        @test_throws ArgumentError taylorinteg(f, 0, times..., 6, 1e-16; g)
        sol = taylorinteg(f!, [0], times..., 6, 1e-16; g)
        @test sol.tevents == sol.xevents[:, 1] == [0.25]
        @test sol.gresids == [0.0]
    end

    # Reuse the same cache with and without an event function.
    output = TI.NonDenseOutput()
    cache = TI.init_cache(output, 0.0, [0.0], 3, 6, f!)
    args = (0.0, 1.0, 1e-16, cache, nothing)
    sol = @inferred taylorinteg!(output, f!, [0.0], args...; g)
    @test sol.tevents == [0.25]
    for eventorder in (-1, 7)
        @test_throws AssertionError taylorinteg!(output, f!, [1.0], args...; g, eventorder)
        @test cache.xv[:, 1] == [0.0]
    end
    plain = @inferred taylorinteg!(output, f!, [0.0], args...; g = nothing)
    @test plain.t == sol.t && plain.x == sol.x
    @test isnothing(plain.tevents)

    # Find a zero of the first derivative, with and without parameters.
    g2(dx, x, p, t) = (true, (x[1] - something(p, 0.25))^2)
    q0 = [0.0]
    trange = [0.0, 0.5, 1.0]
    opts = (g = g2, eventorder = 1, newtoniter = 5, nrabstol = 1e-14, maxsteps = 3)
    for times in ((0.0, 1.0), (trange,)), params in ((), (0.375,))
        sol = taylorinteg(f!, q0, times..., 6, 1e-16, params...; opts...)
        @test sol.tevents == [isempty(params) ? 0.25 : only(params)]
    end
    for output in (Val(false), TI.NonDenseOutput(), Val(true), TI.DenseOutput())
        cache = TI.init_cache(output, 0.0, q0, 3, 6, f!, 0.375)
        sol = @inferred taylorinteg!(output, f!, q0, 0.0, 1.0, 1e-16, cache, 0.375; opts...)
        @test sol.tevents == [0.375]
    end
    cache = TI.init_cache(Val(false), trange, q0, 3, 6, f!, 0.375)
    sol = @inferred taylorinteg!(f!, q0, trange, 1e-16, cache, 0.375;
                                 opts..., copy_solution = Val(false))
    @test sol.tevents == [0.375]
    @test Base.mightalias(sol.x, cache.xv)
end

@testset "Testing `rootfinding.jl`" begin

    max_iters_reached() = "Maximum number of integration steps reached; exiting.\n"
    step_zero() = "The step-size is zero; aborting integration."

    err_newton_raphson() =
        "Newton-Raphson did not converge for prescribed tolerance and maximum allowed iterations.\n"
    local _order = 28
    local _abstol = 1.0E-20
    local _reltol = 1.0E-15

    function pendulum!(dx, x, p, t)
        dx[1] = x[2]
        dx[2] = -sin(x[1])
        nothing
    end

    g(dx, x, p, t) = (true, x[2])

    t0 = 0.0
    x0 = [1.3, 0.0]
    Tend = 7.019250311844546

    p = variables!("ξ", numvars = length(x0), order = 2, nowarn = true)
    x0N = x0 + p
    ξ = Taylor1(2)
    x01 = x0 + [ξ, ξ]

    #warm-up lap and preliminary tests
    sol = (@test_logs (Warn, max_iters_reached()) taylorinteg(
        pendulum!,
        x0,
        t0,
        Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1,
    ))
    tv, xv, tvS, xvS, gvS = sol.t, sol.x, sol.tevents, sol.xevents, sol.gresids
    @test size(tv) == (2,)
    @test tv[1] == t0
    @test size(xv) == (2, 2)
    @test xv[1, :] == x0
    @test size(tvS) == (0,)
    @test size(xvS) == (0, 2)
    @test size(gvS) == (0,)

    solN = (@test_logs (Warn, max_iters_reached()) taylorinteg(
        pendulum!,
        x0N,
        t0,
        3Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1,
    ))
    tvN, xvN, tvSN, xvSN, gvSN = solN.t, solN.x, solN.tevents, solN.xevents, solN.gresids
    @test eltype(tvN) == Float64
    @test eltype(xvN) == TaylorN{Float64}
    @test eltype(tvSN) == TaylorN{Float64}
    @test eltype(xvSN) == TaylorN{Float64}
    @test eltype(gvSN) == TaylorN{Float64}
    @test size(tvN) == (2,)
    @test tvN[1] == t0
    @test size(xvN) == (2, 2)
    @test xvN[1, :] == x0N
    @test size(tvSN) == (0,)
    @test size(xvSN) == (0, 2)
    @test size(gvSN) == (0,)

    sol1 = (@test_logs (Warn, max_iters_reached()) taylorinteg(
        pendulum!,
        x01,
        t0,
        3Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1,
    ))
    tv1, xv1, tvS1, xvS1, gvS1 = sol1.t, sol1.x, sol1.tevents, sol1.xevents, sol1.gresids
    @test eltype(tv1) == Float64
    @test eltype(xv1) == Taylor1{Float64}
    @test eltype(tvS1) == Taylor1{Float64}
    @test eltype(xvS1) == Taylor1{Float64}
    @test eltype(gvS1) == Taylor1{Float64}
    @test size(tv1) == (2,)
    @test tv1[1] == t0
    @test size(xv1) == (2, 2)
    @test xv1[1, :] == x01
    @test size(tvS1) == (0,)
    @test size(xvS1) == (0, 2)
    @test size(gvS1) == (0,)

    #testing 0-th order root-finding
    sol = (@test_logs min_level = Logging.Warn taylorinteg(
        pendulum!,
        x0,
        t0,
        3Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        reltol = _reltol,
    ))
    tv, xv, tvS, xvS, gvS = sol.t, sol.x, sol.tevents, sol.xevents, sol.gresids
    @test tv[1] == t0
    @test xv[1, :] == x0
    @test size(tvS) == (5,)
    @test norm(tvS - [Tend / 2, Tend, 3Tend / 2, 2Tend, 5Tend / 2], Inf) < 1E-13
    @test norm(gvS, Inf) < eps()

    #testing 0-th order root-finding with dense output
    sol = (@test_logs min_level = Logging.Warn taylorinteg(
        pendulum!,
        x0,
        t0,
        3Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        dense = true,
        reltol=_reltol,
    ))
    tv, xv, psol, tvS, xvS, gvS = sol.t, sol.x, sol.p, sol.tevents, sol.xevents, sol.gresids
    @test tv[1] == t0
    @test xv[1, :] == x0
    @test size(tvS) == (5,)
    @test norm(tvS - [Tend / 2, Tend, 3Tend / 2, 2Tend, 5Tend / 2], Inf) < 1E-13
    @test norm(gvS, Inf) < eps()
    for i = 1:length(tv)-1
        @test norm(psol[i, :](tv[i+1] - tv[i]) - xv[i+1, :], Inf) < 1e-13
        @test norm(sol(tv[i+1]) - xv[i+1, :], Inf) < 1e-13
    end

    #testing 0-th order root-finding with time ranges/vectors
    tvr = [t0, Tend / 2, Tend, 3Tend / 2, 2Tend, 5Tend / 2, 3Tend]
    @test_throws AssertionError taylorinteg(
        pendulum!,
        x0,
        view(tvr, :),
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        eventorder = _order + 1,
    )
    solr = (@test_logs min_level = Logging.Warn taylorinteg(
        pendulum!,
        x0,
        view(tvr, :),
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        reltol=_reltol,
    ))
    xvr, tvSr, xvSr, gvSr = solr.x, solr.tevents, solr.xevents, solr.gresids
    @test xvr[1, :] == x0
    @test size(tvSr) == (5,)
    @test size(tvSr) == size(tvr[2:end-1])
    @test norm(tvSr - tvr[2:end-1], Inf) < 1E-13
    @test norm(tvr[2:end-1] - tvSr, Inf) < 1.1E-14
    @test norm(xvr[2:end-1, :] - xvSr, Inf) < 1E-14
    @test norm(gvSr[:]) < eps()
    @test norm(tvS - tvSr, Inf) < 5E-15

    # Five events with only the initial and final times requested.
    endpoints = taylorinteg(pendulum!, x0, [t0, 3Tend], _order, _abstol; g,
                            maxsteps = 1000, reltol = _reltol)
    @test endpoints.tevents == tvSr
    @test endpoints.xevents == xvSr
    @test endpoints.gresids == gvSr

    # With no crossings, the storage for the events is independent of maxsteps.
    short = [t0, Tend / 4]
    few = taylorinteg(pendulum!, x0, short, _order, _abstol; g, maxsteps = 100)
    many = taylorinteg(pendulum!, x0, short, _order, _abstol; g, maxsteps = 50_000)
    @test isempty(few.xevents) && isempty(many.xevents)
    @test Base.summarysize((few.tevents, few.xevents, few.gresids)) ==
          Base.summarysize((many.tevents, many.xevents, many.gresids))

    @testset "Initial and final times of different types" begin
        trange = Real[t0, 0.0625, 0.5, 1]
        opts = (maxstepsize = 0.125,)
        cache = TaylorIntegration.init_cache(Val(false), trange, x0, 100, _order, pendulum!)
        complete = taylorinteg!(pendulum!, x0, trange, _abstol, cache, nothing; g, opts...)
        reference = taylorinteg(pendulum!, x0, trange, _order, _abstol; g, opts...)
        @test complete.x == reference.x == taylorinteg(
            pendulum!, x0, Float64.(trange), _order, _abstol; g, opts...).x

        # Reject an inexact final time before writing to the cache.
        @test_throws ArgumentError taylorinteg!(
            pendulum!, -x0, Real[t0, 0.0625, 0.125, 1//3], _abstol, cache, nothing; g, opts...)
        @test transpose(cache.xv) == complete.x

        # Only the first two prescribed times are reached in one step.
        stopped = (@test_logs (Warn, max_iters_reached()) taylorinteg!(
            pendulum!, x0, trange, _abstol, cache, nothing; g, opts..., maxsteps = 1))
        @test stopped.x[1:2, :] == complete.x[1:2, :]
        @test all(isnan, stopped.x[3:end, :])

        cache = TaylorIntegration.init_cache(Val(false), t0, x0, 100, _order, pendulum!)
        step = taylorinteg!(Val(false), pendulum!, x0, t0, 1, _abstol, cache, nothing; g, opts...)
        @test step.t[end] === 1.0
        @test step.x[end, :] == complete.x[end, :]
        @test_throws ArgumentError taylorinteg!(
            Val(false), pendulum!, -x0, t0, 1//3, _abstol, cache, nothing; g, opts...)
        @test cache.xv[:, 1] == x0
    end

    #testing 0-th order root-finding + TaylorN jet transport
    solN = (@test_logs min_level = Logging.Warn taylorinteg(
        pendulum!,
        x0N,
        t0,
        3Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1000,
    ))
    tvN, xvN, tvSN, xvSN, gvSN = solN.t, solN.x, solN.tevents, solN.xevents, solN.gresids
    @test size(tvSN) == size(tvS)
    @test size(xvSN) == size(xvS)
    @test size(gvSN) == size(gvS)
    @test norm(gvSN[:]) < 1E-15
    @test norm(tvSN() - tvr[2:end-1], Inf) < 1E-13
    @test norm(xvSN() - xvS, Inf) < 1E-14

    # Keep all the Taylor coefficients when the arrays for the events grow.
    endpointsN = taylorinteg(pendulum!, x0N, [t0, 3Tend], _order, _abstol; g, maxsteps = 1000)
    @test endpointsN.tevents == tvSN
    @test endpointsN.xevents == xvSN
    @test endpointsN.gresids == gvSN

    #testing 0-th order root-finding + TaylorN jet transport + dense output
    solN = (@test_logs min_level = Logging.Warn taylorinteg(
        pendulum!,
        x0N,
        t0,
        3Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        dense = true,
    ))
    tvN, xvN, psolN, tvSN, xvSN, gvSN =
        solN.t, solN.x, solN.p, solN.tevents, solN.xevents, solN.gresids
    @test size(tvSN) == size(tvS)
    @test size(xvSN) == size(xvS)
    @test size(gvSN) == size(gvS)
    @test norm(gvSN[:]) < 1E-15
    @test norm(tvSN() - tvr[2:end-1], Inf) < 1E-13
    @test norm(xvSN() - xvS, Inf) < 1E-14
    for i = 1:length(tvN)-1
        @test norm(psolN[i, :](tvN[i+1] - tvN[i]) - xvN[i+1, :], Inf) < 1e-12
        @test norm(solN(tvN[i+1]) - xvN[i+1, :], Inf) < 1e-12
    end

    root_cache = TaylorIntegration.init_cache(
        Val(true),
        t0,
        x0N,
        100,
        _order,
        pendulum!,
        nothing,
    )
    sol_root_cache1 = (@test_logs min_level = Logging.Warn TaylorIntegration.taylorinteg!(
        Val(true),
        pendulum!,
        x0N,
        t0,
        Tend / 4,
        _abstol,
        root_cache,
        nothing;
        g,
        maxsteps = 100,
        reltol = _reltol,
    ))
    stored_root_cache_p = root_cache.psol[1, 1]
    sol_root_cache1_p = sol_root_cache1.p[1, 1]
    sol_root_cache1_p_snapshot = TaylorIntegration._stored_value(sol_root_cache1_p)
    sol_root_cache2 = (@test_logs min_level = Logging.Warn TaylorIntegration.taylorinteg!(
        Val(true),
        pendulum!,
        x0N .+ [0.1, 0.0],
        t0,
        Tend / 4,
        _abstol,
        root_cache,
        nothing;
        g,
        maxsteps = 100,
        reltol = _reltol,
    ))
    @test root_cache.psol[1, 1] === stored_root_cache_p
    @test sol_root_cache1.p[1, 1] == sol_root_cache1_p_snapshot
    @test sol_root_cache1.p[1, 1] !== root_cache.psol[1, 1]
    @test sol_root_cache2.p[1, 1] !== sol_root_cache1.p[1, 1]
    @test sol_root_cache2.p[1, 1] != sol_root_cache1_p_snapshot

    #testing 0-th root-finding + Taylor1 jet transport
    sol1 = (@test_logs min_level = Logging.Warn taylorinteg(
        pendulum!,
        x01,
        t0,
        3Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1000,
    ))
    tv1, xv1, tvS1, xvS1, gvS1 = sol1.t, sol1.x, sol1.tevents, sol1.xevents, sol1.gresids
    @test size(tvS1) == size(tvS)
    @test size(xvS1) == size(xvS)
    @test size(gvS1) == size(gvS)
    @test norm(gvS1[:]) < 1E-14
    @test norm(tvS1() - tvS, Inf) < 1E-13
    @test norm(xvS1() - xvS, Inf) < 1E-14

    #testing surface higher order crossing detections and root-finding
    @test_throws AssertionError taylorinteg(
        pendulum!,
        x0,
        t0,
        3Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        eventorder = _order + 1,
        newtoniter = 2,
    )

    sol = (@test_logs (Warn, err_newton_raphson()) match_mode = :any taylorinteg(
        pendulum!,
        x0,
        t0,
        3Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        eventorder = 2,
        newtoniter = 2,
    ))
    tv, xv, tvS, xvS, gvS = sol.t, sol.x, sol.tevents, sol.xevents, sol.gresids
    @test tv[1] < tv[end]
    @test tv[1] == t0
    @test xv[1, :] == x0
    @test size(tvS) == (5,)
    @test norm(tvS - tvr[2:end-1], Inf) < 1E-13
    @test norm(gvS[:]) < 1E-15
    
    # testing backward integrations
    solb = (@test_logs (Warn, err_newton_raphson()) match_mode = :any taylorinteg(
        pendulum!,
        xv[end, :],
        3Tend,
        t0,
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        eventorder = 2,
        newtoniter = 2,
    ))
    tvb, xvb, tvSb, xvSb, gvSb = solb.t, solb.x, solb.tevents, solb.xevents, solb.gresids
    @test tvb[1] > tvb[end]
    @test tvSb[1] > tvSb[end]
    @test norm(gvSb[:]) < 1E-14
    @test norm(tvSb[2:end] - reverse(tvr[2:end-1]), Inf) < 1E-13
    @test norm(xvSb[2:end, :] .- xvS[end:-1:1, :], Inf) < 1E-13

    #testing higher order root-finding + TaylorN jet transport
    solN = (@test_logs min_level = Logging.Warn taylorinteg(
        pendulum!,
        x0N,
        t0,
        3Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        eventorder = 2,
    ))
    tvN, xvN, tvSN, xvSN, gvSN = solN.t, solN.x, solN.tevents, solN.xevents, solN.gresids
    @test size(tvSN) == size(tvS)
    @test size(xvSN) == size(xvS)
    @test size(gvSN) == size(gvS)
    @test norm(gvSN[:]) < 3E-13
    @test norm(tvSN() - tvr[2:end-1], Inf) < 1E-13
    @test norm(xvSN() - xvS, Inf) < 1E-14

    #testing higher root-finding + Taylor1 jet transport
    sol1 = (@test_logs min_level = Logging.Warn taylorinteg(
        pendulum!,
        x01,
        t0,
        3Tend,
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        eventorder = 2,
    ))
    tv1, xv1, tvS1, xvS1, gvS1 = sol1.t, sol1.x, sol1.tevents, sol1.xevents, sol1.gresids
    @test size(tvS1) == size(tvS)
    @test size(xvS1) == size(xvS)
    @test size(gvS1) == size(gvS)
    @test norm(gvS1[:]) < 1E-14
    @test norm(tvS1() - tvr[2:end-1], Inf) < 1E-13
    @test norm(xvS1() - xvS, Inf) < 1E-14

    # Tests if trange is properly sorted
    Δt = (3Tend - t0) / 1000
    tspan = t0:Δt:(3Tend-0.125)
    sol1r = (@test_logs min_level = Logging.Warn taylorinteg(
        pendulum!,
        x01,
        tspan,
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        eventorder = 2,
    ))
    xv1r, tvS1r, xvS1r, gvS1r = sol1r.x, sol1r.tevents, sol1r.xevents, sol1r.gresids
    sol1rb = (@test_logs min_level = Logging.Warn taylorinteg(
        pendulum!,
        xv1r[end, :],
        reverse(tspan),
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        eventorder = 2,
    ))
    xv1rb, tvS1rb, xvS1rb, gvS1rb = sol1rb.x, sol1rb.tevents, sol1rb.xevents, sol1rb.gresids
    @test size(xv1r) == size(xv1rb)
    @test size(tvS1r) == size(tvS1rb)
    @test size(xvS1r) == size(xvS1rb)
    @test size(gvS1r) == size(gvS1rb)
    @test norm(gvS1r[:], Inf) < 1E-14
    @test norm(gvS1rb[:], Inf) < 1E-13
    @test tvS1r[1]() < tvS1r[end]()
    @test tvS1rb[1]() > tvS1rb[end]()
    @test norm(tvS1r() - reverse(tvS1rb()), Inf) < 5e-14
    @test norm(xv1r[:, :]() - xv1rb[end:-1:1, :](), Inf) < 5e-14

    @test_throws AssertionError taylorinteg(
        pendulum!,
        x0,
        rand(t0:Δt:3Tend, 100),
        _order,
        _abstol;
        g,
        maxsteps = 1000,
        eventorder = 2,
        newtoniter = 2,
    )
end

@testset "Crossings in the last integration steps" begin
    function f!(dx, x, p, t)
        dx[1] = one(x[1])
        return nothing
    end
    g(dx, x, p, t) = (p, x[1])

    # x(t) = t - troot crosses zero inside a single step or in either of two steps.
    for trange in (0.0:0.25:1.0, 1.0:-0.25:0.0)
        t0, tmax = first(trange), last(trange)
        cache = TaylorIntegration.init_cache(Val(false), trange, [0.0], 3, 6, f!, true)
        for (h, s) in ((1.0, 0.375), (0.5, 0.125), (0.5, 0.875))
            troot = t0 + s * (tmax - t0)
            q0 = [t0 - troot]
            opts = (maxsteps = 3, maxstepsize = h)
            sampled = @inferred taylorinteg!(f!, q0, trange, 1e-16, cache, true; g, opts...)
            for dense in (true, false)
                sol = taylorinteg(f!, q0, t0, tmax, 6, 1e-16, true; g, opts..., dense)
                @test sol.tevents == sampled.tevents == [troot]
                @test sol.xevents == sampled.xevents == zeros(1, 1)
                @test sol.gresids == sampled.gresids == [0.0]
            end

            # Reuse the cache with the first component of g set to false.
            skipped = taylorinteg!(f!, q0 .+ 0.0625, trange, 1e-16, cache, false; g,
                                   opts..., copy_solution = Val(false))
            @test isempty(skipped.tevents) && isempty(skipped.gresids)
            @test size(skipped.xevents) == (0, 1)
            @test sampled.x[:, 1] == trange .- troot
            @test skipped.x == sampled.x .+ 0.0625
        end
    end

    # The derivative of x(t)^2 changes sign, although x(t)^2 does not.
    g2(dx, x, p, t) = (true, x[1]^2)
    sol = taylorinteg(f!, [-0.25], [0.0, 1.0], 6, 1e-16; g = g2, eventorder = 1)
    @test sol.tevents == [0.25]
    @test sol.gresids == [0.0]

    # Allow for roundoff relative to the elapsed time when integrating
    # backwards to zero. A crossing further inside the interval is retained.
    near_zero(dx, x, p, t) = (true, t - p)
    for offset in (1.25eps(), 2eps())
        sol = taylorinteg(f!, [1.5], [1.5, 0.0], 8, 1e-16, offset; g = near_zero,
                          maxstepsize = 1.375)
        @test sol.tevents == (offset < 1.5eps() ? Float64[] : [offset])
    end

    # An event may depend on time alone, also during jet transport.
    gt(dx, x, p, t) = (true, t - 0.125)
    for h in (0.25, 1.0)
        sol = taylorinteg(f!, [1.0 + Taylor1(2)], 0.0, 1.0, 8, 1e-16; g = gt, maxstepsize = h)
        @test sol.tevents == [0.125]
        @test sol.xevents[1, 1] == 1.125 + Taylor1(2)
    end
    disabled(dx, x, p, t) = (false, Taylor1(0.0, 0))
    @test isempty(taylorinteg(f!, [0.0], 0.0, 1.0, 8, 1e-16; g = disabled, eventorder = 1).tevents)

    # Only the event function needs to be evaluated at the final time.
    function restricted!(dx, x, p, t)
        @assert t[0] < 1.0
        dx[1] = one(x[1])
        return nothing
    end
    gated(dx, x, p, t) = (x[1][0] < p && dx[1][0] == 1.0, x[1])
    for limit in (0.5, 1.0)
        sol = taylorinteg(restricted!, [-0.25], [0.0, 1.0], 8, 1e-16, limit; g = gated)
        @test sol.tevents == (limit == 0.5 ? Float64[] : [0.25])
    end

    # Newton's method alone converges to a zero outside the integration interval.
    cubic(dx, x, p, t) = (true, (t - 0.2) * (t - 1.1) * (t - 1.2))
    for trange in ([0.0, 1.0], [1.0, 0.0])
        sol = taylorinteg(f!, [0.0], trange, 8, 1e-16; g = cubic)
        @test sol.tevents ≈ [0.2]
        @test abs(only(sol.gresids)) < 1e-15
    end
end

@testset "Values of the event function at crossings" begin
    function unit_rate!(dx, x, p, t)
        dx[1] = one(x[1])
        return nothing
    end

    # The Taylor expansion of g about zero need not converge at the endpoint.
    positive(dx, x, p, t) = (true, inv(1 + 2t))
    fractional(dx, x, p, t) = (true, (t - 0.3) / (1 + 2t))
    high_order(dx, x, p, t) = (true, 1 - 2t^8)
    function borrowed(dx, x, buffer, t)
        TaylorSeries.identity!(buffer, t - 0.25)
        return true, buffer
    end

    for times in ((0.0, 1.0), ([0.0, 1.0],))
        sol = taylorinteg(unit_rate!, [0.0], times..., 7, 1e-16; g = positive)
        @test isempty(sol.tevents)
        for ord in (7, 8)
            sol = taylorinteg(unit_rate!, [0.0], times..., ord, 1e-16; g = fractional)
            te = only(sol.tevents)
            @test te ≈ 0.3 atol = 1e-15
            @test only(sol.gresids) == (te - 0.3) / (1 + 2te)
        end
        sol = taylorinteg(unit_rate!, [0.0], times..., 7, 1e-16; g = high_order)
        @test only(sol.tevents) ≈ 2.0^(-1/8)

        # The second call to g overwrites the polynomial returned by the first.
        buffer = Taylor1(0.0, 8)
        sol = taylorinteg(unit_rate!, [0.0], times..., 8, 1e-16, buffer; g = borrowed)
        @test sol.tevents == [0.25]
        @test sol.xevents[:, 1] == [0.25]
        @test sol.gresids == [0.0]
    end

    # A real event on a complex state and a Float64 event on a Float32 state.
    # Check both the first of several steps and a single step.
    event(dx, x, p, t) = (true, p * (t - 0.125))
    for h in (0.25, 1.0), (q0, p) in (([1.0 + 1.0im], 1.0), (Float32[0], 1e-50))
        sol = taylorinteg(unit_rate!, q0, 0.0, 1.0, 8, 1e-16, p; g = event, maxstepsize = h)
        @test sol.tevents == [0.125]
        @test sol.xevents[:, 1] == q0 .+ 0.125
        @test sol.gresids == [0.0]
    end

    # Sign changes should not be lost when the product underflows.
    @test TaylorIntegration.surfacecrossing(-1e-200, 1e-200)

    # The initial time and the tolerance may have different types.
    trange = Real[0f0, 1.0]
    sol = taylorinteg(unit_rate!, [1.0], trange, 8, 1e-16, 1.0; g = event,
                      maxstepsize = 0.25)
    @test sol.t === trange
    @test sol.tevents == [0.125]

    # The time of the crossing may depend on the initial conditions.
    position(dx, x, p, t) = (true, x[1])
    ξ = Taylor1(2)
    sol = taylorinteg(unit_rate!, [-0.25 + ξ], 0.0, 1.0, 8, 1e-16; g = position)
    @test only(sol.tevents) == 0.25 - ξ
    @test iszero(only(sol.xevents))
end

@testset "Root evaluation with pre-allocated auxiliaries" begin
    sp = JetSpace(order = 2, variables = [:u, :v])
    u, v = variables(sp)
    for x in (Taylor1(2), u + v)
        a = [Taylor1([one(x), 2one(x), one(x)], 2),
             Taylor1([2one(x), 2one(x)], 2)]
        dest = [zero(x), zero(x)]
        evalaux = zero(x)
        for value in (0.5, 0.5 + x)
            @test isnothing(TaylorIntegration._evaluate_root!(a, value, dest, evalaux))
            @test dest == [one(x) * (1 + 2value + value^2), one(x) * (2 + 2value)]
            @test (@allocated TaylorIntegration._evaluate_root!(a, value, dest, evalaux)) == 0
            @test dest == evaluate(a, value)
        end
    end
end

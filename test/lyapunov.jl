# This file is part of the TaylorIntegration.jl package; MIT licensed

using TaylorIntegration
using LinearAlgebra: norm, tr, dot, istriu, diag, I
using Test
using Logging
import Logging: Warn

@testset "Testing `lyapunov.jl`" begin

    max_iters_reached() = "Maximum number of integration steps reached; exiting.\n"
    step_zero() = "The step-size is zero; aborting integration."

    local _order = 28
    local _abstol = 1.0E-20
    local _reltol = 1.0E-15

    #Lorenz system parameters
    local σ = 16.0
    local β = 4.0
    local ρ = 45.92

    #Lorenz system ODE:
    function lorenz!(dx, x, p, t)
        dx[1] = σ * (x[2] - x[1])
        dx[2] = x[1] * (ρ - x[3]) - x[2]
        dx[3] = x[1] * x[2] - β * x[3]
        nothing
    end

    #Lorenz system Jacobian (in-place):
    function lorenz_jac!(jac, x, p, t)
        jac[1, 1] = -σ + zero(x[1])
        jac[1, 2] = σ + zero(x[1])
        jac[1, 3] = zero(x[1])
        jac[2, 1] = ρ - x[3]
        jac[2, 2] = -1.0 + zero(x[1])
        jac[2, 3] = -x[1]
        jac[3, 1] = x[2]
        jac[3, 2] = x[1]
        jac[3, 3] = -β + zero(x[1])
        nothing
    end

    @testset "Taylor1 jet transport with the variational equations" begin
        function quadratic!(dx, x, p, t)
            dx[1] = t * x[1]^2
            return nothing
        end
        function quadratic_jac!(jac, x, p, t)
            jac[1, 1] = 2t * x[1]
            return nothing
        end
        # The components of the initial condition must be stored independently,
        # also for Taylor expansions of order zero.
        function diagonal!(dx, x, p, t)
            dx[1] = x[1]
            dx[2] = -x[2]
            return nothing
        end
        function diagonal_jac!(jac, x, p, t)
            jac[1, 1] = one(t)
            jac[2, 2] = -one(t)
            return nothing
        end
        q = [1 + Taylor1(0), 2 + Taylor1(0)]
        ts = [0.0, 0.0]
        for sol in (taylorinteg(diagonal!, q, ts, 16, 1e-14),
                    lyap_taylorinteg(diagonal!, q, ts, 16, 1e-14, nothing, diagonal_jac!))
            @test sol.x[1, :] == sol.x[2, :] == [1 + Taylor1(0), 2 + Taylor1(0)]
        end

        for m in (0, 2), times in ((0.0, 0.2), (0.0:0.05:0.2,), (0.0:-0.05:-0.2,))
            q0 = [1 + Taylor1(m)]
            sol = lyap_taylorinteg(quadratic!, q0, times..., 16, 1e-14, nothing,
                                   quadratic_jac!; maxstepsize = 0.08)
            @test q0 == [1 + Taylor1(m)]
            @test sol.x[1, 1] == q0[1]
            for i in 2:length(sol.t)
                t = sol.t[i]
                den = 1 - q0[1] * t^2 / 2
                @test sol.x[i, 1] ≈ q0[1] / den
                @test sol.λ[i, 1] ≈ -2log(den) / t
            end
        end
    end

    @testset "Test `stabilitymatrix!`" begin
        t0 = rand() #the initial time
        xi = variables!("δ", order = 1, numvars = 3, nowarn = true)
        t_ = Taylor1([t0, 1], _order)
        δx = Array{TaylorN{Taylor1{Float64}}}(undef, 3)
        dδx = similar(δx)
        jac_auto = Array{Taylor1{Float64}}(undef, 3, 3)
        jac_user = Array{Taylor1{Float64}}(undef, 3, 3)
        _δv = Array{TaylorN{Taylor1{Float64}}}(undef, 3)
        for ind = 1:3
            _δv[ind] = one(t_) * TaylorN(Taylor1{Float64}, ind, order = 1)
        end
        # test computation of jac via: autodiff and user-provided Jacobian function
        for i = 1:10
            x0 = 10rand(3) #the initial condition
            x0T = Taylor1.(x0, _order)
            TaylorIntegration.stabilitymatrix!(
                lorenz!,
                t_,
                x0T,
                δx,
                dδx,
                jac_auto,
                _δv,
                nothing,
            )
            @test tr(constant_term.(jac_auto)) == -(1 + σ + β)
            TaylorIntegration.stabilitymatrix!(
                lorenz!,
                t_,
                x0T,
                δx,
                dδx,
                jac_user,
                _δv,
                nothing,
                lorenz_jac!,
            )
            @test tr(constant_term.(jac_user)) == -(1 + σ + β)
            @test jac_user == jac_auto
        end
    end

    @testset "Test `classicalGS!`" begin
        dof = 3
        jt = rand(dof, dof)
        QH = Array{eltype(jt)}(undef, dof, dof)
        RH = Array{eltype(jt)}(undef, dof, dof)
        aⱼ = Array{eltype(jt)}(undef, dof)
        qᵢ = similar(aⱼ)
        vⱼ = similar(aⱼ)
        TaylorIntegration.classicalGS!(jt, QH, RH, aⱼ, qᵢ, vⱼ)
        @test norm(jt - QH * RH, Inf) < 1e-14
        for i = 1:dof
            for j = i:dof
                if j == i
                    @test isapprox(dot(QH[:, i], QH[:, j]), one(eltype(jt)))
                else
                    @test abs(dot(QH[:, i], QH[:, j])) < 1E-10
                end
            end
        end
        @test istriu(RH) #is RH an upper triangular matrix?
        @test prod(diag(RH) .> 0.0) #are the diagonal elements of RH positive?
    end

    @testset "Test Lyapunov spectrum integrator: linear equation" begin
        @taylorize function linear!(dx, x, a, t)
            dx[1] = a * x[1]
            nothing
        end
        function linear_jac!(jac, x, a, t)
            jac[1, 1] = a + zero(x[1])
            nothing
        end

        variables!("δ", order = 1, numvars = 1, nowarn = true)
        q0 = [1.0]
        a = 0.5
        trange = 1.0:0.125:2.0

        # Several output times per step, including the end of the first step
        for jac in (nothing, linear_jac!), ts in (trange, reverse(collect(trange)))
            sol = lyap_taylorinteg(
                linear!, q0, ts, _order, _abstol, a, jac; maxstepsize = 0.5,
            )
            @test sol.t == ts
            @test sol.x[:, 1] ≈ exp.(a .* (ts .- first(ts)))
            @test iszero(sol.λ[1, 1])
            @test sol.λ[2:end, 1] ≈ fill(a, length(ts) - 1)
        end

        sol = lyap_taylorinteg(linear!, q0, [1.0], _order, _abstol, a)
        @test sol.t == [1.0]
        @test sol.x[1, :] == q0
        @test sol.λ == zeros(1, 1)

        # A prescribed time at the end of the last accepted step is available
        # even when the maximum number of steps is reached.
        ts = [1.0, 1.5, 1.5, 2.0, 2.0]
        sol = @test_logs (Warn, max_iters_reached()) lyap_taylorinteg(
            linear!, q0, ts, _order, _abstol, a; maxstepsize = 0.5, maxsteps = 1,
        )
        @test sol.λ[2:3, 1] ≈ [a, a]
        @test sol.x[2:3, 1] ≈ fill(exp(a / 2), 2)
        @test all(isnan, sol.λ[4:end, 1])
        @test all(isnan, sol.x[4:end, 1])

        cache = TaylorIntegration.init_cache_lyap(ts, q0, 8, _order, linear!, a)
        @test_throws ArgumentError TaylorIntegration.lyap_taylorinteg!(
            linear!, q0, 0.0, 1.0, _abstol, cache.rv, cache, a, linear_jac!,
        )
        @test ts == [1.0, 1.5, 1.5, 2.0, 2.0]
        sol = TaylorIntegration.lyap_taylorinteg!(
            linear!, q0, ts, _abstol, cache.rv, cache, a, nothing;
            maxstepsize = 0.5, copy_solution = Val(true),
        )
        @test sol.λ[2:end, 1] ≈ fill(a, 4)
        @test sol.x[2:end, 1] ≈ exp.(a .* (ts[2:end] .- 1))
        repeated = TaylorIntegration.lyap_taylorinteg!(
            linear!, 2q0, fill(2.0, 5), _abstol, cache.rv, cache, a, nothing,
        )
        @test repeated.λ == zeros(5, 1)
        @test repeated.x == fill(2.0, 5, 1)
        stopped = @test_logs (Warn, r"The step-size is zero") lyap_taylorinteg(
            linear!, q0, [1.0, 1.0, 2.0], _order, _abstol, a; maxstepsize = 0.0,
        )
        @test isequal(vec(stopped.x), [1.0, 1.0, NaN])
        @test isequal(vec(stopped.λ), [0.0, 0.0, NaN])
        @test sol.x[1, 1] == q0[1]
        @test sol.λ[end, 1] ≈ a

        @testset "Test `taylorstep!` for the Lyapunov spectrum" begin
            local TI = TaylorIntegration
            @test TI.AbstractLyapunovCache <: TI.AbstractVectorCache
            for times in (1.0, trange), parse_eqs in (false, true)
                cache = TI.init_cache_lyap(times, q0, 8, _order, linear!, a; parse_eqs)
                reference = TI.init_cache_lyap(times, q0, 8, _order, linear!, a; parse_eqs)
                @test cache isa TI.AbstractLyapunovCache
                @test cache.parse_eqs === Val(parse_eqs)
                (; t, x, dx, xaux, δx, dδx, jac, dvars, varsaux, rv) = cache
                # The previous positional method required initialized variations.
                cache.dvars[1] = one(t) * TaylorN(Taylor1{Float64}, 1, order = 1)
                # The Jacobian function, relative tolerance and step size bounds are optional.
                for opts in ((), (linear_jac!,), (linear_jac!, _reltol),
                             (linear_jac!, _reltol, 50.0), (linear_jac!, 0.0, 0.0, 0.5))
                    if isempty(opts)
                        expected = @inferred TI.taylorstep!(reference, linear!, _abstol, a)
                    else
                        expected = @inferred TI.taylorstep!(
                            reference, linear!, _abstol, a, Base.tail(opts)...; jacobianfunc! = first(opts),
                        )
                    end
                    @test_deprecated r"lyap_taylorstep!.*deprecated.*taylorstep!"s begin
                        δt = @inferred TI.lyap_taylorstep!(
                            cache.parse_eqs, linear!, t, x, dx, xaux, δx, dδx, jac, _abstol,
                            dvars, varsaux, a, rv, opts...,
                        )
                        @test δt == expected
                        @test x == reference.x
                        @test dx == reference.dx
                        @test jac == reference.jac
                    end
                    length(opts) == 3 && @test expected == 50.0
                    length(opts) == 4 && @test expected == 0.5
                end
                @test reference.x[2](0.5) ≈ exp(a * 0.5)
                @test TI.taylorstep!(reference, linear!, _abstol, a, 0.0, 0.0, 0.5) == 0.5
                if times isa AbstractVector
                    @test length(cache.q1) == length(q0)
                    @test all(isnan, cache.xv)
                    @test all(isnan, cache.λ)
                end
            end
        end

        # Reuse the cache with different initial conditions
        for times in ((1.0, 2.0), (trange,))
            cache = TaylorIntegration.init_cache_lyap(first(times), q0, 8, _order, linear!, a)
            (; parse_eqs, rv) = cache
            sol = @test_logs min_level = Logging.Warn TaylorIntegration.lyap_taylorinteg!(
                linear!, q0, times..., _abstol, rv, cache, a, linear_jac!;
                parse_eqs, maxstepsize = 0.5,
            )
            @test sol.x[end, 1] ≈ exp(a)
            @test sol.λ[end, 1] ≈ a

            # The initial matrix of the variational equations must be the identity
            sol = @test_logs (Warn, max_iters_reached()) TaylorIntegration.lyap_taylorinteg!(
                linear!, 2q0, times..., _abstol, rv, cache, a, linear_jac!;
                parse_eqs, maxsteps = 1, maxstepsize = 0.4,
            )
            @test sol.x[2, 1] ≈ 2exp(a * (sol.t[2] - sol.t[1]))
            @test sol.λ[2, 1] ≈ a
            if times == (trange,)
                @test all(isnan, sol.x[5:end, 1])
                @test all(isnan, sol.λ[5:end, 1])
            end
        end
    end

    @testset "Updating the coefficients of the Jacobian in-place" begin
        function diagonal!(dx, x, a, t)
            dx[1] = a * x[1]
            dx[2] = -a * x[2]
            nothing
        end
        function diagonal_jac!(jac, x, a, t)
            jac[1, 1][0] = a
            jac[2, 2][0] = -a
            nothing
        end
        function coupled!(dx, x, a, t)
            dx[1] = t * x[1] + a[0] * x[2]
            dx[2] = x[1]^2 / 2
            nothing
        end
        function coupled_jac!(jac, x, a, t)
            jac[1, 1][0] = t[0]
            jac[1, 1][1] = t[1]
            jac[1, 2] = a
            jac[2, 1] = x[1]
            nothing
        end

        for times in ((0.0, 1.0), (0.0:0.125:1.0,))
            local TI = TaylorIntegration
            sol = lyap_taylorinteg(
                diagonal!, ones(2), times..., _order, _abstol, 0.5, diagonal_jac!;
                maxstepsize = 0.5,
            )
            @test sol.λ[2:end, 1] ≈ fill(0.5, length(sol.t) - 1)
            @test sol.λ[2:end, 2] ≈ fill(-0.5, length(sol.t) - 1)

            # A previous Jacobian may contain entries from both params and x.
            q0 = ones(2)
            a = Taylor1(-1.0, _order)
            cache = TI.init_cache_lyap(first(times), q0, 100, _order, coupled!, a;
                                       parse_eqs = false)
            TI.lyap_taylorinteg!(coupled!, q0, times..., _abstol, cache.rv, cache, a,
                                 coupled_jac!)
            @test cache.jac[1, 1][1] == 1.0
            @test cache.jac[1, 2] === a
            @test cache.jac[2, 1] === cache.x[1]
            reused = TI.lyap_taylorinteg!(diagonal!, q0, times..., _abstol, cache.rv,
                                          cache, 0.5, diagonal_jac!; maxstepsize = 0.5)
            @test a == Taylor1(-1.0, _order)
            @test cache.jac[1, 1][1] == 0.0
            @test reused.x ≈ sol.x
            @test reused.λ ≈ sol.λ

            # The first-order variations retain the variables used to initialize them.
            variables!("δ", order = 1, numvars = 2, nowarn = true)
            for i in eachindex(cache.dvars)
                cache.dvars[i] = one(cache.x[1]) * TaylorN(Taylor1{Float64}, i, order = 1)
            end
            dvars = copy(cache.dvars)
            variables!("ξ", order = 1, numvars = 3, nowarn = true)
            auto = TI.lyap_taylorinteg!(diagonal!, q0, times..., _abstol, cache.rv,
                                        cache, 0.5, nothing; maxstepsize = 0.5)
            @test all(cache.dvars .=== dvars)
            @test auto.x ≈ sol.x
            @test auto.λ ≈ sol.λ
        end
    end

    @testset "Test Lyapunov spectrum integrator (t0, tmax): Lorenz system" begin
        q0 = [19.0, 20.0, 50.0] #the initial condition
        t0 = 0.0 #the initial time
        tmax = t0 + 20.0 #final time of integration
        dof = length(q0) # degrees of freedom
        Q0 = Matrix{Float64}(I, dof, dof) # dof x dof identity matrix
        x0 = vcat(q0, reshape(Q0, dof * dof)) # initial conditions: eqs of motion and variationals

        #Taylor1 variables for evaluation of eqs of motion
        t = Taylor1(_order)
        x = Taylor1.(x0, _order)
        dx = similar(x)

        #Calculate trace of Lorenz system Jacobian via TaylorSeries.jacobian:
        xi = variables!("δ", order = 1, numvars = length(q0), nowarn = true)
        q0TN = [q0[1] + xi[1], q0[2] + xi[2], q0[3] + xi[3]]
        dq0TN = similar(q0TN)
        lorenz!(dq0TN, q0TN, nothing, t0)
        jac_autodiff = TaylorSeries.jacobian(dq0TN) # Jacobian, computed via automatic differentiation
        lorenztr = tr(jac_autodiff) #trace of Lorenz system Jacobian matrix

        @test lorenztr == -(1 + σ + β)

        # Compute Jacobian using previously defined `lorenz_jac!` function
        jac = Matrix{Taylor1{eltype(q0)}}(undef, dof, dof)
        lorenz_jac!(jac, x, nothing, t)
        @test tr(constant_term.(jac)) == -(1 + σ + β)

        # Jacobian values should be equal
        @test constant_term.(jac) == jac_autodiff

        # Number of TaylorN variables should be equal to length of vector of initial conditions
        xi = variables!("δ", order = 1, numvars = length(q0) - 1, nowarn = true)
        @test_throws AssertionError lyap_taylorinteg(
            lorenz!,
            q0,
            t0,
            tmax,
            _order,
            _abstol;
            maxsteps = 2,
        )
        xi = variables!("δ", order = 1, numvars = length(q0), nowarn = true)

        #Test lyap_taylorinteg with autodiff-computed Jacobian, maxsteps=5
        sol = (@test_logs (Warn, max_iters_reached()) lyap_taylorinteg(
            lorenz!,
            q0,
            t0,
            tmax,
            _order,
            _abstol,
            nothing;
            maxsteps = 5,
        ))
        tv, xv, λv = sol.t, sol.x, sol.λ
        @test size(tv) == (6,)
        @test size(xv) == (6, 3)
        @test size(λv) == (6, 3)

        #Test lyap_taylorinteg with user-defined Jacobian, maxsteps=5
        sol2 = (@test_logs (Warn, max_iters_reached()) lyap_taylorinteg(
            lorenz!,
            q0,
            t0,
            tmax,
            _order,
            _abstol,
            nothing,
            lorenz_jac!;
            maxsteps = 5,
        ))
        tv2, xv2, λv2 = sol2.t, sol2.x, sol2.λ
        @test size(tv2) == (6,)
        @test size(xv2) == (6, 3)
        @test size(λv2) == (6, 3)
        @test tv == tv2
        @test xv == xv2
        @test λv == λv2

        #Test lyap_taylorinteg with autodiff-computed Jacobian, maxsteps=2000
        sol = (@test_logs min_level = Logging.Warn lyap_taylorinteg(
            lorenz!,
            q0,
            t0,
            tmax,
            _order,
            _abstol;
            maxsteps = 2000,
        ))
        tv, xv, λv = sol.t, sol.x, sol.λ
        @test xv[1, :] == q0
        @test tv[1] == t0
        @test size(xv) == size(λv)
        @test isapprox(sum(λv[1, :]), lorenztr) == false
        @test isapprox(sum(λv[end, :]), lorenztr)
        mytol = 1e-4
        @test isapprox(λv[end, 1], 1.47167, rtol = mytol, atol = mytol)
        @test isapprox(λv[end, 2], -0.00830, rtol = mytol, atol = mytol)
        @test isapprox(λv[end, 3], -22.46336, rtol = mytol, atol = mytol)
        # Check integration consistency (orbit should not depend on variational eqs)
        sol_ = taylorinteg(lorenz!, q0, t0, tmax, _order, _abstol; maxsteps = 2000)
        t_, x_ = sol_.t, sol_.x
        @test t_ == tv
        @test x_ == xv

        #RELTOL
        #Test lyap_taylorinteg with autodiff-computed Jacobian, maxsteps=2000
        solr = (@test_logs min_level = Logging.Warn lyap_taylorinteg(
            lorenz!,
            q0,
            t0,
            tmax,
            _order,
            _abstol;
            maxsteps = 2000,
            reltol = _reltol,
        ))
        tvr, xvr, λvr = solr.t, solr.x, solr.λ
        @test xvr[1, :] == q0
        @test tvr[1] == t0
        @test size(xvr) == size(λvr)
        @test isapprox(sum(λvr[1, :]), lorenztr) == false
        @test isapprox(sum(λvr[end, :]), lorenztr)
        mytol = 1e-4
        @test isapprox(λvr[end, 1], 1.47167, rtol = mytol, atol = mytol)
        @test isapprox(λvr[end, 2], -0.00830, rtol = mytol, atol = mytol)
        @test isapprox(λvr[end, 3], -22.46336, rtol = mytol, atol = mytol)
        # Check integration consistency (orbit should not depend on variational eqs)
        sol_r = taylorinteg(lorenz!, q0, t0, tmax, _order, _abstol; maxsteps = 2000, reltol = _reltol)
        t_r, x_r = sol_r.t, sol_r.x
        @test t_r == tvr
        @test x_r == xvr

        @test isapprox(λv[end, :], λvr[end, :], rtol = mytol, atol = mytol)


        # test backward integration
        solb = (@test_logs (Warn, max_iters_reached()) lyap_taylorinteg(
            lorenz!,
            q0,
            t0,
            -tmax,
            _order,
            _abstol;
            maxsteps = 2000,
        ))
        tvb, xvb, λvb = solb.t, solb.x, solb.λ
        @test isapprox(sum(λvb[1, :]), lorenztr) == false
        @test isapprox(sum(λvb[end, :]), lorenztr)


        solb = (@test_logs (Warn, max_iters_reached()) lyap_taylorinteg(
            lorenz!,
            q0,
            t0,
            -tmax,
            _order,
            _abstol;
            maxsteps = 2000,
        ))
        tvb, xvb, λvb = solb.t, solb.x, solb.λ
        @test isapprox(sum(λvb[1, :]), lorenztr) == false
        @test isapprox(sum(λvb[end, :]), lorenztr)



        #Test lyap_taylorinteg with user-defined Jacobian, maxsteps=2000
        sol2 = (@test_logs min_level = Logging.Warn lyap_taylorinteg(
            lorenz!,
            q0,
            t0,
            tmax,
            _order,
            _abstol,
            nothing,
            lorenz_jac!;
            maxsteps = 2000,
        ))
        tv2, xv2, λv2 = sol2.t, sol2.x, sol2.λ
        @test xv2[1, :] == q0
        @test tv2[1] == t0
        @test size(xv2) == size(λv2)
        @test tv == tv2
        @test xv == xv2
        @test λv == λv2
        @test isapprox(sum(λv2[1, :]), lorenztr) == false
        @test isapprox(sum(λv2[end, :]), lorenztr)
        mytol = 1e-4
        @test isapprox(λv2[end, 1], 1.47167, rtol = mytol, atol = mytol)
        @test isapprox(λv2[end, 2], -0.00830, rtol = mytol, atol = mytol)
        @test isapprox(λv2[end, 3], -22.46336, rtol = mytol, atol = mytol)
        # Check integration consistency (orbit should not depend on variational eqs)
        @test t_ == tv2
        @test x_ == xv2
        # test backward integration
        sol2b = (@test_logs (Warn, max_iters_reached()) lyap_taylorinteg(
            lorenz!,
            q0,
            t0,
            -tmax,
            _order,
            _abstol,
            nothing,
            lorenz_jac!;
            maxsteps = 2000,
        ))
        tv2b, xv2b, λv2b = sol2b.t, sol2b.x, sol2b.λ
        @test isapprox(sum(λv2b[1, :]), lorenztr) == false
        @test isapprox(sum(λv2b[end, :]), lorenztr)
    end

    @testset "Test Lyapunov spectrum integrator (trange): Lorenz system" begin
        q0 = [19.0, 20.0, 50.0] #the initial condition
        t0 = 0.0 #the initial time
        tmax = t0 + 20.0 #final time of integration

        #Calculate trace of Lorenz system Jacobian via TaylorSeries.jacobian:
        xi = variables!("δ", order = 1, numvars = length(q0), nowarn = true)
        q0TN = q0 + xi
        dq0TN = similar(q0TN)
        lorenz!(dq0TN, q0TN, nothing, t0)
        lorenztr = tr(TaylorSeries.jacobian(dq0TN)) #trace of Lorenz system Jacobian matrix
        @test lorenztr == -(1 + σ + β)

        trange = t0:1.0:tmax
        solw = (@test_logs (Warn, max_iters_reached()) lyap_taylorinteg(
            lorenz!,
            q0,
            trange,
            _order,
            _abstol;
            maxsteps = 5,
        ))
        xw, λw = solw.x, solw.λ
        @test trange == solw.t
        @test xw[1, :] == q0
        @test size(xw) == (length(trange), 3)
        @test λw[1, :] == zeros(3)
        @test size(λw) == size(xw)
        @test all(isnan.(xw[2:end, :]))
        @test all(isnan.(λw[2:end, :]))
        solw2 = (@test_logs (Warn, max_iters_reached()) lyap_taylorinteg(
            lorenz!,
            q0,
            vec(trange),
            _order,
            _abstol;
            maxsteps = 5,
        ))
        xw2, λw2 = solw2.x, solw2.λ
        @test trange == solw2.t
        @test xw[1, :] == xw2[1, :]
        @test all(isnan.(xw2[2:end, :]))
        @test λw2[1, :] == zeros(3)
        @test all(isnan.(λw2[2:end, :]))
        @test size(xw2) == (length(trange), 3)
        @test size(λw2) == size(xw2)
        solw_ = (@test_logs (Warn, max_iters_reached()) lyap_taylorinteg(
            lorenz!,
            q0,
            trange,
            _order,
            _abstol,
            nothing,
            lorenz_jac!;
            maxsteps = 5,
        ))
        xw_, λw_ = solw_.x, solw_.λ
        @test trange == solw_.t
        @test xw_[1, :] == q0
        @test all(isnan.(xw_[2:end, :]))
        @test size(xw_) == (length(trange), 3)
        @test size(λw_) == size(xw_)
        @test λw_[1, :] == zeros(3)
        @test all(isnan.(λw_[2:end, :]))
        solw2_ = (@test_logs (Warn, max_iters_reached()) lyap_taylorinteg(
            lorenz!,
            q0,
            vec(trange),
            _order,
            _abstol,
            nothing,
            lorenz_jac!;
            maxsteps = 5,
        ))
        xw2_, λw2_ = solw2_.x, solw2_.λ
        @test vec(trange) == solw2_.t
        @test xw_[1, :] == xw2_[1, :]
        @test all(isnan.(xw2_[2:end, :]))
        @test λw2_[1, :] == zeros(3)
        @test all(isnan.(λw2_[2:end, :]))
        @test size(xw2_) == (length(trange), 3)
        @test size(λw2_) == size(xw2_)

        solw = (@test_logs min_level = Logging.Warn lyap_taylorinteg(
            lorenz!,
            q0,
            trange,
            _order,
            _abstol;
            maxsteps = 2000,
        ))
        xw, λw = solw.x, solw.λ
        @test trange == solw.t
        @test xw[1, :] == q0
        @test size(xw) == (length(trange), length(q0))
        @test size(λw) == (length(trange), length(q0))
        @test isapprox(sum(λw[1, :]), lorenztr) == false
        @test isapprox(sum(λw[end, :]), lorenztr)
        solz = (@test_logs min_level = Logging.Warn lyap_taylorinteg(
            lorenz!,
            q0,
            trange[1],
            trange[end],
            _order,
            _abstol;
            maxsteps = 2000,
        ))
        tz, xz, λz = solz.t, solz.x, solz.λ
        @test λw[end, :] == λz[end, :]
        @test xw[end, :] == xz[end, :]
        @test tz[end] == trange[end]
        mytol = 1e-4
        @test isapprox(λw[end, 1], 1.47167, rtol = mytol, atol = mytol)
        @test isapprox(λw[end, 2], -0.00831, rtol = mytol, atol = mytol)
        @test isapprox(λw[end, 3], -22.46336, rtol = mytol, atol = mytol)
        solw_ = (@test_logs min_level = Logging.Warn lyap_taylorinteg(
            lorenz!,
            q0,
            trange,
            _order,
            _abstol,
            nothing,
            lorenz_jac!;
            maxsteps = 2000,
        ))
        xw_, λw_ = solw_.x, solw_.λ
        @test xw == xw_
        @test λw == λw_
        solz_ = (@test_logs min_level = Logging.Warn lyap_taylorinteg(
            lorenz!,
            q0,
            trange[1],
            trange[end],
            _order,
            _abstol,
            nothing,
            lorenz_jac!;
            maxsteps = 2000,
        ))
        tz_, xz_, λz_ = solz_.t, solz_.x, solz_.λ
        @test λw_[end, :] == λz_[end, :]
        @test xw_[end, :] == xz_[end, :]
        @test tz_[end] == trange[end]

        solw2 = (@test_logs min_level = Logging.Warn lyap_taylorinteg(
            lorenz!,
            q0,
            vec(trange),
            _order,
            _abstol;
            maxsteps = 2000,
        ))
        xw2, λw2 = solw2.x, solw2.λ
        @test vec(trange) == solw2.t
        @test xw2 == xw
        @test λw2 == λw
        @test xw2[1, :] == q0
        @test size(xw) == (length(trange), length(q0))
        @test isapprox(sum(λw2[1, :]), lorenztr) == false
        @test isapprox(sum(λw2[end, :]), lorenztr)
        solz2 = (@test_logs min_level = Logging.Warn lyap_taylorinteg(
            lorenz!,
            q0,
            trange[1],
            trange[end],
            _order,
            _abstol;
            maxsteps = 2000,
        ))
        tz2, xz2, λz2 = solz2.t, solz2.x, solz2.λ
        @test λw2[end, :] == λz2[end, :]
        @test xw2[end, :] == xz2[end, :]
        @test tz2[end] == trange[end]
        mytol = 1e-4
        @test isapprox(λw2[end, 1], 1.47167, rtol = mytol, atol = mytol)
        @test isapprox(λw2[end, 2], -0.00831, rtol = mytol, atol = mytol)
        @test isapprox(λw2[end, 3], -22.46336, rtol = mytol, atol = mytol)
        solw2_ = (@test_logs min_level = Logging.Warn lyap_taylorinteg(
            lorenz!,
            q0,
            vec(trange),
            _order,
            _abstol,
            nothing,
            lorenz_jac!;
            maxsteps = 2000,
        ))
        xw2_, λw2_ = solw2_.x, solw2_.λ
        @test xw2 == xw2_
        @test λw2 == λw2_
        solz2_ = (@test_logs min_level = Logging.Warn lyap_taylorinteg(
            lorenz!,
            q0,
            trange[1],
            trange[end],
            _order,
            _abstol,
            nothing,
            lorenz_jac!;
            maxsteps = 2000,
        ))
        tz2_, xz2_, λz2_ = solz2_.t, solz2_.x, solz2_.λ
        @test λw2_[end, :] == λz2_[end, :]
        @test xw2_[end, :] == xz2_[end, :]
        @test tz2_[end] == trange[end]

        # Check integration consistency (orbit should not depend on variational eqs)
        sol_ = taylorinteg(lorenz!, q0, vec(trange), _order, _abstol; maxsteps = 2000)
        x_ = sol_.x
        @test x_ == xw2

    end

end

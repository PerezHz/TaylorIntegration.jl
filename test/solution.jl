# This file is part of the TaylorIntegration.jl package; MIT licensed

using TaylorIntegration
using TaylorSeries
using Test
using Logging
using JLD2
import Logging: Warn

@testset "Testing `solution.jl`" begin
    tv = [1.0, 2]
    xv = rand(2, 2)
    psol = Taylor1.(rand(2, 1), 2)
    nsteps = 2
    sol2 = TaylorIntegration.build_solution(tv, xv, psol, nsteps)
    @test sol2 isa TaylorSolution{Float64,Float64,2}
    @test string(sol2) == "tspan: (1.0, 2.0), x: 2 Float64 variables"
    sol1 =
        TaylorIntegration.build_solution(tv, Vector(xv[1, :]), Vector(psol[1, :]), nsteps)
    @test sol1 isa TaylorSolution{Float64,Float64,1}
    @test string(sol1) == "tspan: (1.0, 2.0), x: 1 Float64 variable"
    @test firsttime(sol1) == first(sol1.t)
    @test lasttime(sol1) == last(sol1.t)
    sol_big = TaylorSolution(BigFloat[0], BigFloat[1])
    @test zero(typeof(sol_big)).x == BigFloat[0]
    @test firsttime(sol_big) == BigFloat(0)
    @test lasttime(sol_big) == BigFloat(0)

    ξ = variables!("ξ", numvars = 2, order = 2, nowarn = true)
    dense = TaylorIntegration.DenseOutput()
    p_scalar = Vector{Taylor1{TaylorN{Float64}}}(undef, 1)
    x_scalar = Taylor1(1.0 + ξ[1], 3)
    TaylorIntegration.set_psol!(dense, p_scalar, 1, x_scalar)
    x_scalar[0][0] = 10.0
    @test p_scalar[1][0][0] == 1.0
    TaylorIntegration.set_psol!(dense, p_scalar, 1, x_scalar)
    @test p_scalar[1] == x_scalar
    stored_scalar = p_scalar[1]
    x_scalar_next = Taylor1(3.0 + ξ[2], 3)
    TaylorIntegration.set_psol!(dense, p_scalar, 1, x_scalar_next)
    @test p_scalar[1] == x_scalar_next
    @test p_scalar[1] === stored_scalar

    p_vector = Matrix{Taylor1{TaylorN{Float64}}}(undef, 2, 1)
    x_vector = [Taylor1(1.0 + ξ[1], 3), Taylor1(2.0 + ξ[2], 3)]
    TaylorIntegration.set_psol!(dense, p_vector, 1, x_vector)
    x_vector[1][0][0] = 20.0
    @test p_vector[1, 1][0][0] == 1.0
    TaylorIntegration.set_psol!(dense, p_vector, 1, x_vector)
    @test p_vector[:, 1] == x_vector
    stored_vector = p_vector[:, 1]
    x_vector_next = [Taylor1(4.0 + ξ[1], 3), Taylor1(5.0 + ξ[2], 3)]
    TaylorIntegration.set_psol!(dense, p_vector, 1, x_vector_next)
    @test p_vector[:, 1] == x_vector_next
    @test all(p_vector[:, 1] .=== stored_vector)

    @taylorize function dense_cache_harmonic!(dx, x, p, t)
        dx[1] = x[2]
        dx[2] = -x[1]
        return nothing
    end
    q_cache = [1.0 + ξ[1], 0.0 + ξ[2]]
    cache = TaylorIntegration.init_cache(
        Val(true),
        0.0,
        q_cache,
        100,
        12,
        dense_cache_harmonic!,
        nothing,
    )
    # VectorCache can be constructed with or without the nine type parameters.
    args = (cache.tv, cache.xv, cache.psol, cache.xaux, cache.t, cache.x, cache.dx,
            cache.rv, cache.parse_eqs)
    C = TaylorIntegration.VectorCache{typeof.(args)...}
    @test typeof(cache) === C
    typed_cache = @inferred C(cache.tv, zeros(size(cache.xv)), args[3:end]...)
    @test typeof(typed_cache) === C
    @test typeof(typed_cache.x0) === typeof(q_cache)
    cache = @inferred TaylorIntegration.VectorCache(args...)
    @test typeof(cache) === C
    x0, _ = @inferred TaylorIntegration._working_state!(cache, dense, q_cache)
    @test x0 == q_cache
    @test x0[1] !== q_cache[1]
    sol_cache1 = TaylorIntegration.taylorinteg!(
        Val(true),
        dense_cache_harmonic!,
        q_cache,
        0.0,
        1.0,
        1e-18,
        cache,
        nothing;
        maxsteps=100,
    )
    @test x0 == sol_cache1.x[end, :]
    stored_cache_p = cache.psol[1, 1]
    sol_cache1_p = sol_cache1.p[1, 1]
    sol_cache1_p_snapshot = TaylorIntegration._stored_value(sol_cache1_p)
    q_cache_next = [2.0 + ξ[1], 0.0 + ξ[2]]
    sol_cache2 = TaylorIntegration.taylorinteg!(
        Val(true),
        dense_cache_harmonic!,
        q_cache_next,
        0.0,
        1.0,
        1e-18,
        cache,
        nothing;
        maxsteps=100,
    )
    @test x0 == sol_cache2.x[end, :]
    @test sol_cache1.x[1, :] == q_cache
    @test cache.psol[1, 1] === stored_cache_p
    @test sol_cache1.p[1, 1] == sol_cache1_p_snapshot
    @test sol_cache1.p[1, 1] !== cache.psol[1, 1]
    @test sol_cache2.p[1, 1] !== sol_cache1.p[1, 1]
    @test sol_cache2.p[1, 1] != sol_cache1_p_snapshot

    xv_store = Matrix{TaylorN{Float64}}(undef, 2, 1)
    x_state = [1.0 + ξ[1], 2.0 + ξ[2]]
    TaylorIntegration._store_state!(xv_store, 1, x_state)
    x_state[1][0] = 30.0
    @test xv_store[1, 1][0] == 1.0
    TaylorIntegration._store_state!(xv_store, 1, x_state)
    @test xv_store[:, 1] == x_state

    xt1 = Taylor1.([1.0, 2.0], 2)
    sol_t1 = TaylorIntegration.build_solution(tv, xt1)
    @test sol_t1.x == xt1
    @test isnothing(sol_t1.p)
    sol_t1_view = TaylorIntegration.build_solution(
        [1.0, 2.0, 3.0],
        Taylor1.([1.0, 2.0, 3.0], 2),
        nothing,
        2,
    )
    @test sol_t1_view.x == xt1
    @test isnothing(sol_t1_view.p)
    xt1_matrix = [
        Taylor1(1.0, 2) Taylor1(2.0, 2)
        Taylor1(3.0, 2) Taylor1(4.0, 2)
    ]
    sol_t1_matrix = TaylorIntegration.build_solution(tv, xt1_matrix)
    @test sol_t1_matrix.x == transpose(xt1_matrix)
    @test isnothing(sol_t1_matrix.p)

    tv = 0.1:0.1:1.1
    xv = rand(2, length(tv))
    sol = TaylorIntegration.build_solution(tv, xv, Taylor1.(xv, 2), 9)
    t1 = 0.35 + Taylor1(variables()[1], 2)
    ind, δt = TaylorIntegration.timeindex(sol, t1)
    @test ind == 3
    @test δt == t1 - sol.t[ind]
    sol_bad_time = TaylorSolution(
        [0.0, 1.0, 2.0],
        [0.0, 1.0, 2.0],
        Taylor1.([0.0, 1.0], 1),
    )
    sol_bad_time.t[2] = -1.0
    @test_throws ArgumentError TaylorIntegration.timeindex(sol_bad_time, 0.5)

    tv = collect((0:0.25:2) * pi)
    xv = Matrix(hcat(sin.(tv), cos.(tv))')
    psolv = Matrix(hcat(sin.(tv .+ Taylor1(25)), cos.(tv .+ Taylor1(25)))')
    sol = TaylorIntegration.build_solution(tv, xv, psolv, length(tv) - 2)
    @test sol(sol.t[1]) == sol.x[1, :]
    @test norm(sol(sol.t[end]) - sol.x[end, :], Inf) < 1e-14

    soldense = TaylorSolution(collect(sol.t), collect(sol.p))
    soldense_copy = TaylorSolution(copy(soldense.t), copy(soldense.x), copy(soldense.p))
    @test soldense isa TaylorIntegration.DensePropagation2{Float64,Float64}
    @test maximum(abs.(soldense.x .- sol.x)) < 2e-16
    @test soldense_copy == soldense
    @test hash(soldense_copy) == hash(soldense)
    @test TaylorSeries.order(soldense) == TaylorSeries.order(first(sol.p))
    @test iszero(zero(typeof(soldense)))
    @test convert(BigFloat, soldense).t == BigFloat.(soldense.t)
    @test convert(BigFloat, soldense).p[1] isa Taylor1{BigFloat}
    @test firsttime(soldense) == first(soldense.t)
    @test lasttime(soldense) == last(soldense.t)

    empty_p = Taylor1{Float64}[]
    @test (@inferred TaylorSolution([0.0], empty_p)).x == [0.0]
    sol_empty = TaylorSolution([0.0], [1.0], empty_p)
    @test sol_empty.x == [1.0]
    ind_empty, δt_empty = TaylorIntegration.timeindex(sol_empty, 0.0)
    @test ind_empty == 1
    @test δt_empty == 0.0
    @test sol_empty(0.0) == 1.0

    empty_matrix_p = Matrix{Taylor1{Float64}}(undef, 0, 2)
    @test (@inferred TaylorSolution([0.0], empty_matrix_p)).x == zeros(1, 2)
    sol_empty_matrix = TaylorSolution([0.0], [1.0 2.0], empty_matrix_p)
    @test sol_empty_matrix.x == [1.0 2.0]
    @test sol_empty_matrix(0.0) == [1.0, 2.0]

    p_mismatched_endpoints = [
        Taylor1([1.0, 10.0], 1),
        Taylor1([2.0, 20.0], 1),
    ]
    @test TaylorSolution([0.0, 1.0, 2.0], p_mismatched_endpoints).x == [1.0, 2.0, 22.0]
    @test TaylorSolution([0.0, 1.0, 2.0], p_mismatched_endpoints) isa
          TaylorIntegration.DensePropagation1{Float64,Float64}
    @test_throws ArgumentError TaylorSolution([0.0, 1.0], p_mismatched_endpoints)
    @test (@inferred TaylorSolution([0.0, 1.0], p_mismatched_endpoints, nothing)).x ==
          p_mismatched_endpoints

    p_matrix_mismatched_endpoints = [
        Taylor1([1.0, 10.0], 1) Taylor1([4.0, 40.0], 1)
        Taylor1([2.0, 20.0], 1) Taylor1([5.0, 50.0], 1)
    ]
    @test TaylorSolution([0.0, 1.0, 2.0], p_matrix_mismatched_endpoints).x ==
          [1.0 4.0; 2.0 5.0; 22.0 55.0]

    solrev = reverse(soldense)
    @test solrev.t == reverse(soldense.t)
    @test firsttime(solrev) == lasttime(soldense)
    @test lasttime(solrev) == firsttime(soldense)
    @test norm(solrev(solrev.t[end]) - soldense(soldense.t[1]), Inf) < 1e-14

    solflip = flipsign(soldense)
    @test solflip.t == 2 * first(soldense.t) .- soldense.t
    @test solflip.p == soldense.p(-Taylor1(TaylorSeries.order(soldense)))
    soldense_shifted = TaylorSolution(collect(soldense.t) .- 3, collect(soldense.p))
    solflip_shifted = flipsign(soldense_shifted)
    @test solflip_shifted.t == 2 * first(soldense_shifted.t) .- soldense_shifted.t
    @test issorted(solflip_shifted.t) || issorted(solflip_shifted.t, rev = true)

    jld2_path = tempname() * ".jld2"
    jldsave(jld2_path; soldense)
    solfile = JLD2.load(jld2_path, "soldense")
    rm(jld2_path)
    @test solfile == soldense

    jld2_path = tempname() * ".jld2"
    jldsave(jld2_path; sol)
    solfile = JLD2.load(jld2_path, "sol")
    rm(jld2_path)
    @test solfile == soldense
    @test solfile.t isa Vector
    @test solfile.p isa Array

    dq = TaylorSeries.variables!("dq", order = 2, numvars = 2, nowarn = true)
    pN = soldense.p .* Taylor1(one(dq[1]), TaylorSeries.order(soldense))
    solN = TaylorSolution(soldense.t, pN)
    jld2_path = tempname() * ".jld2"
    jldsave(jld2_path; solN)
    solNfile = JLD2.load(jld2_path, "solN")
    rm(jld2_path)
    @test solNfile == solN

    solN_view = TaylorIntegration.build_solution(
        collect(solN.t),
        permutedims(solN.x),
        permutedims(solN.p),
        length(solN.t),
    )
    jld2_path = tempname() * ".jld2"
    jldsave(jld2_path; solN_view)
    solNfile = JLD2.load(jld2_path, "solN_view")
    rm(jld2_path)
    @test solNfile == solN
    @test solNfile.t isa Vector
    @test solNfile.p isa Array

    @taylorize function dense_cache_kepler!(dx, x, p, t)
        r_p3d2 = (x[1]^2 + x[2]^2)^1.5

        dx[1] = x[3]
        dx[2] = x[4]
        dx[3] = -x[1] / r_p3d2
        dx[4] = -x[2] / r_p3d2

        return nothing
    end
    varorder = 2
    dq = variables!("xi", numvars = 4, order = varorder, nowarn = true)
    q01 = [0.2, 0.0, 0.0, 3.0] .+ dq
    q02 = [0.2, 0.0, 0.0, -3.0] .+ dq
    kepler_cache = TaylorIntegration.init_cache(
        Val(true),
        0.0,
        q01,
        200,
        20,
        dense_cache_kepler!,
        nothing,
    )
    sol_kepler1 = TaylorIntegration.taylorinteg!(
        Val(true),
        dense_cache_kepler!,
        q01,
        0.0,
        1.0,
        1e-18,
        kepler_cache,
        nothing;
        maxsteps=200,
        copy_solution=Val(true),
    )
    sol_kepler1_x_snapshot = map(TaylorIntegration._stored_value, sol_kepler1.x)
    sol_kepler1_p_snapshot = map(TaylorIntegration._stored_value, sol_kepler1.p)
    stored_kepler_cache_p = kepler_cache.psol[1, 1]
    sol_kepler2 = TaylorIntegration.taylorinteg!(
        Val(true),
        dense_cache_kepler!,
        q02,
        0.0,
        1.0,
        1e-18,
        kepler_cache,
        nothing;
        maxsteps=200,
        copy_solution=Val(true),
    )
    @test kepler_cache.psol[1, 1] === stored_kepler_cache_p
    @test sol_kepler1.x == sol_kepler1_x_snapshot
    @test sol_kepler1.p == sol_kepler1_p_snapshot
    @test sol_kepler1.p[1, 1] !== kepler_cache.psol[1, 1]
    @test sol_kepler2.x != sol_kepler1_x_snapshot
    @test sol_kepler2.p != sol_kepler1_p_snapshot
end

@testset "Scalar and vector `taylorstep!` with a named tuple" begin
    local TI = TaylorIntegration
    @taylorize step_scalar(x, p, t) = p * x
    @taylorize function step_vector!(dx, x, p, t)
        dx[1] = p * x[2]
        dx[2] = -x[1]
        return nothing
    end
    p = 2.0
    abstol = 1e-16
    for (f, q0) in ((step_scalar, 1.0), (step_vector!, [1.0, 0.5]))
        for parse_eqs in (false, true)
            cache = TI.init_cache(Val(false), 0.0, q0, 3, 12, f, p; parse_eqs)
            @test cache.parse_eqs === Val(parse_eqs)
            (; t, x, rv) = cache
            if q0 isa Number
                step = (; t, x, rv, parse_eqs = cache.parse_eqs)
            else
                (; dx, xaux) = cache
                step = (; t, x, dx, xaux, rv, parse_eqs = cache.parse_eqs)
            end
            reference = TI.init_cache(TI.NonDenseOutput(), 0.0, q0, 3, 12, f, p; parse_eqs)
            # The relative tolerance and both step size bounds are optional.
            for opts in ((), (1e-10,), (1e-10, 0.5), (1e-10, 0.0, 0.001))
                expected = TI.taylorstep!(reference, f, abstol, p, opts...)
                @test (@inferred TI.taylorstep!(step, f, abstol, p, opts...)) == expected
                @test x == reference.x
                if q0 isa Vector
                    @test dx == reference.dx
                end
            end
        end
    end
end

@testset "Scalar and vector output at integration steps and prescribed times" begin
    local TI = TaylorIntegration
    f(x, p, t) = 2t
    function f!(dx, x, p, t)
        dx[1] = f(x[1], p, t)
        return nothing
    end

    # The two forms of init_cache accept the same initial time.
    for (rhs, q0) in ((f, 1.0), (f!, [1.0]))
        cache = TI.init_cache(Val(false), 0.0im, q0, 3, 6, rhs)
        reference = TI.init_cache(TI.NonDenseOutput(), 0.0im, q0, 3, 6, rhs)
        @test cache.t == reference.t
    end

    # Two steps with several samples inside each step and one at their common endpoint.
    for trange in (0.0:0.125:1.0, 1.0:-0.125:0.0)
        t0, tmax = first(trange), last(trange)
        x0 = t0^2
        opts = (maxsteps = 3, maxstepsize = 0.5)
        scalar = taylorinteg(f, x0, t0, tmax, 6, 1e-16; opts...)
        vector = taylorinteg(f!, [x0], t0, tmax, 6, 1e-16; opts...)
        @test scalar.t == vector.t == trange[1:4:end]
        @test scalar.x == vector.x[:, 1] == scalar.t .^ 2
        @test scalar.p == vector.p[:, 1]

        for (rhs, q0, reference) in ((f, x0, scalar), (f!, [x0], vector))
            for (dense, output) in ((true, TI.DenseOutput()), (false, TI.NonDenseOutput()))
                cache = TI.init_cache(output, t0, q0, opts.maxsteps, 6, rhs)
                step = @inferred taylorinteg!(
                    output, rhs, q0, t0, tmax, 1e-16, cache, nothing; opts...)
                @test step.t == reference.t
                @test step.x == reference.x
                @test step.p == (dense ? reference.p : nothing)
                @test step == taylorinteg!(
                    Val(dense), rhs, q0, t0, tmax, 1e-16, cache, nothing; opts...)
            end

            output = TI.TimeRangeOutput(trange)
            cache = TI.init_cache(output, q0, opts.maxsteps, 6, rhs)
            sampled = @inferred taylorinteg!(
                output, rhs, q0, t0, tmax, 1e-16, cache, nothing; opts...)
            cache = TI.init_cache(Val(false), trange, q0, opts.maxsteps, 6, rhs)
            sol = @inferred taylorinteg!(rhs, q0, trange, 1e-16, cache, nothing; opts...)
            @test sampled == sol
            sol2 = taylorinteg!(rhs, q0 .+ 1, trange, 1e-16, cache, nothing;
                opts..., copy_solution = Val(false))
            @test sol.t == sol2.t == trange
            @test sol.x == taylorinteg(rhs, q0, trange, 6, 1e-16; opts...).x
            @test vec(sol.x) == trange .^ 2
            @test vec(sol2.x) == trange .^ 2 .+ 1
            @test isnothing(sol.p)
            @test_throws DimensionMismatch taylorinteg!(
                rhs, q0, trange[1:end-1], 1e-16, cache, nothing; opts...)
        end
    end

    # Repeated times at the beginning and end of an integration step.
    g(dx, x, p, t) = (true, x[1])
    times = [0.0, 0.0, 0.5, 0.5, 1.0, 1.0]
    for trange in (times, reverse(times))
        t0 = first(trange)
        for (rhs, q0, event) in ((f, t0^2, nothing), (f!, [t0^2], nothing), (f!, [t0^2], g))
            sol = taylorinteg(rhs, q0, trange, 6, 1e-16; g = event, maxstepsize = 0.5)
            @test vec(sol.x) == trange .^ 2
            stopped = @test_logs (Warn, r"Maximum number of integration steps") taylorinteg(
                rhs, q0, trange, 6, 1e-16; g = event, maxsteps = 1, maxstepsize = 0.5)
            @test vec(stopped.x)[1:4] == trange[1:4] .^ 2
            @test all(isnan, vec(stopped.x)[5:6])
            initial = taylorinteg(rhs, q0, fill(t0, 3), 6, 1e-16; g = event)
            @test vec(initial.x) == fill(t0^2, 3)
        end
    end

    # A non-dense solve must not return the polynomials from an earlier run.
    cache = TI.init_cache(TI.DenseOutput(), 0.0, 0.0, 3, 6, f)
    args = (cache.tv, cache.xv, cache.psol, cache.t, cache.x, cache.rv, cache.parse_eqs)
    C = TI.ScalarCache{typeof.(args)...}
    @test typeof(@inferred TI.ScalarCache(args...)) === C
    @test typeof(@inferred C(args...)) === C
    dense = taylorinteg!(TI.DenseOutput(), f, 0.0, 0.0, 1.0, 1e-16, cache, nothing)
    sparse = taylorinteg!(TI.NonDenseOutput(), f, 1.0, 0.0, 1.0, 1e-16, cache, nothing)
    @test !isnothing(dense.p)
    @test isnothing(sparse.p)
    @test sparse.x == dense.x .+ 1
    cache = TI.init_cache(TI.NonDenseOutput(), 0.0, 0.0, 3, 6, f)
    @test_throws ArgumentError taylorinteg!(
        TI.DenseOutput(), f, 0.0, 0.0, 1.0, 1e-16, cache, nothing)

    # A cache initialized with trange must not overwrite the prescribed times.
    for (output, t0) in ((TI.DenseOutput(), 0.0), (Val(true), 0.125),
                        (TI.NonDenseOutput(), 0.0), (Val(false), 0.125))
        trange = [0.0, 0.5, 1.0]
        cache = TI.init_cache(TI.TimeRangeOutput(trange), 0.0, 8, 6, f)
        @test cache.tv === trange
        @test_throws ArgumentError taylorinteg!(
            output, f, 0.0, t0, 1.0, 1e-16, cache, nothing; maxstepsize = 0.25)
        @test trange == [0.0, 0.5, 1.0]
        sol = taylorinteg!(f, 0.0, trange, 1e-16, cache, nothing)
        @test sol.x == [0.0, 0.25, 1.0]
    end

    # The initial and final times in trange may be of different types.
    @testset "Mixed times in trange" for trange in (Real[0.0, 0.5, 1], Real[1.0, 0.5, 0])
        t0, tmax = first(trange), last(trange)
        opts = (reltol = 0.0, minstepsize = 0.0, maxstepsize = 0.25)
        for (rhs, q0) in ((f, t0^2), (f!, [t0^2]))
            cache = TI.init_cache(Val(false), trange, q0, 8, 6, rhs)
            sol = taylorinteg!(rhs, q0, trange, 1e-16, cache, nothing; opts...)
            @test sol.t == trange
            @test vec(sol.x) == trange .^ 2
            @test sol == taylorinteg!(TI.TimeRangeOutput(trange), rhs, q0,
                t0, tmax, 1e-16, cache, nothing; opts...)
        end
    end

    # The step size may have higher precision than the times in trange.
    @testset "Float64 initial conditions and Float32 times" begin
        unit_rate(x, p, t) = one(x)
        function unit_rate!(dx, x, p, t)
            for i in eachindex(x)
                dx[i] = one(x[i])
            end
            return nothing
        end
        for times in (Float32[0.1, 0.7], Float32[0.2, 0.8]), trange in (times, reverse(times))
            t0, tmax = first(trange), last(trange)
            for (rhs, q0) in ((unit_rate, 0.0), (unit_rate!, [0.0]))
                sol = taylorinteg(rhs, q0, trange, 6, 1f-8; parse_eqs = false)
                @test sol.t == trange
                @test vec(sol.x) == Float64.(trange) .- t0
                step = taylorinteg(rhs, q0, t0, tmax, 6, 1f-8; parse_eqs = false)
                @test step.t[end] === tmax
                @test step.x[end] == sol.x[end]
            end
        end

        # If integration stops early, unsaved values must be NaN even on cache reuse.
        trange = Float32[0.1, 0.125, 0.15, 0.5, 0.7]
        for (rhs, q0) in ((unit_rate, 0.0), (unit_rate!, [0.0, 1.0]))
            cache = TI.init_cache(Val(false), trange, q0, 8, 6, rhs)
            for (opts, msg, n) in (
                ((maxsteps = 1,), r"Maximum number of integration steps", 3),
                ((maxstepsize = 0f0,), r"The step-size is zero", 1),
                ((maxstepsize = eps(first(trange)) / 2,), r"The step-size is below", 1),
            )
                fresh = @test_logs (Warn, msg) taylorinteg(
                    rhs, q0 .+ 9, trange, 6, 1f-8; opts...)
                @test all(isfinite, fresh.x[1:n, :])
                @test all(isnan, fresh.x[n+1:end, :])
                for copy_solution in (Val(true), Val(false))
                    taylorinteg!(rhs, q0, trange, 1f-8, cache, nothing)
                    sol = @test_logs (Warn, msg) taylorinteg!(
                        rhs, q0 .+ 9, trange, 1f-8, cache, nothing; opts..., copy_solution)
                    @test isequal(sol.x, fresh.x)
                end
            end
        end
    end

    # Rounding the final time would change the integration interval.
    trange = Real[0.0, 1//10]
    cache = TI.init_cache(Val(false), trange, 0.0, 8, 6, f)
    @test_throws ArgumentError taylorinteg!(f, 0.0, trange, 1e-16, cache, nothing)

    # Mixed time types and integer initial conditions use the promoted type.
    for (rhs, q0) in ((f, 0), (f!, [0]), (f!, Real[0.0]))
        sol = taylorinteg(rhs, q0, 0, 1.0, 6, 1e-16)
        sampled = taylorinteg(rhs, q0, 0:1, 6, 1e-16)
        @test eltype(sol.x) == eltype(sampled.x) == Float64
        @test sol.x[end] == sampled.x[end] == 1.0
    end
end

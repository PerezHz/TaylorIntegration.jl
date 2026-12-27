# This file is part of the TaylorIntegration.jl package; MIT licensed

using TaylorIntegration
using Test

@testset "Deprecated Lyapunov solution builders" begin
    local TI = TaylorIntegration
    t = [0.0, 0.5, 1.0]
    x = [1.0 2.0 3.0; 4.0 5.0 6.0]
    λ = x .- 1
    for opts in ((), (2,))
        n = isempty(opts) ? length(t) : only(opts)
        @test_deprecated r"build_lyap_solution.*deprecated.*build_solution"s begin
            sol = @inferred TI.build_lyap_solution(t, x, λ, opts...)
            @test sol.t == t[1:n]
            @test sol.x == transpose(x[:, 1:n])
            @test sol.λ == transpose(λ[:, 1:n])
            @test Base.mightalias(sol.t, t)
            @test Base.mightalias(sol.x, x)
            @test Base.mightalias(sol.λ, λ)
        end
    end
end

@testset "Deprecated integration methods" begin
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
                args = (t, x)
                step = (; t, x, rv, parse_eqs = cache.parse_eqs)
            else
                (; dx, xaux) = cache
                args = (t, x, dx, xaux)
                step = (; t, x, dx, xaux, rv, parse_eqs = cache.parse_eqs)
            end
            reference = TI.init_cache(TI.NonDenseOutput(), 0.0, q0, 3, 12, f, p; parse_eqs)
            # The relative tolerance and both step size bounds are optional.
            for opts in ((), (1e-10,), (1e-10, 0.5), (1e-10, 0.0, 0.001))
                expected = TI.taylorstep!(reference, f, abstol, p, opts...)
                TI.update_cache!(cache, 0.0, q0)
                @test_deprecated r"taylorstep!.*deprecated.*taylorstep!\(.*rv, parse_eqs"s begin
                    δt = @inferred TI.taylorstep!(
                        cache.parse_eqs, f, args..., abstol, p, rv, opts...)
                    @test δt == expected
                    @test x == reference.x
                    if q0 isa Vector
                        @test cache.dx == reference.dx
                    end
                end
                @test (@inferred TI.taylorstep!(step, f, abstol, p, opts...)) == expected
            end
        end
    end

    for x in (Taylor1(1.0, 4), Taylor1.([1.0, 2.0], 4))
        dof = x isa Vector ? length(x) : 1
        psol = TI.init_psol(TI.DenseOutput(), 3, dof, x)
        @test_deprecated r"DenseOutput" begin
            storage = TI.init_psol(Val(true), 3, dof, x)
            @test typeof(storage) === typeof(psol)
            @test size(storage) == size(psol)
        end
        @test_deprecated r"NonDenseOutput" begin
            storage = TI.init_psol(Val(false), 3, dof, x)
            @test isnothing(storage)
        end
        @test_deprecated r"DenseOutput" begin
            TI.set_psol!(Val(true), psol, 1, x)
            @test (x isa Vector ? psol[:, 1] : psol[1]) == x
        end
        @test_deprecated r"NonDenseOutput" begin
            result = TI.set_psol!(Val(false), nothing, 1, x)
            @test isnothing(result)
        end
    end
    @test_deprecated r"NonDenseOutput" TI.set_psol!(Val(false))
    xv = zeros(2, 2)
    @test_deprecated r"_store_state!" begin
        TI._store_state_column!(xv, 2, [1.0, 2.0])
        @test xv == [0.0 1.0; 0.0 2.0]
    end
end

@testset "Positional event function" begin
    local TI = TaylorIntegration
    function f!(dx, x, p, t)
        dx[1] = one(x[1])
        return nothing
    end
    g(dx, x, p, t) = (true, (x[1] - something(p, 0.25))^2)
    q0 = [0.0]
    trange = [0.0, 0.5, 1.0]
    opts = (eventorder = 1, newtoniter = 5, nrabstol = 1e-14, maxsteps = 3)
    for times in ((0.0, 1.0), (trange,)), params in ((), (0.375,))
        sol = taylorinteg(f!, q0, times..., 6, 1e-16, params...; g, opts...)
        @test sol.tevents == [isempty(params) ? 0.25 : only(params)]
        @test_deprecated r"taylorinteg.*deprecated.*; g,"s begin
            @test taylorinteg(f!, g, q0, times..., 6, 1e-16, params...; opts...) == sol
        end
    end

    for output in (Val(false), TI.NonDenseOutput(), Val(true), TI.DenseOutput())
        cache = TI.init_cache(output, 0.0, q0, 3, 6, f!, 0.375)
        args = (q0, 0.0, 1.0, 1e-16, cache, 0.375)
        sol = @inferred taylorinteg!(output, f!, args...; g, opts...)
        @test_deprecated r"taylorinteg!.*deprecated.*; g,"s begin
            old = @inferred taylorinteg!(output, f!, g, args...; opts...)
            @test old == sol
        end
    end
    cache = TI.init_cache(Val(false), trange, q0, 3, 6, f!, 0.375)
    args = (q0, trange, 1e-16, cache, 0.375)
    sol = @inferred taylorinteg!(f!, args...; g, opts...)
    @test_deprecated r"taylorinteg!.*deprecated.*; g,"s begin
        old = @inferred taylorinteg!(f!, g, args...; opts..., copy_solution = Val(false))
        @test old.x == sol.x && old.tevents == sol.tevents
        @test Base.mightalias(old.x, cache.xv)
    end
end

@testset "Deprecated root-finding methods" begin
    local TI = TaylorIntegration
    t = Taylor1([1.0, 1.0], 4)
    x = [t - 0.25]
    dx = [one(t)]
    g = (true, x[1])
    @test_deprecated r"_stored_event_tuple" begin
        stored = TI._stored_event_tuple(g)
        @test stored == g
        @test stored[2] !== g[2]
    end

    tvS, xvS, gvS = zeros(2), zeros(1, 2), zeros(2)
    x_dx = vcat(x, dx)
    x_dx_val = zeros(2)
    g_dg = [zero(t), zero(t)]
    g_dg_val = zeros(2)
    for flag in (false, true)
        g_old = (flag, t - 1.25)
        @test_deprecated r"findroot!.*deprecated" begin
            n = TI.findroot!(
                t, x, dx, g_old, g, 0, tvS, xvS, gvS, 1.0, 1.0,
                x_dx, x_dx_val, g_dg, g_dg_val, 0.0, eps(), 10, 2,
            )
            @test n == (flag ? 3 : 2)
            @test tvS == [0.0, flag ? 0.25 : 0.0]
            if flag
                @test xvS[1, 2] == gvS[2] == 0.0
                @test x_dx_val == [0.0, 1.0]
            end
        end
    end
end

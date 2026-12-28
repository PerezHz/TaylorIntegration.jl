# This file is part of the TaylorIntegration.jl package; MIT licensed

using Test
include("problems.jl")

# Compare all coefficients, including the derivatives needed for event detection.
function check_coefficients(f::F, q, p, degree) where {F}
    args = TI.init_expansions(0.0, q, degree)
    ref = TI.init_expansions(0.0, q, degree)
    j = TI._allocate_jetcoeffs!(Val(f), args..., p)
    @test j isa TaylorizeIR.Jet
    tmp = copy(j.tmp)
    TI.jetcoeffs!(Val(f), args..., p, j)
    @test all(splat(===), zip(tmp, j.tmp))
    @test length(tmp) == length(j.tmp)
    if q isa AbstractVector
        TI.jetcoeffs!(f, ref..., similar(ref[2]), p)
        for i in eachindex(q)
            @test args[2][i].coeffs ≈ ref[2][i].coeffs
            @test args[3][i][0:degree-1] ≈ ref[3][i][0:degree-1]
        end
    else
        TI.jetcoeffs!(f, ref..., p)
        @test args[2].coeffs ≈ ref[2].coeffs
    end
    @test (@allocated TI.jetcoeffs!(Val(f), args..., p, j)) == 0
    return j
end

@testset "Taylor coefficients and solutions" begin
    for (label, _, f, q, p, tf) in problems()
        @testset "$label" begin
            check_coefficients(f, q, p, 28)
            cache = TI.init_cache(Val(false), 0.0, q, 1000, 28, f, p)
            @test cache.parse_eqs === Val(true)
            @test cache.rv isa TaylorizeIR.Jet
            sol = taylorinteg!(Val(false), f, q, 0.0, tf, 1e-18, cache, p)
            ref = taylorinteg(f, q, 0.0, tf, 28, 1e-18, p; parse_eqs = false, dense = false)
            @test sol.t ≈ ref.t
            @test sol.x ≈ ref.x
        end
    end
end

# A reduction with two invocations of the same helper in every iteration.
function coupling(x, i, n)
    a = zero(x[i])
    for k in 1:n
        k == i && continue
        a += sin(x[k] - x[i])
    end
    return a
end

TaylorizeIR.@taylorize function coupled!(dx, x, p, t)
    for i in eachindex(x)
        dx[i] = coupling(x, i, p) + coupling(x, i, length(x)) * cos(t)
    end
    return nothing
end

@testset "Scratch space for nested loops" begin
    q = [0.2, -0.7, -0.1, 0.9]
    j = check_coefficients(coupled!, q, 3, 20)
    @test all(j.tmp[i] !== j.tmp[k] for i in eachindex(j.tmp) for k in 1:i-1)
    cache = TI.init_cache(Val(false), 0.0, q, 100, 20, coupled!, 1)
    @test cache.parse_eqs === Val(true)
    n = length(cache.rv.tmp)
    for p in (4, 1, 2, 4)
        reverse!(q)
        sol = taylorinteg!(Val(false), coupled!, q, 0.0, 0.5, 1e-15, cache, p)
        ref = taylorinteg(coupled!, q, 0.0, 0.5, 20, 1e-15, p; parse_eqs = false)
        @test sol.t ≈ ref.t
        @test sol.x ≈ ref.x
    end
    @test length(cache.rv.tmp) > n
end

@testset "Nested calls and event detection" begin
    f, q, p = Derived.nested!, [0.6, 1.2, 0.1, -0.5], (2, 1:2)
    j = check_coefficients(f, q, p, 16)
    @test length(j.tmp) == 6  # sine, cosine and negation per pendulum
    g = Derived.pendulum_event
    for times in ((0.0, 10.0), (10.0, 0.0), (0.0:0.25:10.0,))
        sol = taylorinteg(f, q, times..., 20, 1e-16, p; g)
        ref = taylorinteg(f, q, times..., 20, 1e-16, p; g, parse_eqs = false)
        @test !isempty(sol.tevents)
        for field in (:t, :x, :p, :tevents, :xevents, :gresids)
            @test isequal(getproperty(sol, field), getproperty(ref, field))
        end
    end
end

TaylorizeIR.@taylorize function branches!(dx, x, p, t)
    s, c = sincos(x[1])
    dx[1] = constant_term(x[2]) > 0 ? exp(s) : log(one(c) + c)
    dx[2] = dx[1] + t
    return nothing
end

TaylorizeIR.@taylorize unsupported(x, p, t) = tan(x)
TaylorizeIR.@taylorize read_tail(x, p, t) = x[1] > 0 ? sin(x) : cos(x)
TaylorizeIR.@taylorize add_parameter(x, p, t) = x + p

@testset "Rules and unsupported operations" begin
    for v in (1.0, -1.0)
        check_coefficients(branches!, [0.3, v], nothing, 12)
    end
    t, x = TI.init_expansions(0.0, 0.1, 8)
    @test_throws ArgumentError TI._allocate_jetcoeffs!(Val(read_tail), t, x, nothing)
    @test_throws DimensionMismatch TI._allocate_jetcoeffs!(Val(add_parameter), t, x, Taylor1(2))
    @test_throws ArgumentError TI._allocate_jetcoeffs!(Val(unsupported), t, x, nothing)
    cache = @test_logs (:warn, r"Unable to use the parsed method") TI.init_cache(
        Val(false), 0.0, 0.1, 100, 8, unsupported)
    @test cache.parse_eqs === Val(false)
    sol = taylorinteg!(Val(false), unsupported, 0.1, 0.0, 0.2, 1e-12, cache, nothing)
    @test last(sol.x) ≈ asin(exp(0.2) * sin(0.1))
end


TaylorizeIR.@taylorize cube(x, p, t) = 1 + x^3
TaylorizeIR.@taylorize logarithm(x, p, t) = log(x)
TaylorizeIR.@taylorize reciprocal(x, p, t) = 1 / x
TaylorizeIR.@taylorize function mutate!(dx, x, p, t)
    x[1] = -x[1]
    dx[1] = x[1]
end
TaylorizeIR.@taylorize function constant!(dx, x, p, t)
    dx[1] = 1.0
    dx[2] = x[1]
end

@testset "Constant terms and output assignments" begin
    check_coefficients(cube, 0.0, nothing, 14)
    t, x = TI.init_expansions(0.0, 0.0, 8)
    for f in (logarithm, reciprocal)
        @test_throws DomainError TI._allocate_jetcoeffs!(Val(f), t, x, nothing)
    end
    t, x, dx = TI.init_expansions(0.0, [1.0, 2.0], 8)
    @test_throws ArgumentError TI._allocate_jetcoeffs!(Val(mutate!), t, x, dx, nothing)
    @test x[1][0] == 1.0
    j = TI._allocate_jetcoeffs!(Val(constant!), t, x, dx, nothing)
    TI.jetcoeffs!(Val(constant!), t, x, dx, nothing, j)
    @test x[1] == 1 + t
    @test x[2] == 2 + t + t^2 / 2
    @test dx[2] !== x[1]
    @test dx[2] == x[1]
end

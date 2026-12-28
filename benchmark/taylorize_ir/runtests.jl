# This file is part of the TaylorIntegration.jl package; MIT licensed

using Test
include("problems.jl")

# Compare all coefficients, including the derivatives needed for event detection.
function check_coefficients(f::F, q, p::P, degree) where {F,P}
    args = TI.init_expansions(0.0, q, degree)
    ref = TI.init_expansions(0.0, q, degree)
    j = TI._allocate_jetcoeffs!(Val(f), args..., p)
    @test j isa TaylorizeIR.Jet
    tmp = copy(j.tmp)
    arrays = copy(j.arrays)
    TI.jetcoeffs!(Val(f), args..., p, j)
    @test all(splat(===), zip(tmp, j.tmp))
    @test length(tmp) == length(j.tmp)
    @test all(splat(===), zip(arrays, j.arrays))
    @test length(arrays) == j.used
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

TaylorizeIR.@taylorize function slices!(dq, q, p, t)
    a = q[1:2]
    b = view(q, 3:4)
    v = similar(a, (2, 2))
    v .= a .+ t
    dq[1:2] .= v[:,1] .* b
    dq[3:4] .= sin.(a) .- b .^ 2
    return nothing
end

TaylorizeIR.@taylorize function reductions!(dq, q, p, t)
    a = q .+ t
    b = prod(a)
    c = sum(abs2, q)
    d = mapreduce(sin, +, q)
    e = reduce(*, q)
    dq .= (b .+ c .* q) .- (d .+ e)
    return nothing
end

TaylorizeIR.@taylorize function initialized!(dq, q, p, t)
    a = zeros(eltype(q), length(q))
    b = ones(eltype(q), length(q))
    c = fill(q[1], length(q))
    a .= sin.(q)
    b .+= c
    dq .= a .* b
    return nothing
end

TaylorizeIR.@taylorize function temporary!(dq, q, p, t)
    S = eltype(q)
    a = Matrix{S}(undef, p, 2)
    b = Array{S}(undef, (p, 2))
    for i in 1:p, l in 1:2
        a[i,l] = q[i] - q[l]
        b[i,l] = a[i,l] + t
    end
    for i in eachindex(q)
        c = Vector{S}(undef, p)
        for l in 1:p
            c[l] = b[l,1] + a[l,2] * q[i]
        end
        dq[i] = sum(c)
    end
    return nothing
end

TaylorizeIR.@taylorize function overlap!(dq, q, p, t)
    a = copy(q)
    a[2:4] .= view(a, 1:3)
    dq .= a
    return nothing
end

TaylorizeIR.@taylorize function overwrite!(dq, q, p, t)
    p .= q
    dq .= p
    return nothing
end

select_array(a::Vector{Taylor1{T}}, q, local_array) where {T} = local_array ? a : q

TaylorizeIR.@taylorize function selected!(dq, q, p, t)
    a = similar(q)
    a[1] = q[2]
    a[p.index] = 2.0
    b = select_array(a, q, p.local_array)
    b[1] = -b[1]
    dq[1] = b[1]
    dq[2] = q[1] + a[2]
    return nothing
end

TaylorizeIR.@taylorize function overwrite_element!(dq, q, p, t)
    a = p.workspace
    a[1] = -q[1]
    dq .= a
    return nothing
end

TaylorizeIR.@taylorize function indexed!(dq, q, p, t)
    indices, f = p
    a = similar(q)
    for l in eachindex(indices)
        i = indices[l]
        a[i] = f(q[l], 1.5)
        dq[l] = a[i]
    end
    return nothing
end

TaylorizeIR.@taylorize function aliases!(dq, q, p, t)
    a = similar(q)
    b = copy(q)
    c = fill(q[1], length(q))
    for i in eachindex(q)
        a[i] = q[i] - t
        b[i] = q[i] + t
        c[i] = q[i] * q[i]
        dq[i] = a[i] + b[i] + c[i]
    end
    # The last assignment leaves a reference to the state in a[1].
    alias = identity(a)
    alias[1] = q[2]
    return nothing
end

TaylorizeIR.@taylorize function repeated!(dq, q, p, t)
    a = similar(q)
    b = similar(q)
    for i in eachindex(q)
        a[i] = q[i] * q[i]
        first = a[i]
        a[i] = q[i] - t
        b[i] = i * 1.5
        dq[i] = first + a[i] + b[i]
    end
    return nothing
end

TaylorizeIR.@taylorize total(x, p, t) = x + sum(p)

TaylorizeIR.@taylorize products_sum(x, p, t) = (x * t + x^2) - (t - x)
TaylorizeIR.@taylorize quotient(x, p, t) = t - x / (1 + x)

TaylorizeIR.@taylorize function twice(x, p, t)
    y = x * x
    z = t - y
    return z * y
end

TaylorizeIR.@taylorize function repeated(x, p, t)
    y = t * x
    s = x
    for i in 1:p
        s += y
    end
    return s
end

function write_sines!(a, q, write)
    function fill_sines!()
        write || return nothing
        for i in eachindex(q)
            a[i] = sin(q[i])
        end
        return nothing
    end
    return fill_sines!()
end

TaylorizeIR.@taylorize function captured!(dq, q, p, t)
    a = p[1] ? similar(q) : q
    write_sines!(a, q, p[2])
    dq .= a
    return nothing
end

@testset "Reuse of temporary Taylor expansions" begin
    # The final subtraction can use the sum, which in turn uses the product.
    j = check_coefficients(products_sum, 0.25, nothing, 16)
    @test length(j.tmp) == 3
    # A quotient needs its lower coefficients. The other two products
    # are read twice or used in a loop, respectively.
    check_coefficients(quotient, 0.25, nothing, 16)
    check_coefficients(twice, 0.25, nothing, 16)
    check_coefficients(repeated, 0.25, 4, 16)
    for n in (2, 8, 32)
        p = [Taylor1([0.125, 0.25], 16) for _ in 1:n]
        j = check_coefficients(total, 0.25, p, 16)
        @test length(j.tmp) == 2 # one for sum(p) and one for x + sum(p)
        @test all(a -> a[0] == 0.125 && a[1] == 0.25, p)
    end
end

@testset "Assignments to captured arrays" begin
    q = [0.2, 0.3, 0.5, 0.7]
    j = check_coefficients(captured!, q, (true, true), 16)
    # A later step may read q through the same helper but may not modify it.
    args = TI.init_expansions(0.0, q, 16)
    TI.jetcoeffs!(Val(captured!), args..., (false, false), j)
    ref = TI.init_expansions(0.0, q, 16)
    TI.jetcoeffs!(captured!, ref..., similar(ref[2]), (false, false))
    @test args[2] == ref[2]
    @test_throws ArgumentError TI.jetcoeffs!(Val(captured!), args..., (false, true), j)
    @test args[2] == ref[2]
end

tail_coefficient(x) = x[1]
TaylorizeIR.@taylorize function offsets!(dq, q, f, t)
    a = f.(q)
    dq .= q .+ a
    return nothing
end

@testset "Temporary arrays, broadcasting and reductions" begin
    q = [0.2, 0.3, 0.5, 0.7]
    for f in (slices!, reductions!, initialized!)
        check_coefficients(f, q, nothing, 16)
    end
    check_coefficients(offsets!, q, constant_term, 16)
    # Exercise both sides of the pairwise reduction in Base.sum.
    weights = ones(1025)
    weights[1], weights[end] = 1e16, -1e16
    t, x = TI.init_expansions(0.0, 0.0, 4)
    for p in (Taylor1{Float64}[], Taylor1.(weights, 4))
        j = TI._allocate_jetcoeffs!(Val(total), t, x, p)
        TI.jetcoeffs!(Val(total), t, x, p, j)
        @test x[1] == (isempty(p) ? 0.0 : constant_term(sum(p)))
    end
    j = check_coefficients(temporary!, q, 2, 16)
    @test length(j.arrays) == 2 + length(q)
    @test all(j.arrays[i] !== j.arrays[l] for i in eachindex(j.arrays) for l in 1:i-1)
    args = TI.init_expansions(0.0, q, 16)
    @test_throws ArgumentError TI._allocate_jetcoeffs!(Val(offsets!), args..., tail_coefficient)
    for p in (4, 1, 3, 3)
        TI.jetcoeffs!(Val(temporary!), args..., p, j)
        ref = TI.init_expansions(0.0, q, 16)
        TI.jetcoeffs!(temporary!, ref..., similar(ref[2]), p)
        @test args[2] == ref[2]
        @test size(j.arrays[1]) == (p, 2)
    end
    # Overlapping views require Base.Broadcast to copy the source.
    sol = @test_nowarn taylorinteg(overlap!, q, 0.0, 1.0, 16, 1e-15)
    ref = taylorinteg(overlap!, q, 0.0, 1.0, 16, 1e-15; parse_eqs=false)
    @test sol.x == ref.x
    for dest in (args[2], copy(args[2]), view(args[2], :))
        @test_throws ArgumentError TI._allocate_jetcoeffs!(Val(overwrite!), args..., dest)
    end
    @test_throws DimensionMismatch TI._allocate_jetcoeffs!(Val(Derived.kuramoto!),
        args..., (ones(3), 1.0))
end

@testset "Assignments to temporary arrays" begin
    q = [0.2, 0.3]
    p = (index=2, local_array=true)
    j = check_coefficients(selected!, q, p, 16)
    args = TI.init_expansions(0.0, q, 16)
    state = deepcopy(args[2])
    # A helper can return the state instead of the temporary array at a later step.
    @test_throws ArgumentError TI.jetcoeffs!(Val(selected!), args...,
        (index=2, local_array=false), j)
    @test args[2] == state
    @test_throws BoundsError TI.jetcoeffs!(Val(selected!), args...,
        (index=3, local_array=true), j)
    for dest in (args[2], copy(args[2]), view(args[2], :))
        params = (workspace=dest, n=1)
        @test_throws ArgumentError TI._allocate_jetcoeffs!(Val(overwrite_element!), args..., params)
        @test dest == state
    end

    for f in (+, -, *, /, ^)
        j = check_coefficients(indexed!, q, ([1, 2], f), 16)
        @test only(j.lastwrite) == 2
    end
    # Check the indices again at each step. Two writes to the same
    # element must preserve the first result in dq[1].
    j = check_coefficients(indexed!, q, ([1, 1], *), 16)
    for indices in ([1, 2], [1, 1], [2, 1], [1, 2])
        p = (indices, *)
        args = TI.init_expansions(0.0, q, 16)
        ref = TI.init_expansions(0.0, q, 16)
        TI.jetcoeffs!(Val(indexed!), args..., p, j)
        TI.jetcoeffs!(indexed!, ref..., similar(ref[2]), p)
        @test args[2] == ref[2]
        @test only(j.lastwrite) == (indices == [1, 2] ? 2 : -1)
    end
    @test_throws BoundsError TI.jetcoeffs!(Val(indexed!), args..., ([1, 3], *), j)
    j = check_coefficients(aliases!, q, nothing, 16)
    @test iszero(j.lastwrite[1])
    j = check_coefficients(repeated!, q, nothing, 16)
    @test j.lastwrite == [0, -1]
end

TaylorizeIR.@taylorize function shifted!(dx, x, p, t)
    a = [Taylor1(constant_term(x[i]), order(t)) for i in eachindex(x)]
    u = Taylor1(order(t))
    y = evaluate(evaluate(a, u - p), u + p)
    v = y[1]
    y[1] = x[2]
    dx[1] = v + u
    dx[2] = y[1] + Taylor1(constant_term(t), order(t))
    return nothing
end

TaylorizeIR.@taylorize function inner_arrays!(dx, x, p, t)
    rv, selection = p
    a = [Taylor1(constant_term(x[i]), order(t)) for i in eachindex(x)]
    b = [Taylor1(0.0, order(t)) for i in eachindex(x)]
    if selection == 1
        a = x
    elseif selection == 2
        a[1] = x[1]
    elseif selection == 3
        a[2] = a[1]
    elseif selection == 4
        b[2] = a[1]
    elseif selection == 5
        a[1] = t + 1.0
    elseif selection == 6
        b = a
    elseif selection == 8
        b = b[1:1]
    end
    params = selection == 7 ? (x[1],) : nothing
    TI.jetcoeffs!(Val(Parsed.oscillator!), t, a, b, params, rv)
    dx[1] = a[1]
    dx[2] = a[2]
    return nothing
end

TaylorizeIR.@taylorize function before_after!(dx, x, rv, t)
    a = [Taylor1(constant_term(x[i]), order(t)) for i in eachindex(x)]
    b = [Taylor1(0.0, order(t)) for i in eachindex(x)]
    before = a[1] + 1.0
    alias = a[1]
    TI.jetcoeffs!(Val(Parsed.oscillator!), t, a, b, nothing, rv)
    dx[1] = before
    dx[2] = alias + b[2]
    return nothing
end

TaylorizeIR.@taylorize function incomplete!(dx, x, p, t)
    dx .= evaluate(x, t - p)
    return nothing
end

@testset "Taylor constructors and time delays" begin
    q = [0.25, 0.5]
    check_coefficients(shifted!, q, 0.125, 12)
    args = TI.init_expansions(0.0, q, 12)
    rv = TI._allocate_jetcoeffs!(Val(Parsed.oscillator!), args..., nothing)
    check_coefficients(inner_arrays!, q, (rv, 0), 12)
    check_coefficients(before_after!, q, rv, 12)
    state = deepcopy(args[2])
    for i in 1:7
        @test_throws ArgumentError TI._allocate_jetcoeffs!(Val(inner_arrays!), args..., (rv, i))
        @test args[2] == state
    end
    @test_throws DimensionMismatch TI._allocate_jetcoeffs!(Val(inner_arrays!), args..., (rv, 8))
    @test_throws ArgumentError TI._allocate_jetcoeffs!(Val(incomplete!), args..., 0.25)
    j = check_coefficients(Derived.delayed!, q, rv, 12)
    tmp = copy(j.tmp)
    # The independent variable has zero constant term even at a nonzero epoch.
    for t0 in (0.5, -0.25, 0.0)
        x = q .+ t0
        args = TI.init_expansions(t0, x, 12)
        ref = TI.init_expansions(t0, x, 12)
        TI.jetcoeffs!(Val(Derived.delayed!), args..., rv, j)
        TI.jetcoeffs!(Derived.delayed!, ref..., similar(ref[2]), rv)
        @test args[2] == ref[2]
        @test all(i -> args[3][i][0:11] == ref[3][i][0:11], eachindex(x))
        @test all(splat(===), zip(tmp, j.tmp))
    end
    @test_throws DimensionMismatch j(0, 0, Taylor1, Float64, 9)
    @test_throws DimensionMismatch j(0, 0, Taylor1, 0.5, 9)
end

@testset "Evaluation at a shifted time" begin
    for T in (Float32, Float64)
        a = Taylor1(T[0.25, -1, 0.1, -0.0, -0.5, 0.125], 5)
        t = Taylor1(T, order(a))
        j = TaylorizeIR.Jet(t, Taylor1{T}[])
        push!(j.complete, a => false)
        # Use the same storage for constant, linear and nonlinear arguments.
        # The coefficient of highest order can affect even the constant term.
        for shift in (t - T(0.25), T(0.5) - 2t, one(t), t + t^2, t)
            j.time = shift
            j.used = 0
            y, _ = j(0, 0, evaluate, [a], shift)
            @test isequal(only(y).coeffs, evaluate(a, shift).coeffs)
        end
        # Multiplying an infinite coefficient by zero gives NaN.
        a[end] = T(Inf)
        j.used = 0
        y, _ = j(0, 0, evaluate, [a], t)
        @test isequal(only(y).coeffs, evaluate(a, t).coeffs)
    end
end

function invariants(q, μ)
    n = length(μ)
    r = reshape(q[1:3n], 3, n)
    v = reshape(q[3n+1:end], 3, n)
    energy = sum(μ[i] * sum(abs2, v[:,i]) for i in 1:n) / 2
    for i in 1:n, j in i+1:n
        energy -= μ[i] * μ[j] / sqrt(sum(abs2, r[:,i] - r[:,j]))
    end
    return energy, v * μ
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
            if f === Derived.pcr3bp!
                μ = only(p)
                for (x, y, px, py) in eachrow(sol.x)
                    V = -(1-μ) / hypot(x-μ, y) - μ / hypot(x+1-μ, y)
                    H = (px^2 + py^2) / 2 - (x*py - y*px) + V
                    @test H ≈ -1.58 atol=1e-12
                end
            elseif f === Derived.nbody!
                E0, P0 = invariants(q, p)
                for state in eachrow(sol.x)
                    E, P = invariants(state, p)
                    @test E ≈ E0 rtol=1e-12
                    @test P ≈ P0 atol=1e-15
                end
            end
        end
    end
end

@testset "Circular two-body orbit" begin
    q = [0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, -0.5, 0.0]
    μ = [0.5, 0.5]
    check_coefficients(Derived.nbody!, q, μ, 28)
    for tf in (2π, -2π)
        times = range(0.0, tf, length=33)
        sol = taylorinteg(Derived.nbody!, q, times, 28, 1e-18, μ)
        for (t, state) in zip(times, eachrow(sol.x))
            s, c = sincos(t) ./ 2
            @test state ≈ [c, s, 0, -c, -s, 0, -s, c, 0, s, -c, 0] atol=1e-13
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
    derivative_event(dx, x, p, t) = (true, dx[1])
    for g in (Derived.pendulum_event, derivative_event), times in ((0.0, 10.0), (10.0, 0.0), (0.0:0.25:10.0,))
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

TaylorizeIR.@taylorize unsupported(x, p, t) = mod2pi(x)
TaylorizeIR.@taylorize read_tail(x, p, t) = x[1] > 0 ? sin(x) : cos(x)
TaylorizeIR.@taylorize add_parameter(x, p, t) = x + p

# As in a loop in DE430!, construct a type with 36 parameters.
@eval TaylorizeIR.@taylorize function many_parameters(x, p, t)
    S = typeof(x)
    T = Tuple{$(repeat([:S, :Int], 18)...)}
    return fieldcount(T) * x
end

@testset "Rules and unsupported operations" begin
    check_coefficients(many_parameters, 0.3, nothing, 8)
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
    @test last(sol.x) ≈ 0.1 * exp(0.2)
end

TaylorizeIR.@taylorize unary(x, op, t) = op(x)
TaylorizeIR.@taylorize scaled(x, p, t) = muladd(p, 2, x)
TaylorizeIR.@taylorize function pairs!(dq, q, p, t)
    s, c = sincospi(q[1])
    sh, ch = TI.TaylorSeries.sinhcosh(q[2])
    dq[1] = atan(s, c)
    dq[2] = sh / ch
    return nothing
end

TaylorizeIR.@taylorize function products(x, p, t)
    args = (t, x, 0.5)
    a = *(2, args..., x)
    b = 1 + x + t + a
    return muladd(x, b, muladd(p, x, a))
end

@testset "Elementary functions" begin
    for op in (expm1, log1p, abs, abs2, inv, deg2rad, rad2deg, sinpi, cospi,
            tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh)
        @testset "$op" begin
            x0 = op === acosh ? 1.25 : -0.25
            check_coefficients(unary, x0, op, 16)
        end
    end
    for (op, x0) in ((log1p, -1.0), (inv, 0.0), (abs, 0.0), (asin, -1.0),
            (acos, 1.0), (acosh, 1.0), (atanh, -1.0))
        t, x = TI.init_expansions(0.0, x0, 16)
        @test_throws DomainError TI._allocate_jetcoeffs!(Val(unary), t, x, op)
    end
    for x in (-0.75, 0.25, 0.75)
        check_coefficients(pairs!, [x, 0.2], nothing, 16)
    end
    check_coefficients(products, 0.25, 0.5, 16)
    check_coefficients(scaled, 0.25, typemax(Int), 16)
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

# Reassigning a derivative must leave earlier references to it intact.
TaylorizeIR.@taylorize function reassign!(dx, x, p, t)
    dx[1] = x[1]
    a = dx[1]
    dx[1] = x[2]
    dx[2] = a
    return nothing
end

function signed_force(q, sign)
    sign < 0 && return -sin(q)
    return cos(q)
end

TaylorizeIR.@taylorize function permuted!(dx, x, p, t)
    for i in p[1]
        args = (x[i], p[2])
        dx[i] = signed_force(args...)
    end
    return nothing
end

TaylorizeIR.@taylorize power(x, p, t) = x^p

@testset "Order zero and repeated calls" begin
    q = [0.25, 0.5]
    for degree in (1, 28)
        check_coefficients(reassign!, q, nothing, degree)
        check_coefficients(permuted!, q, ([2, 1], -1), degree)
        t, x, dx = TI.init_expansions(0.0, q, degree)
        j = TI._allocate_jetcoeffs!(Val(permuted!), t, x, dx, ([1, 2], -1))
        @test length(j.tmp) == 6
        for p in (([1, 2], -1), ([2, 1], -1), ([2, 1], 1), ([1, 2], -1))
            dx[1][degree] = 3.0
            TI.jetcoeffs!(Val(permuted!), t, x, dx, p, j)
            ref = TI.init_expansions(0.0, q, degree)
            TI.jetcoeffs!(permuted!, ref..., similar(x), p)
            @test x == ref[2]
            @test dx[1][degree] == 3.0
            @test all(dx[i][0:degree-1] == ref[3][i][0:degree-1] for i in eachindex(q))
            @test length(j.tmp) == 6
        end
        t, y = TI.init_expansions(0.0, 0.5, degree)
        j = TI._allocate_jetcoeffs!(Val(power), t, y, 2.0)
        @test length(j.tmp) == 1
        for p in (2.0, 1.5, 2.0)
            TI.jetcoeffs!(Val(power), t, y, p, j)
            ref = Taylor1(0.5, degree)
            TI.jetcoeffs!(power, t, ref, p)
            @test y.coeffs ≈ ref.coeffs
        end
        @test length(j.tmp) == 1
    end
end

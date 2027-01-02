# This file is part of the TaylorIntegration.jl package; MIT licensed

module TestTaylorizeIR

using TaylorIntegration
using TaylorIntegration.TaylorizeIR: @order_zero
using Test

const TI = TaylorIntegration
const TS = TI.TaylorSeries

# Compare the coefficients with those obtained without parsing the equations.
# The last coefficient of each derivative is not computed by jetcoeffs!.
function check_coefficients(
    f::F, x0, p::P, degree; t0 = zero(eltype(x0)), rv = nothing, threaded = false,
) where {F,P}
    args = TI.init_expansions(t0, x0, degree)
    ref = TI.init_expansions(t0, x0, degree)
    cache = isnothing(rv) ? TI._allocate_jetcoeffs!(Val(f), args..., p) : rv
    @test cache isa TI.TaylorizeIR.Jet
    TI.jetcoeffs!(Val(f), args..., p, cache)
    if x0 isa AbstractVector
        TI.jetcoeffs!(f, ref..., similar(ref[2]), p)
        for i in eachindex(x0)
            @test args[2][i] ≈ ref[2][i]
            @test all(k -> args[3][i][k] ≈ ref[3][i][k], 0:degree-1)
        end
    else
        TI.jetcoeffs!(f, ref..., p)
        @test args[2] ≈ ref[2]
    end
    # Threads.@threads allocates tasks on each call.
    if !threaded
        @test (@allocated TI.jetcoeffs!(Val(f), args..., p, cache)) == 0
    end
    return cache
end

"""Riccati equation."""
@taylorize riccati(x::Taylor1{T}, p::T, t::Taylor1{T}) where {T} = p - x^2
@taylorize scalar(x, f, t) = f(x)
@taylorize decay(x, p, t; rate = 2) = -rate * x

# Only the method for a system of ODEs uses @taylorize.
growth(x, a, t) = a * x
@taylorize function growth(dx, x, a, t)
    dx[1] = a * x[1]
    return nothing
end

force(q::Taylor1) = -sin(q)

function pendulum!(dx, x, n, i)
    dx[i] = x[n+i]
    dx[n+i] = force(x[i])
    return nothing
end

"""Equations of motion of independent pendula."""
@taylorize function pendula!(dx, x, n, t; indices = 1:n)
    for i in indices
        pendulum!(dx, x, n, i)
    end
    return nothing
end

@taylorize forward_pendula!(dx, x, n, t) = pendula!(dx, x, n, t)

@taylorize function independent!(dx, x, p, t)
    @inbounds @simd for i in eachindex(x)
        dx[i] = x[i]^2 + sin(x[i] + t)
    end
    return nothing
end

@testset "Scalar equations and systems of ODEs" begin
    @test occursin("Riccati equation", string(@doc riccati))
    @test occursin("independent pendula", string(@doc pendula!))
    for t in (0.0, 0.0:0.1:1.0)
        cache = @test_logs TI.init_cache(Val(false), t, 1.0, 100, 16, growth, 0.5)
        @test cache.parse_eqs === Val(false)
        cache = @test_logs TI.init_cache(Val(false), t, [1.0], 100, 16, growth, 0.5)
        @test cache.parse_eqs === Val(true)
    end
    check_coefficients(decay, 0.25, nothing, 12)
    for T in (Float32, Float64)
        x0 = T[0.6, 1.2, 0.1, -0.5]
        check_coefficients(riccati, T(1), T(3), 16)
        check_coefficients(pendula!, x0, 2, 1)
        check_coefficients(pendula!, x0, 2, 16)
        check_coefficients(forward_pendula!, x0, 2, 16)
        check_coefficients(independent!, x0, nothing, 16)
        sol = taylorinteg(riccati, T(1), zero(T), one(T), 16, eps(T), T(3))
        @test eltype(sol.x) == T
        r = sqrt(T(3))
        @test last(sol.x) ≈ r * tanh(r + atanh(inv(r)))
    end
    for f in (exp, expm1, log, log1p, sqrt, abs, abs2, inv, deg2rad, rad2deg,
            sinpi, cospi, tan, asin, acos, atan, sinh, cosh, tanh, asinh, atanh)
        check_coefficients(scalar, 0.25, f, 12)
    end
    check_coefficients(scalar, 1.25, acosh, 12)
    for (f, x0) in ((log1p, -1.0), (inv, 0.0), (atanh, 1.0))
        t, x = TI.init_expansions(0.0, x0, 8)
        @test_throws DomainError TI._allocate_jetcoeffs!(Val(scalar), t, x, f)
    end

    # The event function uses a derivative computed in a nested call.
    g(dx, x, p, t) = (true, dx[1])
    x0 = [0.6, 1.2, 0.1, -0.5]
    for times in ((0.0, 10.0), (0.0:0.25:10.0,))
        sol = taylorinteg(pendula!, x0, times..., 20, 1e-16, 2; g = g)
        ref = taylorinteg(pendula!, x0, times..., 20, 1e-16, 2; g = g, parse_eqs = false)
        @test sol.t ≈ ref.t
        @test sol.x ≈ ref.x
        @test !isempty(sol.tevents)
        @test sol.tevents ≈ ref.tevents
        @test sol.xevents ≈ ref.xevents
    end
end

@taylorize function scaled!(dx, x, p, t)
    dx[1] = x[1] + p * x[1] / p
    return nothing
end

@testset "Mixed precision" begin
    # The product has Float64 coefficients. Converting it to Float32
    # before dividing by p gives x' = x instead of x' = 2x.
    x0 = Float32[1]
    p = 1e-50
    output = TI.NonDenseOutput()
    cache = @test_logs (:warn, r"Unable to use the parsed method") TI.init_cache(
        output, 0f0, x0, 100, 12, scaled!, p)
    @test cache.parse_eqs === Val(false)
    sol = taylorinteg!(output, scaled!, x0, 0f0, 1f0, 1f-6, cache, p)
    @test last(sol.t) == 1f0
    @test last(sol.x) ≈ exp(2f0)

    _, x, dx = TI.init_expansions(0f0, x0, 12)
    j = check_coefficients(scaled!, x0, 2f0, 12)
    for op in (+, -, *, /)
        @test_throws ArgumentError j(0, 0, op, x[1], p)
        @test_throws ArgumentError j(0, 0, op, p, x[1]; dest = dx[1])
    end
    for r in (3, 3.0)
        @test_throws ArgumentError j(0, 0, ^, x[1], r)
    end
    for r in (0, 1, 2, 3f0)
        @test first(j(0, 0, ^, x[1], r)) isa Taylor1{Float32}
    end
    @test first(j(0, 0, sqrt, x[1])) isa Taylor1{Float32}
end

@taylorize polynomial(x, p, t) = x * evalpoly(t, p)

@testset "Polynomial evaluation" begin
    p = [0.3, 1.2, -0.5, 0.75]
    j = check_coefficients(polynomial, 0.25, Tuple(p), 8; t0 = 0.75)
    x = Taylor1([0.1, -0.2, 0.3], 8)
    for coeffs in ([2.0], (2.0,), p, Tuple(p))
        y = evalpoly(x, coeffs)
        for k in 0:8
            z, _ = j(k, 0, evalpoly, x, coeffs)
            @test length(coeffs) == 1 ? z === y : z[k] == y[k]
        end
    end
    @test_throws DimensionMismatch j(0, 0, evalpoly, Taylor1(7), p)
    # The polynomial in the time can have higher degree than the solution.
    for t in (Taylor1([0.125, -0.5], 4), Taylor1([0.5, 1.0, -0.25], 4))
        jt = TI.TaylorizeIR.Jet(t, Taylor1{Float64}[])
        for a in (p, repeat(p, 3), [1.0, Inf, 2.0])
            y = evalpoly(t, a)
            z, n = jt(0, 0, evalpoly, t, a)
            @test n == 1
            @test all(isequal(z[k], y[k]) for k in eachindex(z))
        end
    end
    t = Taylor1([0.75])
    j0 = TI.TaylorizeIR.Jet(t, Taylor1{Float64}[])
    @test first(j0(0, 0, evalpoly, t, p)) == evalpoly(t, p)
    u = only(variables(JetSpace(order = 2, variables = [:u])))
    rv = check_coefficients(polynomial, 0.25 + u, Tuple(p), 8; t0 = -0.5)
    @test !isempty(rv.times)
end

@taylorize total(x, p, t) = x + sum(p)
@taylorize function total!(dx, x, p, t)
    dx[1] = x[1] + sum(p)
    return nothing
end
@taylorize products_sum(x, p, t) = (x * t + x^2) - (t - x)
@taylorize quotient(x, p, t) = t - x / (1 + x)
@taylorize power(x, p, t) = x^p

@taylorize function twice(x, p, t)
    y = x * x
    z = t - y
    return z * y
end

@taylorize function repeated(x, p, t)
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

@taylorize function captured!(dq, q, p, t)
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
    # Integer and non-integer exponents require the same workspace.
    rv = check_coefficients(power, 0.5, 2.0, 16)
    check_coefficients(power, 0.5, 1.5, 16; rv)
    @test length(rv.tmp) == 1
    for n in (2, 8, 32)
        p = [Taylor1([0.125, 0.25], 16) for _ in 1:n]
        j = check_coefficients(total, 0.25, p, 16)
        @test length(j.tmp) == 2 # one for sum(p) and one for x + sum(p)
        # In the default method the fifth argument is the auxiliary array.
        check_coefficients(total!, [0.25], p, 16)
        @test all(a -> a[0] == 0.125 && a[1] == 0.25, p)
    end
end

@testset "Assignments to captured arrays" begin
    q = [0.2, 0.3, 0.5, 0.7]
    j = check_coefficients(captured!, q, (true, true), 16)
    args = TI.init_expansions(0.0, q, 16)
    # The same function can capture a different array within a step.
    @test_throws ArgumentError j(0, 0, write_sines!, args[2], args[2], true)
    # A later step may read q through the same helper but may not modify it.
    TI.jetcoeffs!(Val(captured!), args..., (false, false), j)
    ref = TI.init_expansions(0.0, q, 16)
    TI.jetcoeffs!(captured!, ref..., similar(ref[2]), (false, false))
    @test args[2] == ref[2]
    @test_throws ArgumentError TI.jetcoeffs!(Val(captured!), args..., (false, true), j)
    @test args[2] == ref[2]
end

@taylorize function linear!(dx, x, a, t)
    dx[1] = a * x[1]
    return nothing
end

@testset "Lyapunov spectrum" begin
    function jacobian!(jac, x, a, t)
        jac[1, 1] = a + zero(x[1])
        return nothing
    end
    for times in ((0.0, 1.0), (0.0:0.25:1.0,))
        sol = @test_logs lyap_taylorinteg(linear!, [1.0], times..., 16, 1e-14, 0.5, jacobian!)
        @test sol.x[:, 1] ≈ exp.(0.5 .* sol.t)
        @test sol.λ[2:end, 1] ≈ fill(0.5, length(sol.t)-1)
    end
end

@taylorize function coupled!(dx, x, n, t)
    for i in eachindex(x)
        a = similar(x, n)
        for j in 1:n
            a[j] = x[j] - x[i]
        end
        dx[i] = sum(sin, a)
    end
    return nothing
end

@taylorize function phases!(dx, x, p, t)
    a = zeros(eltype(x), size(x))
    a .= x .+ t
    s = mapreduce(sin, +, a)
    c = cos.(a)
    dx .= c .* s .+ prod(x)
    return nothing
end

@taylorize function slices!(dx, x, p, t)
    a = x[1:2]
    b = view(x, 3:4)
    v = similar(a, (2, 2))
    v .= a .+ t
    dx[1:2] .= v[:, 1] .* b
    dx[3:4] .= sin.(a) .- b .^ 2
    return nothing
end

@taylorize function indexed!(dx, x, indices, t)
    a = similar(x)
    for j in eachindex(indices)
        i = indices[j]
        a[i] = x[j] * t
        dx[j] = a[i]
    end
    return nothing
end

@taylorize function repeated_time!(dx, x, p, t)
    a = [t, t]
    a[1] = t
    dx[1] = a[1] === a[2] ? t : -t
    dx[2] = order(a[1]) * a[1]
    return nothing
end

@taylorize function matrix_product!(dx, x, p, t)
    a = p[1] .+ t
    b = t .* p[2]
    c = a * b
    dx .= (c + c - c) * x
    return nothing
end

@taylorize function mixed_products!(dx, x, p, t)
    a, b, c, v = p
    m = a * (t .* b) + (a .+ t) * b
    dx .= m * v .+ c * x
    return nothing
end

@testset "Temporary arrays" begin
    x0 = [0.2, -0.7, -0.1, 0.9]
    check_coefficients(phases!, x0, nothing, 12)
    check_coefficients(slices!, x0, nothing, 12)
    check_coefficients(coupled!, x0, 2, 12)
    # The entries still refer to the real time after the assignment.
    check_coefficients(repeated_time!, ComplexF64[1 + im, 0], nothing, 8; t0 = 0.0)
    for T in (Float32, Float64)
        a = T[1 2 3; -1 0 1]
        b = T[1 2; 0 1; 2 -1]
        x = T[0.25, 0.5]
        j = check_coefficients(matrix_product!, x, (a, b), 8)
        check_coefficients(mixed_products!, x, (a, b, a * b, x), 8)
        @test j(0, 0, *, a, b) == (a * b, 0)
        t = Taylor1(T, 8)
        @test_throws DimensionMismatch j(0, 0, +, a .+ t, a[:, 1:1] .+ t)
        args = TI.init_expansions(zero(T), x, 8)
        @test_throws DimensionMismatch TI._allocate_jetcoeffs!(
            Val(matrix_product!), args..., (a, a))
    end
    output = TI.NonDenseOutput()
    cache = TI.init_cache(output, 0.0, x0, 100, 12, coupled!, 1)
    @test cache.parse_eqs === Val(true)
    # Change the length of the temporary arrays between integrations.
    for n in (4, 1, 3)
        sol = taylorinteg!(output, coupled!, x0, 0.0, 0.5, 1e-14, cache, n)
        ref = taylorinteg(coupled!, x0, 0.0, 0.5, 12, 1e-14, n; parse_eqs = false)
        @test sol.t ≈ ref.t
        @test sol.x ≈ ref.x
    end

    # A second assignment to a[i] must preserve the first derivative.
    rv = check_coefficients(indexed!, x0, [1, 2, 3, 4], 12)
    for indices in ([1, 1, 2, 2], [4, 3, 2, 1], [1, 2, 3, 4])
        check_coefficients(indexed!, x0, indices, 12; rv)
    end
end

TI.@taylorize function oscillator!(dx, x, p, t)
    dx[1] = x[2]
    dx[2] = t - x[1]
    return nothing
end

pair(a) = [a, a]
same_value(a) = identity(a)
scale(a) = constant_term(a) * a

@taylorize function delayed!(dx, x, p, t)
    rv, delay = p
    u = Taylor1(TI.TaylorSeries.numtype(t), order(t))
    a = [Taylor1(constant_term(x[i]), order(t)) for i in eachindex(x)]
    b = [Taylor1(constant_term(dx[i]), order(t)) for i in eachindex(x)]
    before = a[1] + 1
    alias = a[1]
    # These calls must also preserve the references when their results
    # are used as arguments of another function.
    u1 = identity(a[1])
    u2 = same_value(a[2])
    # Only for a positive constant term does abs return a[2] itself.
    v = abs(a[2])
    # Both entries must see the coefficients computed by jetcoeffs!.
    saved = pair(a[1])
    TI.jetcoeffs!(Val(oscillator!), t, a, b, nothing, rv)
    y = evaluate(a, u - delay)
    dx[1] = y[1] + before + saved[1] + scale(u1) + v
    dx[2] = alias + b[2] + y[2] + saved[2] + scale(u2)
    return nothing
end

@taylorize function aliased!(dx, x, rv, t)
    a = [Taylor1(constant_term(x[i]), order(t)) for i in eachindex(x)]
    b = copy(a)
    TI.jetcoeffs!(Val(oscillator!), t, a, b, nothing, rv)
    dx .= a
    return nothing
end

@testset "Nested calls to jetcoeffs!" begin
    x0 = [0.25, 0.5]
    args = TI.init_expansions(0.0, x0, 12)
    inner = TI._allocate_jetcoeffs!(Val(oscillator!), args..., nothing)
    @test inner isa TI.TaylorizeIR.Jet
    rv = check_coefficients(delayed!, x0, (inner, 0.25), 12)
    for t0 in (0.5, -0.25, -0.75)
        check_coefficients(delayed!, x0 .+ t0, (inner, 0.5), 12; t0, rv)
    end
    @test_throws ArgumentError TI._allocate_jetcoeffs!(Val(aliased!), args..., inner)
end

@testset "Evaluation at a shifted time" begin
    for T in (Float32, Float64)
        a = Taylor1(T[0.25, -1, 0.1, -0.0, -0.5, 0.125], 5)
        t = Taylor1(T, order(a))
        j = TI.TaylorizeIR.Jet(t, Taylor1{T}[])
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

# As in one of the loops in DE430!, construct a type with 36 parameters.
@eval @taylorize function many_parameters(x, p, t)
    S = typeof(x)
    T = Tuple{$(repeat([:S, :Int], 18)...)}
    return fieldcount(T) * x
end

@taylorize read_tail(x, p, t) = x[1] > 0 ? sin(x) : cos(x)
@taylorize state_order(x, p, t) = order(x) * x
@taylorize unsupported(x, p, t) = mod2pi(x)
@taylorize function overwrite!(dx, x, p, t)
    x[:] = copy(x)
    dx .= x
    return nothing
end

@taylorize function threaded!(dx, x, delay, t)
    Threads.@threads for i in eachindex(x)
        dx[i] = sin(x[i] + (t - delay))
    end
    return nothing
end

@taylorize function threaded_coupled!(dx, x, n, t)
    a = similar(x, n)
    b = similar(x)
    for i in eachindex(x)
        Threads.@threads :dynamic for j in 1:n
            a[j] = sin(x[j] - x[i])
        end
        b[i] = sum(a)
    end
    Threads.@threads :static for i in eachindex(x)
        dx[i] = b[i]
    end
    return nothing
end

@taylorize function threaded_parameter!(dx, x, p, t)
    a = p[]
    Threads.@threads for i in eachindex(x)
        dx[i] = x[i] * a[i]
    end
    return nothing
end

@taylorize function switched!(dx, x, p, t)
    if p[]
        return switched!(Val(true), dx, x, p, t)
    end
    return switched!(Val(false), dx, x, p, t)
end

function switched!(::Val{false}, dx, x, p, t)
    for i in eachindex(x)
        dx[i] = x[i] / (1 + x[i]^2)
    end
    return nothing
end

function switched!(::Val{true}, dx, x, p, t)
    a = similar(x)
    Threads.@threads for i in eachindex(x)
        # Both assignments to a[i] are needed at each order.
        a[i] = x[i]^2
        a[i] = 1 + a[i]
        dx[i] = x[i] / a[i]
    end
    return nothing
end

mutable struct ThreadedRates
    rates::Union{Nothing,Vector{Float64}}
    indices::Vector{Int}
    calls::Matrix{Int}
end

@taylorize function captured_rates!(dx, x, p, t)
    rates = p.rates
    scale = typeof(rates) === Nothing ? 0.5 : 1.0
    rate(i) = isnothing(rates) ? scale : rates[i]
    Threads.@threads for i in eachindex(x)
        dx[i] = rate(i) * x[i]
    end
    return nothing
end

# The number of dimensions of the result depends on an optional argument.
select_rates(a, ::Nothing) = a
select_rates(a, rates) = rates

@taylorize function selected_rates!(dx, x, p, t)
    rates = select_rates(p.calls, p.rates)
    scale = typeof(rates) === Matrix{Int} ? 0.5 : 1.0
    Threads.@threads for i in eachindex(x)
        dx[i] = (scale * rates[i]) * x[i]
    end
    return nothing
end

@testset "Optional parameters in a local function" begin
    x0 = [0.25, 0.5]
    p = ThreadedRates([1.0, 2.0], [1, 2], zeros(Int, 2, 2))
    for f in (captured_rates!, selected_rates!)
        fill!(p.calls, 3)
        rv = check_coefficients(f, x0, p, 8; threaded = true)
        arrays = copy(rv.arrays)
        for rates in (nothing, [2.0, 3.0])
            p.rates = rates
            check_coefficients(f, x0, p, 8; rv, threaded = true)
            @test length(arrays) == length(rv.arrays)
            @test all(a === b for (a, b) in zip(arrays, rv.arrays))
        end
    end
end

function set_rate!(rates, t0, i, calls, column)
    isnothing(rates) || (rates[i] = t0 + i)
    return nothing
end

TI.TaylorizeIR.order_zero_only(::typeof(set_rate!)) = true

# Count the calls to the specialized method, including those for which
# there are no coefficients to compute.
function (j::TI.TaylorizeIR.Jet)(k, n::Int, ::typeof(set_rate!), rates, t0, i, calls, column)
    calls[i, column] += 1
    iszero(k) && set_rate!(rates, t0, i, calls, column)
    return nothing, n
end

@taylorize function threaded_rates!(dx, x, p, t)
    rates = p.rates
    indices = p.indices
    calls = p.calls
    t0 = constant_term(t)
    Threads.@threads for i in eachindex(indices)
        set_rate!(rates, t0, indices[i], calls, 1)
    end
    # The following two loops must still run at every order.
    Threads.@threads for i in eachindex(x)
        set_rate!(rates, t0, i, calls, 2)
        dx[i] = x[i] * (isnothing(rates) ? 1.0 : rates[i])
    end
    Threads.@threads for i in eachindex(x)
        dx[i] = dx[i] + x[i]^2
        set_rate!(rates, t0, i, calls, 3)
    end
    return nothing
end

@taylorize function empty_threaded_loop!(dx, x, n, t)
    # The name of the function is never used when n is zero.
    Threads.@threads for i in 1:n
        undefined_job!(i)
    end
    dx[1] = x[1]
    return nothing
end

# Each evaluation gives all the coefficients needed in the step. Use
# the original threaded loop, including the two assignments in its body.
function rates!(t0, rates, calls)
    Threads.@threads for i in eachindex(rates)
        rates[i] = t0 + i
        calls[i, 1] += 1
    end
    return rates
end

@order_zero rates! 2

function count_rate!(calls, i)
    calls[i, 2] += 1
    return nothing
end

@order_zero count_rate!

wrong_result!(rates) = copy(rates)
@order_zero wrong_result! 1

@taylorize function variable_rates!(dx, x, p, t)
    rates = rates!(constant_term(t), p.rates, p.calls)
    calls = p.calls
    Threads.@threads for i in eachindex(x)
        count_rate!(calls, i)
        dx[i] = rates[i] * x[i]
    end
    return nothing
end

@testset "Functions evaluated at order zero" begin
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@order_zero rates! 0))
    degree = 8
    x0 = [0.1, 0.2, 0.3]
    p = ThreadedRates(zeros(3), [1, 2, 3], zeros(Int, 3, 2))
    rv = check_coefficients(variable_rates!, x0, p, degree; threaded = true)
    @test_throws ArgumentError rv(0, 0, wrong_result!, p.rates)
    for t0 in (0.5, 1.5)
        args = TI.init_expansions(t0, x0, degree)
        fill!(p.calls, 0)
        TI.jetcoeffs!(Val(variable_rates!), args..., p, rv)
        @test all(==(1), p.calls)
        @test p.rates == t0 .+ p.indices
        # The result of rates! is available at all subsequent orders.
        @test all(i -> args[2][i][degree] ≈ x0[i] * p.rates[i]^degree / factorial(degree),
            eachindex(x0))
    end
end

const matrix_calls = Ref(0)
function time_matrix(t)
    matrix_calls[] += 1
    return [one(t) sin(t); zero(t) one(t)]
end

function time_derivative(a)
    c = zero(a)
    TI.TaylorSeries.differentiate!(c, a)
    return c
end

@order_zero time_matrix::Matrix
@order_zero time_derivative::Taylor1

time_vector(t, n) = [i * t for i in 1:n]
@order_zero time_vector::Vector
@taylorize sum_times(x, n, t) = sum(time_vector(t, n))

@taylorize function matrix_rates!(dx, x, p, t)
    a = p .* one(t)
    b = time_matrix(t)
    r = (inv(a) * time_derivative.(b) + time_derivative.(a)) * x
    for i in sort!(collect(2:-1:1))
        dx[i] = r[i]
    end
    return nothing
end

@testset "Taylor expansions evaluated at order zero" begin
    p = [2.0 0.0; 0.0 1.0]
    x0 = [1.0, 2.0]
    args = TI.init_expansions(0.0, x0, 8)
    rv = TI._allocate_jetcoeffs!(Val(matrix_rates!), args..., p)
    @test_throws ArgumentError rv(0, 0, time_matrix, first(args[2]))
    @test_throws ArgumentError rv(0, 0, inv, hcat(args[2], reverse(args[2])))
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@order_zero time_matrix::Float64))
    for t0 in (0.0, 0.25)
        # A temporary may still contain coefficients from a previous step.
        for a in rv.tmp
            a[1] = 1.0
        end
        t, x, dx = TI.init_expansions(t0, x0, 8)
        matrix_calls[] = 0
        TI.jetcoeffs!(Val(matrix_rates!), t, x, dx, p, rv)
        @test matrix_calls[] == 1
        @test x[1] ≈ 1 - sin(t0) + sin(t)
        @test x[2] == 2
    end

    # The number of entries can change from one step to the next.
    args = TI.init_expansions(0.5, 1.0, 8)
    rv = TI._allocate_jetcoeffs!(Val(sum_times), args..., 2)
    for n in (2, 3, 1)
        t, x = TI.init_expansions(0.5, 1.0, 8)
        TI.jetcoeffs!(Val(sum_times), t, x, n, rv)
        @test x == 1 + sum(1:n) * (t^2 - 0.25) / 2
    end
end

function time_slope(a)
    c = zero(a)
    for k in eachindex(c)
        TI.TaylorSeries.differentiate!(c, a, k)
    end
    return c
end

rotation(t) = [cos(t) -sin(t); sin(t) cos(t)]
const frequency = 2.0
const variable_frequency = Ref(2.0)
const global_rates = ThreadedRates([2.0], [1], zeros(Int, 1, 1))
fixed_rate(t) = [frequency * t]
variable_rate(t) = [variable_frequency[] * t]
global_rate(t) = [global_rates.rates[1] * t]

negate(a) = -a
scale(a, b) = a * b
components(a) = [sin(a), cos(a)]
const cos_pi = cospi

@taylorize function driven!(dx, x, p, t)
    a = components(t)
    dx[1] = negate(t * t) + negate(sin(t)) + a[1] * x[1]
    dx[2] = negate(2 * sin(t)) + scale(cos(t), x[2]) + a[2]
    # Call a function of Base.Math both directly and through a constant.
    dx[3] = sinpi(p * t) + cos_pi(p * t)
    s, c = Base.sincospi(p * t)
    dx[4] = s - c
    sh, ch = TS.sinhcosh(p * t)
    dx[5] = sh + ch
    return nothing
end

@taylorize function forced!(dx, x, p, t)
    dx[1] = time_slope(2 * sin(t)) + time_slope(t^2)
    dx[2] = time_slope(rotation(t)[1, 2])
    return nothing
end

wrapped_slope(a) = time_slope(a)
wave(t) = 2 * sin(t)
qualified_wave(t) = Base.sinpi(frequency * t)

@taylorize function waves!(dx, x, p, t)
    dx[1] = time_slope(2 * sin(t)) - x[1]
    dx[2] = time_slope(wave(t)) - x[2]
    dx[3] = time_slope(rotation(t)[1, 2]) + time_derivative(wave(t)) - x[3]
    dx[4] = time_slope(time_matrix(t)[1, 2]) - x[4]
    dx[5] = time_slope(sinpi(frequency * t)) - x[5]
    dx[6] = time_slope(Base.sinpi(frequency * t)) - x[6]
    # Only the second component needs all the coefficients at order zero.
    s, c = sincospi(frequency * t)
    dx[7] = s + time_slope(c) - x[7]
    dx[8] = time_slope(qualified_wave(t)) - x[8]
    return nothing
end

@taylorize function time_arguments!(dx, x, p, t)
    a = sin(t)
    dx[1] = negate(a) + wrapped_slope(a)
    dx[2] = time_derivative(t * t) + time_slope(fixed_rate(t)[1])
    dx[3] = inv(rotation(t))[1, 1]
    return nothing
end

row(a, i) = [a[i] -a[i]]
replace_first!(a) = (a[1] = a[2]; a)
changed_row(a) = [replace_first!(a)[1] + 1 a[2] + 1]

@taylorize function rows!(dx, x, p, t)
    a = similar(x)
    a[1] = t
    dx[1] = row(a, 1)[1]
    a[2] = Taylor1(3.0, order(t))
    m = changed_row(a)
    dx[2] = a[1] + m[1]
    return nothing
end

@taylorize function shared_array!(dx, x, p, t)
    a = similar(x)
    a[1] = t
    b = same_value(a)
    b[1] = x[1]
    dx[1] = a[1]
    return nothing
end

@testset "Functions of the time evaluated at order zero" begin
    # Ordinary calls use only the current coefficient and do not allocate.
    check_coefficients(driven!, [1.0, 2.0, 0.0, 0.0, 0.0], 0.35, 28; t0 = 0.25)
    args = TI.init_expansions(0.0, [0.0, 0.0], 8)
    rv = TI._allocate_jetcoeffs!(Val(forced!), args..., nothing)
    system = TI.init_expansions(0.0, zeros(3), 8)
    shared = TI._allocate_jetcoeffs!(Val(time_arguments!), system..., nothing)
    # Check constants defined in the module of the equations. A constant
    # reference can still hold a different value at each order.
    j = TI.TaylorizeIR.Jet(args[1], args[3])
    a, n = TI.TaylorizeIR.complete_argument(j, 0, 0, true, fixed_rate, args[1])
    b, n = TI.TaylorizeIR.complete_argument(j, 0, n, true, variable_rate, args[1])
    c, _ = TI.TaylorizeIR.complete_argument(j, 0, n, true, global_rate, args[1])
    @test TI.TaylorizeIR.complete(j, a)
    @test !TI.TaylorizeIR.complete(j, b)
    @test !TI.TaylorizeIR.complete(j, c)
    # Replacing an entry must leave the original references for the next order.
    j = TI.TaylorizeIR.Jet(args[1], args[3])
    v, _ = TI.TaylorizeIR.complete_argument(j, 0, 0, true, pair, args[1])
    v[1] = zero(args[1])
    j.used = 0
    v, _ = TI.TaylorizeIR.complete_argument(j, 1, 0, true, pair, args[1])
    @test v[1] === v[2] === args[1]
    for t0 in (0.0, 0.25)
        t, x, dx = TI.init_expansions(t0, [0.0, 0.0], 8)
        TI.jetcoeffs!(Val(forced!), t, x, dx, nothing, rv)
        @test x[1] ≈ 2 * (sin(t) - sin(t0)) + t^2 - t0^2
        @test x[2] ≈ sin(t0) - sin(t)
        @test_throws ArgumentError rv(0, 0, time_slope, x[2])
        t, x, dx = TI.init_expansions(t0, zeros(3), 8)
        TI.jetcoeffs!(Val(time_arguments!), t, x, dx, nothing, shared)
        @test x[1] ≈ cos(t) - cos(t0) + sin(t) - sin(t0)
        @test x[2] ≈ t^2 - t0^2 + frequency * (t - t0)
        @test x[3] ≈ sin(t) - sin(t0)
    end
    # Keeping a copy of the result of same_value would lose the assignment.
    check_coefficients(shared_array!, [1.0], nothing, 8)
    # The first call reads only the assigned entry. The second changes it
    # through another function at each order.
    t, x, dx = TI.init_expansions(0.0, [0.0, 0.0], 8)
    rv = TI._allocate_jetcoeffs!(Val(rows!), t, x, dx, nothing)
    TI.jetcoeffs!(Val(rows!), t, x, dx, nothing, rv)
    @test x == [t^2 / 2, 7t]
end

@testset "Derivatives of functions of time" begin
    # The time can have real coefficients even when the initial
    # conditions are complex numbers or Taylor polynomials.
    u = only(variables(JetSpace(order = 2, variables = [:u])))
    for q in (1.0, 1.0 + im, 1.0 + u, 1.0 + Taylor1(4))
        x0 = fill(q, 8)
        cache = TI.init_cache(TI.NonDenseOutput(), 0.0, x0, 10, 8, waves!)
        @test cache.parse_eqs === Val(true)
        @test cache.rv isa TI.TaylorizeIR.Jet
        for t0 in (0.0, 0.25)
            args = TI.init_expansions(t0, x0, 8)
            ref = TI.init_expansions(t0, x0, 8)
            TI.jetcoeffs!(Val(waves!), args..., nothing, cache.rv)
            TI.jetcoeffs!(waves!, ref..., similar(ref[2]), nothing)
            @test args[2] ≈ ref[2]
            @test all(args[3][i][k] ≈ ref[3][i][k] for i in eachindex(x0) for k in 0:7)
        end
    end
end

const rate_calls = Ref(0)

function rate_coefficients!(t, rv)
    rate_calls[] += 1
    TI.TaylorSeries.identity!(rv.v0[1], t)
    return nothing
end

function cached_rate!(rates, i, t, ::Taylor1, rv)
    rate_coefficients!(t, rv)
    for k in eachindex(rates[i])
        rates[i][k] = rv.v0[1][k]
    end
    return rates
end

@taylorize function cached_growth!(dx, x, p, t)
    rates = cached_rate!(p.rates, 1, sin(t + 0.5), x[1], p.rv)
    dx[1] = rates[1] * x[1]
    return nothing
end

@taylorize function cached_pair!(dx, x, p, t)
    cached_rate!(p.rates, 1, t, x[1], p.rv)
    cached_rate!(p.rates, 2, sin(t), x[1], p.rv)
    dx[1] = time_slope(p.rates[1]) + time_slope(p.rates[2])
    return nothing
end

function cached_column!(rates, i, t, rv)
    rate_coefficients!(t, rv)
    for j in axes(rates, 1)
        for k in eachindex(rates[j, i])
            rates[j, i][k] = rv.v0[1][k]
        end
    end
    return rates
end

function cached_axis!(rates, t, rv)
    rate_coefficients!(t, rv)
    for i in axes(rates, 1)
        for k in eachindex(rates[i])
            rates[i][k] = rv.v0[1][k]
        end
    end
    return rates
end

function cached_constant!(rates, i, t, rv)
    rate_coefficients!(t, rv)
    for k in eachindex(rates[i])
        rates[i][k] = rv.v0[1][k]
        break
    end
    return rates
end

@testset "Taylor coefficients computed with RetAlloc" begin
    degree = 8
    t, x, dx = TI.init_expansions(0.0, [1.0], degree)
    p = (; rates = [zero(t)], rv = TI.RetAlloc{typeof(t)}())
    push!(p.rv.v0, zero(t))
    rv = TI._allocate_jetcoeffs!(Val(cached_growth!), t, x, dx, p)
    for t0 in (0.0, 0.25)
        t, x, dx = TI.init_expansions(t0, [1.0], degree)
        rate_calls[] = 0
        TI.jetcoeffs!(Val(cached_growth!), t, x, dx, p, rv)
        @test rate_calls[] == 1
        @test p.rates[1] == sin(t + 0.5)
        @test x[1] ≈ exp(cos(t0 + 0.5) - cos(t + 0.5))
        # The dependent variable is not known to all orders.
        @test_throws ArgumentError rv(0, 0, cached_rate!, p.rates, 1, x[1], t, p.rv)
        @test_throws ArgumentError rv(0, 0, cached_rate!, [t], 1, t, x[1], p.rv)
        @test_throws ArgumentError rv(0, 0, cached_rate!, x, 1, t, zero(t), p.rv)
        @test_throws ArgumentError rv(0, 0, cached_rate!, dx, 1, t, zero(t), p.rv)
        @test_throws ArgumentError rv(0, 0, cached_rate!, p.rates, 1, t, x[1], p.rv)
    end

    # Each call writes one expansion. Both are available for differentiation.
    push!(p.rates, zero(t))
    rv = TI._allocate_jetcoeffs!(Val(cached_pair!), t, x, dx, p)
    for t0 in (0.0, 0.25)
        t, x, dx = TI.init_expansions(t0, [1.0], degree)
        rate_calls[] = 0
        TI.jetcoeffs!(Val(cached_pair!), t, x, dx, p, rv)
        @test rate_calls[] == 2
        @test x[1] ≈ 1 + t - t0 + sin(t) - sin(t0)
    end

    j = TI.TaylorizeIR.Jet(t, dx)
    a = [zero(t) for i in 1:2, l in 1:2]
    j(0, 0, cached_column!, a, 1, t, p.rv)
    @test TI.TaylorizeIR.complete(j, a[:, 1])
    @test !any(c -> TI.TaylorizeIR.complete(j, c), a[:, 2])
    j(0, 0, cached_column!, a, 2, t, p.rv)
    @test TI.TaylorizeIR.complete(j, a)
    @test_throws ArgumentError j(0, 0, cached_column!, a, 1, t, p.rv)

    # With linear indexing this loop only writes the first column.
    a = [zero(t) for i in 1:2, l in 1:2]
    j(0, 0, cached_axis!, a, t, p.rv)
    @test TI.TaylorizeIR.complete(j, a[:, 1])
    @test !any(c -> TI.TaylorizeIR.complete(j, c), a[:, 2])
    j(0, 0, cached_column!, a, 2, t, p.rv)
    @test TI.TaylorizeIR.complete(j, a)

    # A single assignment leaves the higher coefficients unknown.
    b = [zero(t), t]
    j(0, 0, cached_constant!, b, 1, t, p.rv)
    @test b[1] == constant_term(t)
    @test !TI.TaylorizeIR.complete(j, b[1])
    @test_throws ArgumentError j(0, 0, cached_rate!, b, 2, t, x[1], p.rv)
    b[2] = b[1]
    @test_throws ArgumentError j(0, 0, cached_rate!, b, 2, t, x[1], p.rv)

    # An operation will write the next coefficient of its result even
    # if another function has stored the expansion in a separate array.
    c, n = j(0, 0, *, x[1], x[1])
    @test !TI.TaylorizeIR.complete(j, c)
    @test_throws ArgumentError j(0, n, cached_rate!, [c], 1, t, x[1], p.rv)
    j.nouter = n
    group = TI.TaylorizeIR.Jet(t, dx, t, j)
    @test_throws ArgumentError group(0, 0, cached_rate!, [c], 1, t, x[1], p.rv)
end

# Obtain the Taylor coefficients at t0 from those at the beginning of the step.
function shift_rate!(y, p, t0)
    a, b = y.coeffs, p.coeffs
    fill!(a, 0.0)
    for k in reverse(eachindex(b))
        for j in lastindex(a):-1:2
            a[j] = a[j-1] + t0 * a[j]
        end
        a[1] = b[k] + t0 * a[1]
    end
    return nothing
end

function update_rate!(p, ind, t0, i)
    shift_rate!(p.rates[i], p.sol.p[ind, i], t0)
    return nothing
end

function temporary_rates(x)
    tmp = similar(x)
    Threads.@threads for i in eachindex(x)
        tmp[i] = -x[i]
    end
    # The new array still contains an expansion used by the loop.
    return Taylor1{Float64}[tmp[1]]
end

@taylorize function local_rate!(dx, x, params, t)
    sol, threaded = params
    rates = threaded ? temporary_rates(x) : [Taylor1(0.0, order(t))]
    p = (; sol, rates)
    update_rate!(p, 1, constant_term(t), 1)
    dx[1] = rates[1] * x[1]
    return nothing
end

@taylorize function local_cache!(dx, x, params, t)
    rv, threaded = params
    # Even a separate array can contain a temporary expansion.
    rates = threaded ? temporary_rates(x) : Taylor1{Float64}[Taylor1(0.0, order(t))]
    cached_rate!(rates, 1, t, x[1], rv)
    dx[1] = rates[1] * x[1]
    return nothing
end

function add_rate!(y, p, t0)
    a, b = y.coeffs, p.coeffs
    a[1] += b[1] + t0 * b[2]
    return nothing
end

@taylorize function solution_rates!(dx, x, p, t)
    t0 = constant_term(t)
    ind, indices = p.ind, p.indices
    if p.threaded
        Threads.@threads for i in eachindex(indices)
            update_rate!(p, ind, t0, indices[i])
        end
    else
        for i in indices
            update_rate!(p, ind, t0, i)
        end
    end
    for i in eachindex(x)
        dx[i] = p.rates[i] * x[i]
    end
    return nothing
end

@testset "Evaluation of a Taylor solution at order zero" begin
    a = [Taylor1([1.0, 2.0]) Taylor1([2.0, -1.0])]
    sol = TaylorSolution([0.0, 1.0], [1.0 2.0; 3.0 1.0], a, nothing)
    x0 = [0.25, 0.5]
    for threaded in (false, true)
        p = (; sol, rates = [Taylor1(8) for _ in x0], ind = 1, indices = [2, 1], threaded)
        rv = check_coefficients(solution_rates!, x0, p, 8; threaded)
        check_coefficients(solution_rates!, x0, p, 8; t0 = 0.5, rv, threaded)
        @test_throws ArgumentError rv(0, 0, update_rate!, p, 1, 0.0, 1)
    end
    # The result depends on the previous value of the destination.
    @test !TI.TaylorizeIR.writes_solution(add_rate!, Float64)

    # The coefficients of the source must be known at order zero, also
    # when using the same auxiliary variables in a subsequent call.
    args = TI.init_expansions(0.0, x0, 8)
    p = (; sol = deepcopy(sol), rates = [Taylor1(8) for _ in x0], ind = 1,
        indices = [2, 1], threaded = false)
    rv = TI._allocate_jetcoeffs!(Val(solution_rates!), args..., p)
    p.sol.p[1, 1] = args[2][1]
    @test_throws ArgumentError TI.jetcoeffs!(Val(solution_rates!), args..., p, rv)

    # The constructor or the threaded loop overwrites the coefficients
    # at each order. Use the default method so the call is repeated as well.
    rv = TI.RetAlloc{Taylor1{Float64}}()
    push!(rv.v0, Taylor1(8))
    output = TI.NonDenseOutput()
    t = 0.01
    for threaded in (false, true), (f, data, expected) in
            ((local_rate!, sol, exp(t + t^2)), (local_cache!, rv, exp(t^2 / 2)))
        p = (data, threaded)
        cache = @test_logs (:warn, r"Unable to use the parsed method") TI.init_cache(
            output, 0.0, [1.0], 100, 8, f, p)
        @test cache.parse_eqs === Val(false)
        result = taylorinteg!(output, f, [1.0], 0.0, t, 1e-14, cache, p)
        @test result.x[end, 1] ≈ expected
    end
end

@taylorize function threaded_rows!(dx, x, p, t)
    a = similar(x)
    Threads.@threads for i in eachindex(x)
        a[i] = t
        dx[i] = row(a, i)[1]
    end
    return nothing
end

@taylorize function threaded_expansions!(dx, x, threaded, t)
    a = similar(x)
    if threaded
        Threads.@threads for i in eachindex(x)
            a[i] = Taylor1(1.0, order(t))
        end
    else
        for i in eachindex(x)
            a[i] = Taylor1(1.0, order(t))
        end
    end
    dx .= x .* evaluate(a, t)
    return nothing
end

@testset "Threaded loops at order zero" begin
    # Each iteration reads only its own entry. The decision to compute a
    # row at order zero must be independent of the other assignments.
    t, x, dx = TI.init_expansions(0.0, [1.0, 2.0], 8)
    parent = TI.TaylorizeIR.Jet(t, dx)
    group = TI.TaylorizeIR.Jet(t, dx, t, parent)
    shared, _ = parent(0, 0, Base.vect, t, t)
    own, _ = group(0, 0, Base.vect, t, t)
    @test TI.TaylorizeIR.complete(parent, shared)
    @test !TI.TaylorizeIR.complete(group, shared)
    @test TI.TaylorizeIR.complete(group, own)
    check_coefficients(threaded_rows!, [1.0, 2.0], nothing, 8; threaded = true)

    # The coefficients needed by evaluate are known after the loop,
    # including when the first threaded call follows a serial one.
    q0 = [0.25, 0.5]
    for threaded in (false, true)
        cache = @test_logs TI.init_cache(Val(false), 0.0, q0, 10, 8,
            threaded_expansions!, threaded)
        @test cache.parse_eqs === Val(true)
        sol = taylorinteg!(Val(false), threaded_expansions!, q0, 0.0, 0.1, 1e-14, cache, true)
        @test sol.x[end, :] ≈ exp(0.1) .* q0
    end

    check_coefficients(empty_threaded_loop!, [0.5], 0, 4; threaded = true)
    degree = 8
    x0 = [0.1, 0.2, 0.3]
    p = ThreadedRates(zeros(3), [3, 1, 2], zeros(Int, 3, 3))
    args = TI.init_expansions(0.0, x0, degree)
    rv = TI._allocate_jetcoeffs!(Val(threaded_rates!), args..., p)
    check_coefficients(threaded_rates!, x0, p, degree; rv, threaded = true)
    arrays = copy(rv.arrays)
    for (t0, rates) in ((0.5, nothing), (1.0, zeros(3)))
        p.rates = rates
        fill!(p.calls, 0)
        check_coefficients(threaded_rates!, x0, p, degree; t0, rv, threaded = true)
        @test all(==(1), p.calls[:, 1])
        @test all(==(degree), p.calls[:, 2:3])
        # The same arrays store the loop bodies for either value of rates.
        @test length(arrays) == length(rv.arrays)
        @test all(a === b for (a, b) in zip(arrays, rv.arrays))
    end
end

# Only the specialized method records the task executing each iteration.
# The order captured before the loop must change even when the task is reused.
record_task(args...) = 0
(j::TI.TaylorizeIR.Jet)(k, n::Int, ::typeof(record_task)) = (k, n)
function (j::TI.TaylorizeIR.Jet)(k, n::Int, ::typeof(record_task), p, i, captured, loop)
    captured == k || error("Incorrect order in the threaded loop")
    Threads.threadpool() === :default || error("Incorrect thread pool in the threaded loop")
    p.tasks[i, k+1, loop] = current_task()
    i == p.fail && k == 2 && error("Failure in the threaded loop")
    return k, n
end

@taylorize function threaded_tasks!(dx, x, p, t)
    if !p.threaded
        for i in eachindex(x)
            dx[i] = sin(x[i]) + x[i]
        end
        return nothing
    end
    k = record_task()
    Threads.@threads :dynamic for i in eachindex(x)
        record_task(p, i, k, 1)
        dx[i] = sin(x[i])
    end
    Threads.@threads for i in eachindex(x)
        record_task(p, i, k, 2)
        dx[i] = dx[i] + x[i]
    end
    return nothing
end

@testset "Reuse of tasks at successive orders" begin
    # One iteration per group, including the case of a single thread.
    nt = Threads.threadpoolsize()
    degree = 8
    x0 = fill(0.25, nt)
    tasks = Array{Task}(undef, nt, degree, 2)
    p = (; tasks, fail = 0, threaded = true)
    # The first threaded call can occur after allocation.
    serial = (; p..., threaded = false)
    args = TI.init_expansions(0.0, x0, degree)
    rv = TI._allocate_jetcoeffs!(Val(threaded_tasks!), args..., serial)
    for fail in unique((1, nt))
        @test_throws "Failure in the threaded loop" TI.jetcoeffs!(
            Val(threaded_tasks!), args..., (; p..., fail), rv)
        # All tasks started by jetcoeffs! must finish even on error.
        @test all(t -> t === current_task() || istaskdone(t), tasks[:, 2, :])
        check_coefficients(threaded_tasks!, x0, p, degree; rv, threaded = true)
        @test (tasks[1, 1, 1] === current_task()) == (Threads.threadpool() === :default)
        for i in 1:nt
            task = tasks[i, 1, 1]
            @test all(t -> t === task, tasks[i, :, :])
            @test task === current_task() || istaskdone(task)
        end
    end
    # On the default thread pool the calling task runs the first group.
    caller = Threads.@spawn :default TI.jetcoeffs!(Val(threaded_tasks!), args..., p, rv)
    fetch(caller)
    @test tasks[1, 1, 1] === caller
    check_coefficients(threaded_tasks!, x0, serial, degree; rv)
end

@static if isdefined(Base, :ScopedValues)
    using Base.ScopedValues: ScopedValue, with
    const rate = ScopedValue(0.5)

    @taylorize function scoped_rate!(dx, x, p, t)
        Threads.@threads for i in eachindex(x)
            dx[i] = rate[] * x[i]
        end
        with(rate => 2.0) do
            Threads.@threads for i in eachindex(x)
                dx[i] += rate[] * x[i]
            end
        end
        return nothing
    end

    @testset "Scoped values in successive threaded loops" begin
        q = [0.25, 0.5]
        output = TI.NonDenseOutput()
        cache = @test_logs TI.init_cache(output, 0.0, q, 10, 8, scoped_rate!, nothing)
        @test cache.parse_eqs === Val(true)
        for pool in (:default, :interactive)
            Threads.threadpoolsize(pool) == 0 && continue
            task = Threads.@spawn pool taylorinteg!(
                output, scoped_rate!, q, 0.0, 0.1, 1e-14, cache, nothing)
            sol = fetch(task)
            @test sol.x[end, :] ≈ exp(0.25) .* q
            @test isnothing(cache.rv.worker_scope)
        end
    end
end

@testset "Threaded loops" begin
    output = TI.NonDenseOutput()
    u, v = variables(JetSpace(order = 2, variables = [:u, :v]))
    for x0 in ([0.25, 0.5], [0.25 + u, 0.5 + v])
        # The same cache can be used with either method of the equations.
        mode = Ref(false)
        rv = check_coefficients(switched!, x0, mode, 12; t0 = 0.0)
        for threaded in (true, false, true)
            mode[] = threaded
            check_coefficients(switched!, x0, mode, 12; t0 = 0.0, rv, threaded)
        end

        cache = @test_logs TI.init_cache(output, 0.0, x0, 100, 12, threaded!, 0.25)
        @test cache.parse_eqs === Val(true)
        @test cache.rv isa TI.TaylorizeIR.Jet
        check_coefficients(threaded!, x0, 0.25, 12; t0 = 0.5, rv = cache.rv, threaded = true)
        sol = taylorinteg!(output, threaded!, x0, 0.0, 0.5, 1e-14, cache, 0.25)
        ref = taylorinteg(threaded!, x0, 0.0, 0.5, 12, 1e-14, 0.25;
            parse_eqs = false, dense = false)
        @test last(sol.t) == 0.5
        @test sol.t == ref.t
        @test sol.x == ref.x
    end

    # Capturing a parameter which can be nothing should not change the
    # type of the number of temporary expansions after the loop.
    p = Ref{Union{Nothing,Vector{Float64}}}([1.0, 0.2])
    x0 = [0.1, 0.5]
    rv = check_coefficients(threaded_parameter!, x0, p, 12; threaded = true)
    t, x, dx = TI.init_expansions(0.0, x0, 12)
    _, n = @inferred rv(0, 0, threaded_parameter!, rv.rhs, x, p, t)
    @test n isa Int

    # Successive calls to the same threaded loop share the array a, but
    # the expansions of the sines must be independent for each i and j.
    x0 = [0.2, -0.7, -0.1, 0.9, 0.5]
    cache = @test_logs TI.init_cache(output, 0.0, x0, 100, 12, threaded_coupled!, 1)
    @test cache.parse_eqs === Val(true)
    @test cache.rv isa TI.TaylorizeIR.Jet
    for n in (5, 1, 3)
        sol = taylorinteg!(output, threaded_coupled!, x0, 0.0, 0.25, 1e-14, cache, n)
        ref = taylorinteg(coupled!, x0, 0.0, 0.25, 12, 1e-14, n; parse_eqs = false)
        @test last(sol.t) == 0.25
        @test sol.t == ref.t
        @test sol.x == ref.x
    end
end

@testset "Type parameters and unsupported operations" begin
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@taylorize x -> x))
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@taylorize x = 1))
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@taylorize f(x, t) = x))
    check_coefficients(many_parameters, 0.3, nothing, 8)
    t, x = TI.init_expansions(0.0, 0.1, 8)
    for f in (read_tail, state_order, unsupported)
        @test_throws ArgumentError TI._allocate_jetcoeffs!(Val(f), t, x, nothing)
    end
    args = TI.init_expansions(0.0, [1.0, 2.0], 8)
    @test_throws ArgumentError TI._allocate_jetcoeffs!(Val(overwrite!), args..., nothing)
    output = TI.NonDenseOutput()
    cache = @test_logs (:warn, r"Unable to use the parsed method") TI.init_cache(
        output, 0.0, 0.1, 100, 8, unsupported)
    @test cache.parse_eqs === Val(false)
    sol = taylorinteg!(output, unsupported, 0.1, 0.0, 0.2, 1e-12, cache, nothing)
    @test last(sol.x) ≈ 0.1 * exp(0.2)
end

@taylorize constant_rate(x, p, t) = p
@taylorize function constant_rate!(dx, x, p, t)
    dx[1] = p
    return nothing
end

@testset "Auxiliary variables for the default method" begin
    # The auxiliary variables can be allocated at order zero, but the
    # order of the derivative differs from the order of the integration.
    p = Taylor1(2.0, 10)
    for (f, x0) in ((constant_rate, 1.0), (constant_rate!, [1.0]))
        args = TI.init_expansions(0.0, x0, 8)
        rv = TI._allocate_jetcoeffs!(Val(f), args..., p)
        @test_throws DimensionMismatch TI.jetcoeffs!(Val(f), args..., p, rv)
        cache = @test_logs (:warn, r"Unable to use the parsed method") TI.init_cache(
            Val(false), 0.0, x0, 100, 8, f, p)
        @test cache.parse_eqs === Val(false)
        @test cache.rv isa TI.RetAlloc
        sol = taylorinteg!(Val(false), f, x0, 0.0, 0.5, 1e-12, cache, p)
        @test last(sol.x) ≈ 2.0
    end
end

@taylorize mixed(x, p, t) = (x + t) / (t + p)

@testset "Complex coefficients" begin
    z = 0.25 + 0.5im
    check_coefficients(linear!, [z], im, 12; t0 = 0.0)
    check_coefficients(power, z, 2, 12; t0 = 0.0)
    check_coefficients(scalar, z, x -> abs2(x) * x, 12; t0 = 0.0)
    check_coefficients(scalar, z, x -> abs(x) * x, 12; t0 = 0.0)
end

@taylorize function reversed!(dx, x, p, t)
    dx[2] = x[1]^2
    dx[1] = t - x[1]
    return (t, x)
end

@taylorize function dependent!(dx, x, p, t)
    dx[2] = dx[1]
    dx[1] = x[1]
    return nothing
end

@taylorize function prescribed!(dx, x, p, t)
    dx[1] = sin(t)
    return nothing
end
@order_zero prescribed!

@testset "Tuples of derivatives" begin
    for T in (Float32, Float64)
        x0 = T[0.25, 0.5]
        t, x, dx = TI.init_expansions(zero(T), x0, 8)
        # The order of the assignments and the return value of the equations
        # do not affect the order of the derivatives.
        rv = check_coefficients(reversed!, x0, nothing, 8)
        rhs, _ = TI.TaylorizeIR.initial_order!(rv, reversed!, x, nothing, t)
        @test rhs isa NTuple{2,Taylor1{T}}
        args = TI.init_expansions(zero(T), x0[1:1], 8)
        @test_throws BoundsError TI._allocate_jetcoeffs!(Val(reversed!), args..., nothing)

        # Use the method of Jet supplied by @order_zero.
        rv = TI._allocate_jetcoeffs!(Val(prescribed!), t, x, dx, nothing)
        rhs, n = TI.TaylorizeIR.initial_order!(rv, prescribed!, x, nothing, t)
        @test rhs === rv.rhs
        @test iszero(n)

        # Only the first derivative is assigned by linear!. The second
        # must use the original value, even if the two entries coincide.
        dx[1][8] = T(3)
        dx[1][0] = T(2)
        dx[2] = dx[1]
        rv = TI._allocate_jetcoeffs!(Val(linear!), t, x, dx, one(T))
        TI.jetcoeffs!(Val(linear!), t, x, dx, one(T), rv)
        @test dx[1][8] == 3
        @test x[2][1] == 2
        @test dx[1][0] == x0[1]
    end

    u = only(variables(JetSpace(order = 2, variables = [:u])))
    for a in (0.25, 0.25 + Taylor1(2), 0.25 + u)
        x0 = [a, zero(a)]
        t, x, dx = TI.init_expansions(0.0, x0, 8)
        rv = check_coefficients(oscillator!, x0, nothing, 8; t0 = 0.0)
        rhs, _ = TI.TaylorizeIR.initial_order!(rv, oscillator!, x, nothing, t)
        @test rhs isa Tuple

        # The second derivative is the first one before the assignment.
        rv = TI._allocate_jetcoeffs!(Val(dependent!), t, x, dx, nothing)
        TI.jetcoeffs!(Val(dependent!), t, x, dx, nothing, rv)
        @test dx[1][0] == a
        @test iszero(x[2][1])
    end
end

@taylorize function four_derivatives!(dx, x, p, t)
    dx[1] = x[2]
    dx[2] = t - x[1]
    dx[3] = x[4]
    dx[4] = -x[3]
    return nothing
end

@taylorize function five_derivatives!(dx, x, p, t)
    dx[1] = x[2]
    dx[2] = t - x[1]
    dx[3] = x[4]
    dx[4] = -x[3]
    dx[5] = x[1] + x[3]
    return nothing
end

@testset "Fixed indices of the derivatives" begin
    u = only(variables(JetSpace(order = 2, variables = [:u])))
    for a in (0.25, 0.25 + Taylor1(4), 0.25 + Taylor1(31), 0.25 + u)
        x0 = [a, 2a, 3a, 4a, 5a, 6a]
        for (f, n) in ((four_derivatives!, 4), (five_derivatives!, 5))
            check_coefficients(f, x0[1:n], nothing, 8; t0 = 0.0)
            (; t, x, dx, rv) = TI.init_expansions(0.0, x0, 8, f)
            rhs, _ = TI.TaylorizeIR.initial_order!(rv, f, x, nothing, t)
            if a isa Taylor1
                @test isempty(rv.tmp)
                D = TI.TaylorizeIR.Derivative{typeof(a)}
                if n == 4
                    @test rhs isa Tuple{eltype(x),D,eltype(x),D}
                else
                    @test rhs isa Vector{D}
                end
            elseif n == 4
                @test rhs isa NTuple{4,eltype(x)}
            else
                @test rhs === rv.rhs
            end

            # The number of assignments can be smaller than the number
            # of dependent variables. Keep the unassigned derivative.
            dx[6][0] = 3a
            TI.jetcoeffs!(Val(f), t, x, dx, nothing, rv)
            @test x[2][2] == (1 - x0[2]) / 2
            @test x[n][1] == (n == 4 ? -x0[3] : x0[1] + x0[3])
            @test x[6][1] == dx[6][0] == 3a

            # Copying the time back to an unassigned entry must not
            # undo the assignment to the first derivative.
            if t isa eltype(dx)
                dx[1] = dx[6] = t
                TI.jetcoeffs!(Val(f), t, x, dx, nothing, rv)
                @test x[6][2] == 0.5
                @test dx[1][0] == x0[2]
                @test dx[2][1] == 1 - x0[2]
            end
        end
    end
end

@taylorize function combinations!(dx, x, indices, t)
    for i in indices
        dx[i] = x[1] + x[i]
        dx[3-i] = -x[i]
    end
    return nothing
end

@taylorize function differences!(dx, x, i, t)
    for j in eachindex(x)
        dx[j] = x[3-j] - x[j]
    end
    dx[i] = x[1]
    return nothing
end

struct AddIndex end
Base.setindex!(x::Vector{<:Taylor1}, v::Taylor1, ::AddIndex) = setindex!(x, x[1] + v, 1)

struct CopyIndex end
Base.getindex(x::Vector{<:Taylor1}, ::CopyIndex) = deepcopy(x[1])
Base.setindex!(x::Vector{<:Taylor1}, v::Taylor1, ::CopyIndex) = setindex!(x, v, 1)

@taylorize function indexed_derivative!(dx, x, idx, t)
    for i in eachindex(x)
        dx[i] = -x[idx]
    end
    dx[idx] = x[1] - x[2]
    return nothing
end

@testset "Sums and differences of dependent variables" begin
    u = Taylor1(4)
    x0 = [0.25 + u, 0.5 - u]
    rv = check_coefficients(combinations!, x0, [1, 2], 8; t0 = 0.0)
    @test isempty(rv.tmp)
    check_coefficients(combinations!, x0, [2, 1], 8; t0 = 0.0, rv = rv)
    check_coefficients(combinations!, x0, [1, 1], 8; t0 = 0.0, rv = rv)

    # The last assignment replaces one of the two differences.
    rv = check_coefficients(differences!, x0, 1, 8; t0 = 0.0)
    @test isempty(rv.tmp)
    check_coefficients(differences!, x0, 2, 8; t0 = 0.0, rv = rv)
    # Integer indices of a different size need no additional arrays.
    check_coefficients(differences!, x0, Int32(1), 8; t0 = 0.0, rv = rv)
    @test length(rv.arrays) == 1

    # A special method of setindex! may replace a saved difference.
    check_coefficients(differences!, x0, CopyIndex(), 8; t0 = 0.0)

    # Another method of setindex! may use the previously assigned difference.
    (; t, x, dx, rv) = TI.init_expansions(0.0, x0, 8, differences!, AddIndex())
    TI.jetcoeffs!(Val(differences!), t, x, dx, AddIndex(), rv)
    @test all(dx[1][k] ≈ x[2][k] for k in 0:7)
    @test all(x[1][k+1] ≈ x[2][k] / (k+1) for k in 0:7)
    # Reuse the same arrays for an assignment which replaces the difference.
    check_coefficients(differences!, x0, CopyIndex(), 8; t0 = 0.0, rv = rv)

    # The copy returned by getindex at order zero has no higher coefficients.
    t, x, dx = TI.init_expansions(0.0, x0, 8)
    rv = TI._allocate_jetcoeffs!(Val(indexed_derivative!), t, x, dx, CopyIndex())
    TI.jetcoeffs!(Val(indexed_derivative!), t, x, dx, CopyIndex(), rv)
    @test all(x[1][k+1] == (x[1][k] - x[2][k]) / (k+1) for k in 0:7)
    @test all(x[2][k+1] == -x[1][k] / (k+1) for k in 0:7)
end

@taylorize function time_derivative!(dx, x, n, t)
    for i in 1:n
        dx[i] = -x[i]
        dx[n+i] = t
    end
    return nothing
end

@taylorize function time_argument!(dx, x, p, t...)
    dx[1] = t[1] - x[1]
    return nothing
end

@taylorize function time_differences!(dx, x, p, t)
    dx[1] = x[2] - t
    dx[2] = t + x[1]
    return nothing
end

@testset "Taylor expansions for jetcoeffs!" begin
    x0 = [0.25 + Taylor1(4), 0.5 - Taylor1(4)]
    check_coefficients(time_argument!, x0[1:1], nothing, 8; t0 = 0.0)

    # Both operands can be the time. The first assignment may change
    # a coefficient of t needed to compute the second derivative.
    rv = check_coefficients(time_differences!, x0, nothing, 8; t0 = 0.0)
    @test isempty(rv.tmp)
    t, x, dx = TI.init_expansions(0.0, x0, 8)
    t[1][2] = 0.5
    saved = deepcopy(t[1])
    dx[1].coeffs[1] = t[1]
    TI.jetcoeffs!(Val(time_differences!), t, x, dx, nothing, rv)
    @test dx[1][1] == x0[1] - saved
    @test dx[2][1] == saved + x0[2]
    @test x[2][2] == dx[2][1] / 2

    # Assigning the time to dx[2] must restore its original coefficient.
    (; t, x, dx, rv) = TI.init_expansions(0.0, x0, 8, time_derivative!, 1)
    dx[1].coeffs[1] = t[1]
    dx[2] = t
    TI.jetcoeffs!(Val(time_derivative!), t, x, dx, 1, rv)
    @test dx[2][1] == 1.0
    @test x[2][2] == 0.5

    for cache in (
        TI.init_expansions(0.0, x0, 8, time_derivative!, 1),
        TI.init_cache(TI.NonDenseOutput(), 0.0, x0, 10, 8, time_derivative!, 1),
    )
        (; t, x, dx, rv) = cache
        @test TI.TaylorizeIR.init_rhs!(rv, x, dx)
        TI.jetcoeffs!(Val(time_derivative!), t, x, dx, 1, rv)
        @test x[2][2] == 0.5
        @test dx[2][1] == 1.0

        # Computing dx[1][0] must not change t[1] before the next order.
        saved = t[1]
        t.coeffs[2] = dx[1][0]
        TI.TaylorSeries.identity!(t[1], 2 * saved)
        @test (@allocated TI.jetcoeffs!(Val(time_derivative!), t, x, dx, 1, rv)) == 0
        @test x[2][2] == 1.0
        @test dx[2][1] == 2.0

        t.coeffs[2] = saved
        @test TI.TaylorizeIR.init_rhs!(rv, x, dx)
        TI.jetcoeffs!(Val(time_derivative!), t, x, dx, 1, rv)
        @test x[2][2] == 0.5
        @test dx[2][1] == 1.0
    end
end

@taylorize function shared_time!(dx, x, p, t)
    dx[1] = x[1]
    dx[2] = sin(t)
    return nothing
end

@taylorize function signed_pair!(dx, x, p, t)
    dx[1] = x[1]
    dx[2] = -x[2]
    return nothing
end

@taylorize function time_product!(dx, x, p, t)
    dx[1] = x[1]
    dx[2] = t * x[2]
    return nothing
end

# A more specific method may supply its own auxiliary variables.
function TI._allocate_jetcoeffs!(
    ::Val{time_product!}, t::Taylor1{T}, x::Vector{Taylor1{T}}, dx::Vector{Taylor1{T}},
    used::Ref{Bool},
) where {T<:Taylor1}
    used[] = true
    return TI.TaylorizeIR.allocate(time_product!, t, x, dx, used)
end

@testset "Specialized auxiliary variables" begin
    q0 = [0.25 + Taylor1(4), 0.5 - Taylor1(4)]
    used = Ref(false)
    TI.init_expansions(0.0, q0, 8, time_product!, used)
    @test used[]
    used[] = false
    cache = TI.init_cache(TI.NonDenseOutput(), 0.0, q0, 10, 8, time_product!, used)
    @test used[]
    @test cache.parse_eqs === Val(true)
end

@testset "Shared coefficients in tuples of derivatives" begin
    # The recursion for sin(t) uses lower coefficients of the time.
    q0 = [0.25, 0.5]
    (; t, x, dx, rv) = TI.init_expansions(0.0, q0, 8, shared_time!)
    rhs, _ = TI.TaylorizeIR.initial_order!(rv, shared_time!, x, nothing, t)
    @test rhs isa Tuple
    dx[1] = t
    TI.jetcoeffs!(Val(shared_time!), t, x, dx, nothing, rv)
    @test x[2][4] == -1 / 24
    @test dx[2][3] == -1 / 6

    # The first assignment must leave the time available for the second.
    (; t, x, dx, rv) = TI.init_expansions(0.0, q0, 8, time_derivative!, 1)
    dx[1] = t
    TI.jetcoeffs!(Val(time_derivative!), t, x, dx, 1, rv)
    @test dx[2][1] == 1.0
    @test x[2][2] == 0.5

    # The second derivative is assigned the time, even when both
    # derivatives share the expansion of t.
    for u in (0.0, Taylor1(4))
        (; t, x, dx, rv) = TI.init_expansions(0.0, q0 .+ u, 8, time_derivative!, 1)
        dx[1] = dx[2] = t
        TI.jetcoeffs!(Val(time_derivative!), t, x, dx, 1, rv)
        @test x[1][1] == -(q0[1] + u)
        @test x[2][2] == 0.5
        @test iszero(dx[2][0])
        @test dx[2][1] == 1.0
    end

    # Save the second derivative last, even if the orders differ.
    for u in (Taylor1(4), only(variables(JetSpace(order = 2, variables = [:u]))))
        q0 = [0.25 + u, 0.5 - u]
        (; t, x, dx, rv) = TI.init_expansions(0.0, q0, 8, signed_pair!)
        @test TI.TaylorizeIR.init_rhs!(rv, x, dx)
        dx[1].coeffs[2] = dx[2][0]
        @test !TI.TaylorizeIR.init_rhs!(rv, x, dx)
        TI.jetcoeffs!(Val(signed_pair!), t, x, dx, nothing, rv)
        @test dx[1][1] === dx[2][0]
        @test dx[2][0] == x[2][1] == -q0[2]
        @test x[1][2] == q0[1] / 2

        # The coefficients may already be shared when allocating the arrays.
        rv = TI._allocate_jetcoeffs!(Val(signed_pair!), t, x, dx, nothing)
        @test !TI.TaylorizeIR.init_rhs!(rv, x, dx)
        TI.jetcoeffs!(Val(signed_pair!), t, x, dx, nothing, rv)
        @test dx[2][0] == -q0[2]
        parsed, rv = TI._determine_parsing!(true, signed_pair!, t, x, dx, nothing)
        @test parsed
        @test !TI.TaylorizeIR.init_rhs!(rv, x, dx)
        @test dx[2][0] == -q0[2]
    end
end

@testset "Shared homogeneous polynomials in the derivatives" begin
    u = variables(JetSpace(order = 2, variables = [:u, :v, :w, :z]))
    q0 = [1.0 + u[1], 2.0 + u[2]]
    (; t, x, dx, rv) = TI.init_expansions(0.0, q0, 3, signed_pair!)
    # Only the terms of degree one share their numerical coefficients.
    saved = dx[1][1][1]
    dx[1][1].coeffs[2] = dx[2][0][1]
    @test !TI.TaylorizeIR.init_rhs!(rv, x, dx)
    TI.jetcoeffs!(Val(signed_pair!), t, x, dx, nothing, rv)
    @test dx[2][0] == x[2][1] == -q0[2]
    dx[1][1].coeffs[2] = saved
    @test TI.TaylorizeIR.init_rhs!(rv, x, dx)

    # The time and a homogeneous polynomial can share the same array.
    (; x, dx, rv) = TI.init_expansions(0.0, q0, 3, time_product!)
    t = Taylor1(dx[1][0][1].coeffs)
    t[1] = 1.0
    @test !TI.TaylorizeIR.init_rhs!(rv, x, dx, t)
    TI.jetcoeffs!(Val(time_product!), t, x, dx, nothing, rv)
    @test x[2][2] == q0[2] / 2
end

@testset "Time expansion for tuples of derivatives" begin
    q0 = [0.25 + Taylor1(4), 0.5 - Taylor1(4)]
    for cache in (
        TI.init_expansions(0.0, q0, 8, oscillator!),
        TI.init_cache(TI.NonDenseOutput(), 0.0, q0, 10, 8, oscillator!),
        TI.init_cache(TI.TimeRangeOutput(0.0:0.1:0.5), q0, 10, 8, oscillator!),
    )
        (; t, x, dx, rv) = cache
        TI.jetcoeffs!(Val(oscillator!), t, x, dx, nothing, rv)
        @test TI.TaylorizeIR.init_rhs!(rv, x, dx)
        saved = t[1]
        t.coeffs[2] = dx[1][0]
        TI.TaylorSeries.identity!(t[1], one(q0[1]))
        TI.jetcoeffs!(Val(oscillator!), t, x, dx, nothing, rv)
        @test !TI.TaylorizeIR.init_rhs!(rv, x, dx)
        @test dx[2][1] == 1 - q0[2]
        @test x[2][2] == (1 - q0[2]) / 2

        # Restoring the original polynomial also restores independent storage.
        t.coeffs[2] = saved
        t[1][0] = 2.0
        TI.jetcoeffs!(Val(oscillator!), t, x, dx, nothing, rv)
        @test TI.TaylorizeIR.init_rhs!(rv, x, dx)
        @test dx[2][1] == 2 - q0[2]
        @test x[2][2] == (2 - q0[2]) / 2
    end
end

@testset "Coefficients of the derivatives" begin
    u = Taylor1(4)
    x0 = [0.25 + u, 0.5 - u]
    indices = [1, 2]
    standalone = check_coefficients(combinations!, x0, indices, 8; t0 = 0.0)
    @test !isnothing(standalone.storage)

    for cache in (
        TI.init_cache(TI.NonDenseOutput(), 0.0, x0, 10, 8, combinations!, indices),
        TI.init_cache(TI.TimeRangeOutput(0.0:0.1:0.5), x0, 10, 8, combinations!, indices),
    )
        (; t, x, dx, rv) = cache
        @test cache.parse_eqs === Val(true)
        @test TI.TaylorizeIR.init_rhs!(rv, x, dx)
        dx[1][8][0] = 3.0
        @test (@allocated TI.jetcoeffs!(Val(combinations!), t, x, dx, indices, rv)) == 0
        @test all(dx[1][k] == -x[2][k] for k in 0:7)
        @test all(dx[2][k] == x[1][k] + x[2][k] for k in 0:7)
        @test dx[1][8] == 3.0

        # Two derivatives may share a coefficient even at different orders.
        # The assignment to the second derivative must be the last one.
        saved = dx[1][1]
        dx[1].coeffs[2] = dx[2][0]
        TI.jetcoeffs!(Val(combinations!), t, x, dx, indices, rv)
        @test dx[1][1] === dx[2][0]
        @test dx[2][0] == x0[1] + x0[2]
        @test x[1][2] == -x[2][1] / 2
        dx[1].coeffs[2] = Taylor1(3)
        @test_throws DimensionMismatch TI.jetcoeffs!(Val(combinations!), t, x, dx, indices, rv)
        dx[1].coeffs[2] = saved

        # Reuse the cache with other expansions, then with the original ones.
        check_coefficients(combinations!, x0, [2, 1], 8; t0 = 0.0, rv)
        TI.jetcoeffs!(Val(combinations!), t, x, dx, indices, rv)
        @test dx[1][1] == -x[2][1]
    end

    # One derivative is a dependent variable and the other is a difference.
    cache = TI.init_cache(TI.NonDenseOutput(), 0.0, x0, 10, 8, differences!, 1)
    TI.jetcoeffs!(Val(differences!), cache.t, cache.x, cache.dx, 1, cache.rv)
    @test all(cache.dx[1][k] == cache.x[1][k] for k in 0:7)
    @test all(cache.dx[2][k] == cache.x[1][k] - cache.x[2][k] for k in 0:7)
end

@taylorize function reversed_loop!(dx, x, indices, t)
    n = length(x)
    for i in indices
        dx[n+1-i] = x[i]
    end
    return nothing
end

@taylorize function previous!(dx, x, n, t)
    for i in n:-1:2
        dx[i] = dx[i-1]
    end
    dx[1] = x[1]
    return nothing
end

@testset "Derivatives assigned in a loop" begin
    u = only(variables(JetSpace(order = 2, variables = [:u])))
    for a in (0.25 + Taylor1(4), 0.25 + u)
        x0 = [a, 2a]
        rv = check_coefficients(reversed_loop!, x0, [1, 2], 8; t0 = 0.0)

        # Two assignments need not replace both entries. Reuse the cache
        # with different indices and a common expansion for the derivatives.
        for indices in ([1, 2], [2, 2], [1], Int[], [2, 1])
            t, x, dx = TI.init_expansions(0.0, x0, 8)
            dx[1][0] = 3a
            dx[1][8] = 5a
            dx[2] = dx[1]
            TI.jetcoeffs!(Val(reversed_loop!), t, x, dx, indices, rv)
            @test x[1][1] == (2 in indices ? 2a : 3a)
            @test x[2][1] == (1 in indices ? a : 3a)
            @test dx[1][8] == 5a
        end

        # Reading dx or passing it to another function requires the
        # original entries to remain available during the computation.
        for (f, p) in ((previous!, 2), (forward_pendula!, 1))
            t, x, dx = TI.init_expansions(0.0, x0, 8)
            rv = TI._allocate_jetcoeffs!(Val(f), t, x, dx, p)
            TI.jetcoeffs!(Val(f), t, x, dx, p, rv)
            @test x[2][1] ≈ (f === previous! ? zero(a) : -sin(a))
        end
    end
end

@testset "Arrays of derivatives" begin
    t = Taylor1(Rational{Int}, 5)
    x = [Taylor1(a, 5) for a in [1.0 2.0; 3.0 4.0]]
    dx = similar(x)
    dx[1] = zero(x[1])
    first_dx = dx[1]
    rv = TI._allocate_jetcoeffs!(Val(independent!), t, x, dx, nothing)
    @test size(rv.rhs) == size(x)
    @test dx[1] === first_dx
    ref = deepcopy(x)
    TI.jetcoeffs!(independent!, t, ref, similar(ref), similar(ref), nothing)
    # The output array need not be the one used to allocate the cache.
    dx = similar(x)
    TI.jetcoeffs!(Val(independent!), t, x, dx, nothing, rv)
    @test x == ref
    @test all(i -> isassigned(dx, i), eachindex(dx))
end

@taylorize function shifted!(dx, x, delay, t)
    a = t + delay
    b = t - delay
    dx[1] = a - x[2]
    dx[2] = x[1] - b
    return nothing
end

@testset "Jet transport with TaylorN" begin
    # The variables and the order of the variational expansion are those
    # of the initial conditions, independent of the default space.
    sp = JetSpace(order = 4, variables = [:u, :v])
    u, v = variables(sp)
    x0 = 0.5 + u
    q0 = [1.3 + u, v]
    output = TI.NonDenseOutput()
    check_coefficients(linear!, [x0], 0.5 + v, 12; t0 = 0.0)
    check_coefficients(phases!, q0, nothing, 12; t0 = 0.25)
    check_coefficients(mixed, x0, 2, 12; t0 = 0.25)
    for a in (x0, -x0)
        check_coefficients(scalar, a, abs, 12; t0 = 0.0)
    end
    t, y = TI.init_expansions(0.0, u, 12)
    @test_throws DomainError TI._allocate_jetcoeffs!(Val(scalar), t, y, abs)
    for p in (-1, -2)
        check_coefficients(power, 2 + u, p, 12; t0 = 0.0)
    end
    # For x' = x^p and x(0) = u, the coefficient of t^2 is proportional to
    # u^(2p-1), which vanishes at order four in u for p ≥ 3.
    for p in (3, 4)
        t, y = TI.init_expansions(0.0, u, 12)
        rv = TI._allocate_jetcoeffs!(Val(power), t, y, p)
        TI.jetcoeffs!(Val(power), t, y, p, rv)
        @test y[1] == u^p
        @test all(iszero, y[2:end])
        @test (@allocated TI.jetcoeffs!(Val(power), t, y, p, rv)) == 0
    end
    for (f, y0, p) in ((power, x0, 2), (pendula!, q0, 1), (shifted!, q0, 0.25))
        cache = @test_logs TI.init_cache(output, 0.0, y0, 100, 12, f, p)
        @test cache.parse_eqs === Val(true)
        @test cache.rv isa TI.TaylorizeIR.Jet
        check_coefficients(f, y0, p, 12; t0 = 0.25, rv = cache.rv)
        sol = taylorinteg!(output, f, y0, 0.0, 0.5, 1e-14, cache, p)
        ref = taylorinteg(f, y0, 0.0, 0.5, 12, 1e-14, p; parse_eqs = false, dense = false)
        @test last(sol.t) == 0.5
        @test sol.t == ref.t
        @test sol.x == ref.x
        @test all(c -> space(c) === sp && order(c) == order(u), sol.x)
        if f === power
            @test last(sol.x) ≈ x0 / (1 - 0.5x0)
            check_coefficients(power, x0, -1.5, 12; t0 = 0.0, rv = cache.rv)
        end
    end

    # A TaylorN parameter is constant with respect to time.
    t, y = TI.init_expansions(0.0, x0, 12)
    rv = TI._allocate_jetcoeffs!(Val(constant_rate), t, y, v)
    tmp = only(rv.tmp)
    TI.jetcoeffs!(Val(constant_rate), t, y, v, rv)
    @test only(rv.tmp) === tmp
    @test y[1] == v
    @test all(iszero, y[2:end])

    # The two derivatives are assigned a dependent variable and a temporary
    # Taylor expansion. Neither may share coefficients with the derivative.
    t, x, dx = TI.init_expansions(0.0, q0, 12)
    rv = TI._allocate_jetcoeffs!(Val(pendula!), t, x, dx, 1)
    # jetcoeffs! computes only orders 0 through 11 of each derivative.
    dx[1][12][1][1] = 2.0
    TI.jetcoeffs!(Val(pendula!), t, x, dx, 1, rv)
    @test dx[1][12][1][1] == 2.0
    @test all(k -> dx[1][k] == x[2][k], 0:11)
    saved = deepcopy(dx)
    TI.TaylorSeries.zero!(x[2][0])
    @test dx[1] == saved[1]
    check_coefficients(pendula!, [0.25 + v, u], 1, 12; t0 = 0.0, rv)
    @test dx[2] == saved[2]

    # A change of variables or of variational order requires a new cache.
    other = JetSpace(order = 4, variables = [:a, :b])
    bad_dx = deepcopy(dx)
    bad_dx[2].coeffs[3] = first(variables(other))
    @test_throws DimensionMismatch TI.jetcoeffs!(Val(pendula!), t, x, bad_dx, 1, rv)
    for q in (variables(other), variables(sp; order = 2))
        args = TI.init_expansions(0.0, q, 12)
        @test_throws DimensionMismatch TI.jetcoeffs!(Val(pendula!), args..., 1, rv)
    end
    # A higher coefficient of the parameter can have a different order.
    p = Taylor1(1.0 + v, 12)
    p.coeffs[4] = first(variables(sp; order = 2))
    @test_throws DimensionMismatch TI._allocate_jetcoeffs!(Val(mixed), t, y, p)
end

@taylorize function forcing!(dx, x, p, t)
    dx[1] = sin(t)
    return nothing
end

@taylorize function modulated!(dx, x, p, t)
    dx[1] = sin(t) * x[1]
    return nothing
end

@taylorize function threaded_modulated!(dx, x, p, t)
    a = sin(t)
    Threads.@threads for i in eachindex(x)
        dx[i] = x[i] * a
    end
    return nothing
end

@taylorize real_time(x, p, t::Taylor1{<:Real}) = sin(t) * x
@taylorize function real_time!(dx, x, p, t::Taylor1{<:Real})
    dx[1] = sin(t) * x[1]
    return nothing
end

@testset "Equations requiring a time with real coefficients" begin
    q = 1 + Taylor1(2)
    for (f, x0) in ((real_time, q), (real_time!, [q]))
        @test_throws ArgumentError taylorinteg(f, x0, 0.0, 0.5, 16, 1e-14)
    end
    sol = taylorinteg(real_time, 1.0, 0.0, 0.5, 16, 1e-14)
    @test last(sol.x) ≈ exp(1 - cos(0.5))
end

@taylorize parameter_rate(x, p, t) = sin(p + 1) * x
@taylorize linear_rate(x, p, t::Taylor1) = (t + p) * x

@testset "Jet transport with Taylor1" begin
    ξ = Taylor1(2)
    q0 = [0.25 + ξ, zero(ξ)]
    check_coefficients(power, q0[1], 2, 12; t0 = 0.0)
    check_coefficients(linear!, q0[1:1], 1 + ξ, 12; t0 = 0.0)
    check_coefficients(forcing!, q0[1:1], nothing, 12; t0 = 0.0)
    rv = check_coefficients(pendula!, q0, 1, 12; t0 = 0.0)
    t, x, dx = TI.init_expansions(0.0, q0, 12)
    TI.jetcoeffs!(Val(pendula!), t, x, dx, 1, rv)
    saved = deepcopy(dx)
    x[2][0][1] = 1.0
    @test dx[1] == saved[1]
    check_coefficients(pendula!, [0.5 + ξ, ξ], 1, 12; t0 = 0.0, rv)
    @test dx[2] == saved[2]
    # A coefficient of a different order requires a new cache.
    bad_time = deepcopy(t)
    bad_time.coeffs[3] = Taylor1(3)
    @test_throws DimensionMismatch TI.jetcoeffs!(Val(pendula!), bad_time, x, dx, 1, rv)
    bad_dx = deepcopy(dx)
    bad_dx[2].coeffs[3] = Taylor1(3)
    @test_throws DimensionMismatch TI.jetcoeffs!(Val(pendula!), t, x, bad_dx, 1, rv)
    x[1].coeffs[3] = Taylor1(3)
    @test_throws DimensionMismatch TI.jetcoeffs!(Val(pendula!), t, x, dx, 1, rv)

    # The order of the initial perturbation can coincide with the order in time.
    output = TI.NonDenseOutput()
    for m in (2, 8)
        ξ = Taylor1(m)
        x0 = [1 + ξ]
        cache = @test_logs TI.init_cache(output, 0.0, x0, 100, 8, modulated!, nothing)
        @test cache.parse_eqs === Val(true)
        rv = cache.rv
        for t0 in (0.0, 0.25)
            check_coefficients(modulated!, x0, nothing, 8; t0, rv)
            t, x, dx = TI.init_expansions(t0, x0, 8)
            TI.jetcoeffs!(Val(modulated!), t, x, dx, nothing, rv)
            h = exp(cos(t0) - cos(t0 + Taylor1(8)))
            @test all(k -> x[1][k] ≈ h[k] * x0[1], 0:8)
            @test (@allocated TI.jetcoeffs!(Val(modulated!), t, x, dx, nothing, rv)) == 0
            # A direct call can also supply the time with real coefficients.
            # The coefficient of order 8 of the derivative is not computed.
            dx[1][8][1] = 2.0
            TI.jetcoeffs!(Val(modulated!), t0 + Taylor1(8), x, dx, nothing, rv)
            @test all(k -> x[1][k] ≈ h[k] * x0[1], 0:8)
            @test all(k -> dx[1][k] ≈ (k + 1) * x[1][k+1], 0:7)
            @test dx[1][8][1] == 2.0
            sol = taylorinteg!(output, modulated!, x0, t0, 1.0, 1e-14, cache, nothing)
            @test sol.x[end, 1] ≈ exp(cos(t0) - cos(1.0)) * x0[1]
        end

        # A function of a parameter is still independent of time.
        check_coefficients(parameter_rate, x0[1], ξ, 8; t0 = 0.0)
        check_coefficients(linear_rate, x0[1], ξ, 8; t0 = 0.0)
        t, y = TI.init_expansions(0.0, x0[1], 8)
        rv = TI._allocate_jetcoeffs!(Val(linear_rate), t, y, ξ)
        TI.jetcoeffs!(Val(linear_rate), t, y, ξ, rv)
        @test y[1] == ξ * x0[1]
        @test y[2] == (1 + ξ^2) * x0[1] / 2
    end

    # Operations on a polynomial parameter use all its coefficients at
    # order zero, including those needed by the auxiliary expansion.
    t, y = TI.init_expansions(0.25, 1 + ξ, 8)
    j = TI._allocate_jetcoeffs!(Val(linear_rate), t, y, ξ)
    p = 1 + ξ
    for (op, args) in ((exp, (ξ,)), (atan, (p,)), (^, (p, -2)), (/, (ξ, p)))
        a, _ = j(0, 0, op, args...)
        @test a ≈ op(args...)
    end
    for (op, args) in ((log, (ξ,)), (asin, (p,)), (^, (ξ, -1)), (/, (1, ξ)))
        @test_throws DomainError j(0, 0, op, args...)
    end
    a, _ = j(0, 0, atan, t, p)
    @test a[0] ≈ atan(t[0] / p)

    # A threaded loop may use an expansion computed outside the loop.
    q = [1 + ξ, 2 - ξ]
    t, x, dx = TI.init_expansions(0.0, q, 8)
    rv = TI._allocate_jetcoeffs!(Val(threaded_modulated!), t, x, dx, nothing)
    TI.jetcoeffs!(Val(threaded_modulated!), t, x, dx, nothing, rv)
    @test all(i -> x[i][2] == q[i] / 2, eachindex(x))
end

@static if VERSION >= v"1.11"
    @taylorize function greedy!(dx, x, p, t)
        Threads.@threads :greedy for i in eachindex(x)
            dx[i] = sin(x[i])
        end
        return nothing
    end

    @testset "Threaded loops with the default method" begin
        output = TI.NonDenseOutput()
        x0 = [0.25, 0.5]
        cache = @test_logs (:warn, r"Unable to use the parsed method") TI.init_cache(
            output, 0.0, x0, 100, 8, greedy!, nothing)
        @test cache.parse_eqs === Val(false)
        sol = taylorinteg!(output, greedy!, x0, 0.0, 0.2, 1e-12, cache, nothing)
        ref = taylorinteg(greedy!, x0, 0.0, 0.2, 8, 1e-12; parse_eqs = false, dense = false)
        @test last(sol.t) == 0.2
        @test sol.t == ref.t
        @test sol.x == ref.x
    end
end

end # module

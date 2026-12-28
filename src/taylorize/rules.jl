# This file is part of the TaylorIntegration.jl package; MIT licensed

"""
    TaylorizeIR.@order_zero f!
    TaylorizeIR.@order_zero f! i

Declare that a call to `f!` computes all the Taylor coefficients at
order zero. Call `f!` with its original arguments, including any
threaded loops in its definition. At the remaining orders return
`nothing`, or the `i`-th argument if `f!` returns that argument.

This applies to all positional methods of `f!`. The arguments needed
for the computation must be known at order zero and the results must
remain available throughout the step.
"""
macro order_zero(f, i = nothing)
    isnothing(i) || (i isa Int && i > 0) ||
        throw(ArgumentError("Expected a positive argument index"))
    result = isnothing(i) ? nothing : :(args[$i])
    return quote
        TaylorizeIR.order_zero_only(::typeof($(esc(f)))) = true
        @inline function (j::Jet)(k, n::Int, op::typeof($(esc(f))), args...)
            value = $result
            if iszero(k)
                op(args...) === value ||
                    throw(ArgumentError("Unexpected return value at order zero"))
            end
            return value, n
        end
    end
end

"""
    order_zero_only(f)

Return `true` only if all the methods of `Jet` for `f` compute all orders
at order zero without using temporary expansions or arrays, and do
nothing at higher orders. By default evaluate `f` at each order.
"""
order_zero_only(f) = false

"""
    is_coefficient(j, a)

Return `true` if `a` is a Taylor polynomial independent of time. In jet
transport with `Taylor1`, the independent variable and the temporary
expansions in time may have the same type and order as a parameter.
A threaded loop can also use the expansions of its enclosing function.
"""
@inline function is_coefficient(j::Jet{T}, a) where {T}
    a isa TaylorN && return true
    T <: Taylor1 && a isa T || return false
    while !isnothing(j)
        (a === j.time || any(x -> x === a, j.times)) && return false
        j = j.parent
    end
    return true
end

"""
    expansion!(j, k, n, a, coefficient = is_coefficient(j, a))

Write the coefficient of order `k` of `a` as a coefficient of the same
type as the dependent variables. This is needed, for example, when a
derivative depends only on the time or is a constant. In a product
with a dependent variable a polynomial parameter is a coefficient,
constant with respect to time.
"""
@inline function expansion!(j::Jet{T}, k, n, a, coefficient = is_coefficient(j, a)) where {T}
    a isa Taylor1{T} && return a, n
    c = temporary!(j, k, n+1)
    if coefficient
        iszero(k) && check_coefficient(j, a)
        TS.identity!(c, a, k)
    elseif a isa Taylor1
        check_order(j, a, k)
        if T <: Taylor1
            TS.zero!(c, k)
            TS.constant_term!(c[k], convert(TS.numtype(c[k]), a[k]))
        else
            TS.identity!(c, a, k)
        end
    elseif T <: TS.AbstractSeries
        TS.zero!(c, k)
        iszero(k) && TS.constant_term!(c[0], convert(TS.numtype(c[0]), a))
    else
        TS.identity!(c, convert(T, a), k)
    end
    return c, n+1
end

"""
    polynomial!(j, k, n, rule, args...)

Compute all the coefficients of an operation on polynomial parameters
at order zero. Keep the result in the constant term of a temporary
expansion so that it is available at the remaining orders.
"""
@inline function polynomial!(j, k, n, rule::F, args...) where {F}
    c = temporary!(j, k, n+1)[0]
    if iszero(k)
        foreach(a -> a isa Taylor1 && check_coefficient(j, a), args)
        for i in eachindex(c)
            rule(c, args..., i)
        end
    end
    return c, n+1
end

# A time expansion may have scalar coefficients even in jet transport.
const Operand{T,S} = Union{Taylor1{T},Taylor1{S},TS.NumberNotSeries,T}

# Use the same in-place operations of TaylorSeries as in parse_eqs.jl.
# Each operation updates the coefficient of order k of its result. An
# assignment to a temporary array may already provide the destination.
for op in (:+, :-, :*, :/)
    rule = getfield(TS, TS._dict_binary_ops[op][1])
    @eval @inline function (j::Jet{T,S})(
        k, n::Int, ::typeof($op), a::Operand{T,S}, b::Operand{T,S};
        dest = nothing,
    ) where {T,S}
        # An operation on the parameters alone requires no Taylor expansion.
        !(a isa Taylor1 || b isa Taylor1) && return ($op(a, b), n)
        if $op === (/) && b isa TS.AbstractSeries &&
                iszero(TS.constant_term(TS.constant_term(b)))
            throw(DomainError(b, "Division requires a nonzero constant term"))
        end
        ca, cb = is_coefficient(j, a), is_coefficient(j, b)
        if T <: Taylor1
            # A function of polynomial parameters is independent of time.
            if (ca || a isa TS.NumberNotSeries) && (cb || b isa TS.NumberNotSeries)
                return polynomial!(j, k, n, $rule, a, b)
            end
            # In t + p both operands can have type T, yet the result
            # depends on both the time and the polynomial parameter.
            mixed = a isa Taylor1 && b isa Taylor1 && (ca || cb)
            U = mixed || a isa Taylor1{T} || b isa Taylor1{T} ? T : S
        else
            U = a isa Union{Taylor1{T},T,Complex} || b isa Union{Taylor1{T},T,Complex} ? T : S
        end
        if U === T && T !== S
            # For nested Taylor1 and for division use the same type of
            # coefficients in both Taylor expansions.
            convert_time = T <: Taylor1 || $op === (/)
            if ca || (convert_time && a isa Taylor1{S})
                a, n = expansion!(j, k, n, a, ca)
            end
            if cb || (convert_time && b isa Taylor1{S})
                b, n = expansion!(j, k, n, b, cb)
            end
        end
        a isa Taylor1 && check_order(j, a, k)
        b isa Taylor1 && check_order(j, b, k)
        c = isnothing(dest) ? temporary!(j, k, n+1, U) : dest
        # For polynomial coefficients the operations on the polynomials can
        # take much longer to compile if repeated at every call site.
        if U <: TS.AbstractSeries
            $rule(c, a, b, k)
        else
            @inline $rule(c, a, b, k)
        end
        if ($op === (+) || $op === (-)) && a isa Taylor1 && b isa Real &&
                iszero(k) && complete(j, a)
            # A time shift only changes the constant term. A delayed
            # evaluation can need the entire expansion at order zero.
            for i in 1:j.degree
                TS.identity!(c, a, i)
            end
            known = U === T ? j.complete : j.shifts
            push!(known, c => false)
        end
        # Products, sums and differences of two expansions do not read
        # lower coefficients of their result. A later sum may reuse c.
        # Keep time shifts and quotients separate.
        if $op === (*) || ($op !== (/) && a isa Taylor1 && b isa Taylor1)
            return (; temporary = c, n = n+1)
        end
        return c, n+1
    end
end

const Temporary = NamedTuple{(:temporary, :n)}

"""
    combine(j, k, n, f, a, b, left, right)

Compute a sum or difference of two expansions. Reuse an operand when it
is a temporary expansion used only once in the same block of operations.
The order of the operations is unchanged, including for `c - (a * b)`.
"""
@inline function combine(j::Jet{T}, k, n, f::F, a, b, left, right) where {T,F}
    if (f === (+) || f === (-)) && a isa Taylor1{T} && b isa Taylor1{T} &&
            (left isa Temporary || right isa Temporary)
        check_order(j, a, k)
        check_order(j, b, k)
        c = left isa Temporary ? a : b
        f === (+) ? TS.add!(c, a, b, k) : TS.subst!(c, a, b, k)
        return (; temporary = c, n)
    end
    return apply(j, k, n, f, a, b)
end

"""
    (j::Jet)(k, n, op, a, b, c, args...)

Compute a sum or product of three or more terms from left to right.
Julia represents `a + b + c` and `a * b * c` as a single call.
"""
@inline function (j::Jet{T,S})(
    k, n::Int, op::Union{typeof(+),typeof(*)},
    a::Operand{T,S}, b::Operand{T,S},
    c::Operand{T,S}, args::Vararg{Operand{T,S},N},
) where {T,S,N}
    ab, m = j(k, n, op, a, b)
    return j(k, m, op, ab, c, args...)
end

"""
    (j::Jet)(k, n, muladd, a, b, c)

Compute the coefficient of order `k` of `a*b + c` using the recursion
relations for multiplication and addition.
"""
@inline function (j::Jet{T,S})(
    k, n::Int, ::typeof(muladd), a::Operand{T,S},
    b::Operand{T,S}, c::Operand{T,S},
) where {T,S}
    if a isa Real && b isa Real
        !(c isa Taylor1) && return (muladd(a, b, c), n)
        # muladd promotes all three arguments before multiplying.
        x, y, _ = promote(a, b, zero(TS.constant_term(c[0])))
        return j(k, n, +, x * y, c)
    end
    ab, m = j(k, n, *, a, b)
    return j(k, m, +, ab, c)
end

# The reciprocal uses the recursion relation for division.
@inline (j::Jet)(k, n::Int, ::typeof(inv), a::Taylor1) =
    j(k, n, /, one(TS.constant_term(a[0])), a)

# These operations need only the Taylor expansion of the result.
for op in (:+, :-, :exp, :expm1, :log, :log1p, :zero, :one, :deg2rad, :rad2deg)
    rule = getfield(TS, TS._dict_unary_ops[op][1])
    @eval @inline function (j::Jet)(k, n::Int, ::typeof($op), a::Taylor1{T}) where {T}
        if $op === log && iszero(TS.constant_term(a[0]))
            throw(DomainError(a[0], "Logarithm requires a nonzero constant term"))
        elseif $op === log1p && TS.constant_term(a[0]) == -1
            throw(DomainError(a[0], "The series for log1p(x) diverges at x = -1"))
        end
        is_coefficient(j, a) && return polynomial!(j, k, n, $rule, a)
        check_order(j, a, k)
        c = temporary!(j, k, n+1, T)
        $rule(c, a, k)
        return c, n+1
    end
end

# These recursions require one auxiliary Taylor expansion.
for op in (:tan, :tanh, :asin, :acos, :atan, :asinh, :acosh, :atanh)
    rule = getfield(TS, TS._dict_unary_ops[op][1])
    msg = "The series for $op(x) diverges at x = ±1"
    @eval @inline function (j::Jet)(k, n::Int, ::typeof($op), a::Taylor1{T}) where {T}
        if $op in (asin, acos, acosh, atanh) && abs(TS.constant_term(a[0])) == 1
            throw(DomainError(a[0], $msg))
        end
        is_coefficient(j, a) && return polynomial!(j, k, n, $rule, a, j.aux[0])
        check_order(j, a, k)
        c = temporary!(j, k, n+1, T)
        $rule(c, a, temporary!(j, k, n+2, T), k)
        return c, n+2
    end
end

# The recursion relations for sine and cosine are coupled. Compute both
# Taylor expansions even if only one of them occurs in the equations.
for (sine, cosine, both, rule) in (
    (sin, cos, sincos, TS.sincos!),
    (sinpi, cospi, sincospi, TS.sincospi!),
    (sinh, cosh, TS.sinhcosh, TS.sinhcosh!),
)
    @eval @inline function (j::Jet)(
        k, n::Int, f::Union{typeof($sine),typeof($cosine),typeof($both)}, a::Taylor1{T},
    ) where {T}
        if is_coefficient(j, a)
            c = temporary!(j, k, n+1)[0]
            s, _ = polynomial!(j, k, n+1, $rule, c, a)
        else
            check_order(j, a, k)
            s, c = temporary!(j, k, n+1, T), temporary!(j, k, n+2, T)
            $rule(s, c, a, k)
        end
        return (f === $sine ? s : f === $cosine ? c : (s, c)), n+2
    end
end

"""
    (j::Jet)(k, n, atan, y, x)

Use the expansion of `atan(y/x)` when the constant term of `x` is nonzero.
As in TaylorSeries, the quadrant affects only the constant term.
"""
@inline function (j::Jet)(k, n::Int, ::typeof(atan), y::Taylor1{T}, x::Taylor1{T}) where {T}
    q, m = j(k, n, /, y, x)
    c, m = j(k, m, atan, q)
    if iszero(k)
        if c[0] isa Taylor1 && T <: Real
            TS.constant_term!(c[0], atan(y[0], x[0]))
        else
            c[0] = atan(y[0], x[0])
        end
    end
    return c, m
end

# In jet transport the sign depends on the constant term of the polynomial.
@inline function (j::Jet)(k, n::Int, ::typeof(abs), a::Taylor1)
    a0 = TS.constant_term(a[0])
    a0 > 0 && return j(k, n, +, a)
    a0 < 0 && return j(k, n, -, a)
    throw(DomainError(a0, "abs(x) is not differentiable at x = 0"))
end

# For real coefficients abs2(a) and a^2 use the same recursion.
@inline (j::Jet)(k, n::Int, ::typeof(abs2),
    a::Taylor1{<:Union{Real,Taylor1{<:Real},TaylorN{<:Real}}}) =
    j(k, n, Base.literal_pow, ^, a, Val(2))

# For complex coefficients use abs2(z) = real(z)^2 + imag(z)^2, as in
# TaylorSeries. The real expansions have the same type as the time.
@inline function (j::Jet{Complex{S},S})(
    k, n::Int, f::Union{typeof(real),typeof(imag)}, a::Taylor1{Complex{S}},
) where {S}
    check_order(j, a, k)
    c = temporary!(j, k, n+1, S)
    c[k] = f(a[k])
    return c, n+1
end

@inline function (j::Jet{Complex{S},S})(
    k, n::Int, ::typeof(abs2), a::Taylor1{Complex{S}},
) where {S}
    x, n = j(k, n, real, a)
    y, n = j(k, n, imag, a)
    xx, n = j(k, n, ^, x, 2)
    yy, n = j(k, n, ^, y, 2)
    return j(k, n, +, xx, yy)
end

@inline function (j::Jet{Complex{S},S})(
    k, n::Int, ::typeof(abs), a::Taylor1{Complex{S}},
) where {S}
    r2, n = j(k, n, abs2, a)
    return j(k, n, sqrt, r2)
end

# Julia writes a power with a literal integer exponent as a call to literal_pow.
@inline function (j::Jet)(
    k, n::Int, ::typeof(Base.literal_pow), ::typeof(^), a::Taylor1, ::Val{N},
) where {N}
    c, m = j(k, n, ^, a, N)
    return N === 2 ? (; temporary = c, n = m) : (c, m)
end

"""
    (j::Jet)(k, n, ^, a, r; dest = nothing)

Compute the coefficient of order `k` of `a^r` for real `r`. The square
uses a shorter recursion relation and requires no auxiliary expansion.
"""
@inline function (j::Jet)(
    k, n::Int, ::typeof(^), a::Taylor1{T}, r::Real; dest = nothing,
) where {T}
    if !(isinteger(r) && r >= 0) && iszero(TS.constant_term(a[0]))
        throw(DomainError(a[0], "Power requires a nonzero constant term"))
    end
    is_coefficient(j, a) && return polynomial!(j, k, n, TS.pow!, a, j.aux[0], r)
    check_order(j, a, k)
    c = isnothing(dest) ? temporary!(j, k, n+1, T) : dest
    if T <: TS.NumberNotSeries && r == 2
        @inline TS.sqr!(c, a, zero(T), k)
        return c, n+1
    end
    if iszero(TS.constant_term(a[0]))
        # The recursion for a^r divides by the leading coefficient. In jet
        # transport that coefficient can be nonzero with zero constant term.
        # In this case compute the integer power by successive squaring.
        if !(T <: AbstractFloat) && r > 2
            m = Int(r)
            b = a
            n += 1  # reserve c for the last product
            # Read the binary digits of m after the leading one.
            for i in (ndigits(m, base = 2)-2):-1:1
                b, n = j(k, n, *, b, b)
                if isodd(m >> i)
                    b, n = j(k, n, *, b, a)
                end
            end
            if isodd(m)
                b, n = j(k, n, *, b, b)
                TS.mul!(c, b, a, k)
            else
                TS.mul!(c, b, b, k)
            end
            return c, n
        end
    end
    # The auxiliary expansion must have the same coefficient type as a.
    aux = j.aux
    if !(aux isa Taylor1{T})
        aux = temporary!(j, k, n+2, T)
        n += 1
    end
    # Inlining helps scalar arithmetic. For jet transport let TaylorSeries
    # choose the recursion, including that for the square.
    if T <: AbstractFloat
        @inline TS.pow!(c, a, aux, r, k)
    elseif T <: TaylorN && r isa Integer && r < 0
        # As in TaylorSeries, use the real power recurrence for negative
        # exponents. The integer power of a TaylorN uses repeated squaring.
        TS.pow!(c, a, aux, float(r), k)
    else
        TS.pow!(c, a, aux, r, k)
    end
    return c, n+1
end

@inline (j::Jet)(k, n::Int, ::typeof(sqrt), a::Taylor1) = j(k, n, ^, a, 0.5)

# Only the constant term is available at every order of the recursion.
@inline (j::Jet)(k, n::Int, ::typeof(TS.constant_term), a::Taylor1) = (a[0], n)
(j::Jet)(k, n::Int, ::Union{typeof(getproperty),typeof(getfield),typeof(getindex)}, a::Taylor1, i) =
    throw(ArgumentError("Use constant_term to inspect a Taylor expansion"))

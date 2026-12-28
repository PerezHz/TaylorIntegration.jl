# This file is part of the TaylorIntegration.jl package; MIT licensed

# Use the same in-place operations of TaylorSeries as in parse_eqs.jl.
# Each operation updates the coefficient of order k of its result. An
# assignment to a temporary array may already provide the destination.
for op in (:+, :-, :*, :/)
    rule = getfield(TS, TS._dict_binary_ops[op][1])
    @eval @inline function (j::Jet{T})(
        k, n::Int, ::typeof($op), a::Union{Taylor1{T},Real}, b::Union{Taylor1{T},Real};
        dest = nothing,
    ) where {T}
        # An operation on the parameters alone requires no Taylor expansion.
        a isa Real && b isa Real && return ($op(a, b), n)
        a isa Taylor1 && check_order(j, a)
        b isa Taylor1 && check_order(j, b)
        if $op === (/) && b isa Taylor1 && iszero(b[0])
            throw(DomainError(b[0], "Division requires a nonzero constant term"))
        end
        c = isnothing(dest) ? temporary!(j, k, n+1) : dest
        @inline $rule(c, a, b, k)
        if ($op === (+) || $op === (-)) && a isa Taylor1 && b isa Real &&
                iszero(k) && complete(j, a)
            # A time shift only changes the constant term. A delayed
            # evaluation can need the entire expansion at order zero.
            copyto!(c.coeffs, 2, a.coeffs, 2, j.degree)
            push!(j.complete, c => false)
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
        check_order(j, a)
        check_order(j, b)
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
@inline function (j::Jet{T})(
    k, n::Int, op::Union{typeof(+),typeof(*)},
    a::Union{Taylor1{T},Real}, b::Union{Taylor1{T},Real},
    c::Union{Taylor1{T},Real}, args::Vararg{Union{Taylor1{T},Real},N},
) where {T,N}
    ab, m = j(k, n, op, a, b)
    return j(k, m, op, ab, c, args...)
end

"""
    (j::Jet)(k, n, muladd, a, b, c)

Compute the coefficient of order `k` of `a*b + c` using the recursion
relations for multiplication and addition.
"""
@inline function (j::Jet{T})(
    k, n::Int, ::typeof(muladd), a::Union{Taylor1{T},Real},
    b::Union{Taylor1{T},Real}, c::Union{Taylor1{T},Real},
) where {T}
    if a isa Real && b isa Real
        c isa Real && return (muladd(a, b, c), n)
        # muladd promotes all three arguments before multiplying.
        x, y, _ = promote(a, b, zero(T))
        return j(k, n, +, x * y, c)
    end
    ab, m = j(k, n, *, a, b)
    return j(k, m, +, ab, c)
end

# The reciprocal uses the recursion relation for division.
@inline (j::Jet{T})(k, n::Int, ::typeof(inv), a::Taylor1{T}) where {T} =
    j(k, n, /, one(T), a)

# These operations need only the Taylor expansion of the result.
for op in (:+, :-, :exp, :expm1, :log, :log1p, :zero, :one, :abs, :deg2rad, :rad2deg)
    rule = getfield(TS, TS._dict_unary_ops[op][1])
    @eval @inline function (j::Jet{T})(k, n::Int, ::typeof($op), a::Taylor1{T}) where {T}
        check_order(j, a)
        if $op === log && iszero(a[0])
            throw(DomainError(a[0], "Logarithm requires a nonzero constant term"))
        elseif $op === log1p && a[0] == -1
            throw(DomainError(a[0], "The series for log1p(x) diverges at x = -1"))
        end
        c = temporary!(j, k, n+1)
        $rule(c, a, k)
        return c, n+1
    end
end

# These recursions require one auxiliary Taylor expansion.
for op in (:tan, :tanh, :asin, :acos, :atan, :asinh, :acosh, :atanh)
    rule = getfield(TS, TS._dict_unary_ops[op][1])
    msg = "The series for $op(x) diverges at x = ±1"
    @eval @inline function (j::Jet{T})(k, n::Int, ::typeof($op), a::Taylor1{T}) where {T}
        check_order(j, a)
        if $op in (asin, acos, acosh, atanh) && abs(a[0]) == 1
            throw(DomainError(a[0], $msg))
        end
        c = temporary!(j, k, n+1)
        $rule(c, a, temporary!(j, k, n+2), k)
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
    @eval @inline function (j::Jet{T})(
        k, n::Int, f::Union{typeof($sine),typeof($cosine),typeof($both)}, a::Taylor1{T},
    ) where {T}
        check_order(j, a)
        s, c = temporary!(j, k, n+1), temporary!(j, k, n+2)
        $rule(s, c, a, k)
        return (f === $sine ? s : f === $cosine ? c : (s, c)), n+2
    end
end

"""
    (j::Jet)(k, n, atan, y, x)

Use the expansion of `atan(y/x)` when the constant term of `x` is nonzero.
As in TaylorSeries, the quadrant affects only the constant term.
"""
@inline function (j::Jet{T})(k, n::Int, ::typeof(atan), y::Taylor1{T}, x::Taylor1{T}) where {T}
    q, m = j(k, n, /, y, x)
    c, m = j(k, m, atan, q)
    iszero(k) && (c[0] = atan(y[0], x[0]))
    return c, m
end

# For real coefficients abs2(a) and a^2 use the same recursion.
@inline (j::Jet)(k, n::Int, ::typeof(abs2), a::Taylor1) =
    j(k, n, Base.literal_pow, ^, a, Val(2))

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
@inline function (j::Jet{T})(
    k, n::Int, ::typeof(^), a::Taylor1{T}, r::Real; dest = nothing,
) where {T}
    check_order(j, a)
    c = isnothing(dest) ? temporary!(j, k, n+1) : dest
    if r == 2
        @inline TS.sqr!(c, a, zero(T), k)
        return c, n+1
    end
    if iszero(a[0]) && !(isinteger(r) && r >= 0)
        throw(DomainError(a[0], "Power requires a nonzero constant term"))
    end
    # For scalar coefficients the recursion for a^r uses the previous
    # coefficients of a and c only. The auxiliary expansion can be shared.
    @inline TS.pow!(c, a, j.aux, r, k)
    return c, n+1
end

@inline (j::Jet)(k, n::Int, ::typeof(sqrt), a::Taylor1) = j(k, n, ^, a, 0.5)

# Only the constant term is available at every order of the recursion.
@inline (j::Jet)(k, n::Int, ::typeof(TS.constant_term), a::Taylor1) = (a[0], n)
(j::Jet)(k, n::Int, ::Union{typeof(getproperty),typeof(getfield),typeof(getindex)}, a::Taylor1, i) =
    throw(ArgumentError("Use constant_term to inspect a Taylor expansion"))

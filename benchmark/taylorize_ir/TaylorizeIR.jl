# This file is part of the TaylorIntegration.jl package; MIT licensed

module TaylorizeIR

using IRTools: @dynamo, IR, recurse!
import TaylorIntegration as TI
using TaylorIntegration: Taylor1, order
const TS = TI.TaylorSeries

# All calls in the equations of motion share this cursor. Each evaluation of a
# primitive, including each iteration of a loop, has its own Taylor expansion.
mutable struct Jet{T}
    k::Int
    next::Int
    const degree::Int
    const tmp::Vector{Taylor1{T}}
    const rhs::Vector{Taylor1{T}}
end

# A new path through the equations may require more space at the next step.
@noinline function grow!(j::Jet{T}) where {T}
    iszero(j.k) || error("The number of Taylor expansions changed within a step")
    push!(j.tmp, Taylor1(zero(T), j.degree))
    return last(j.tmp)
end

@inline function temporary!(j::Jet)
    i = j.next += 1
    i > length(j.tmp) && return grow!(j)
    return @inbounds j.tmp[i]
end

# The mutating TaylorSeries methods assume that their inputs have enough
# coefficients, including when a Taylor expansion is passed as a parameter.
@inline function check_order(j, a::Taylor1)
    order(a) == j.degree || throw(DimensionMismatch("Inconsistent Taylor orders"))
end

# Primitive rules update just the k-th coefficient. Leave scalar arithmetic
# (including operations on the parameters) to Julia.
for op in (:+, :-, :*, :/)
    rule = getfield(TS, TS._dict_binary_ops[op][1])
    @eval @inline function (j::Jet{T})(::typeof($op), a::Union{Taylor1{T},Real},
            b::Union{Taylor1{T},Real}) where {T}
        a isa Real && b isa Real && return $op(a, b)
        a isa Taylor1 && check_order(j, a)
        b isa Taylor1 && check_order(j, b)
        if $op === (/) && b isa Taylor1 && iszero(b[0])
            throw(DomainError(b[0], "Division requires a nonzero constant term"))
        end
        c = temporary!(j)
        $rule(c, a, b, j.k)
        return c
    end
end

for op in (:+, :-, :exp, :log, :zero, :one)
    rule = getfield(TS, TS._dict_unary_ops[op][1])
    @eval @inline function (j::Jet{T})(::typeof($op), a::Taylor1{T}) where {T}
        check_order(j, a)
        if $op === log && iszero(a[0])
            throw(DomainError(a[0], "Logarithm requires a nonzero constant term"))
        end
        c = temporary!(j)
        $rule(c, a, j.k)
        return c
    end
end

@inline function (j::Jet{T})(f::Union{typeof(sin),typeof(cos),typeof(sincos)},
        a::Taylor1{T}) where {T}
    check_order(j, a)
    s, c = temporary!(j), temporary!(j)
    TS.sincos!(s, c, a, j.k)
    return f === sin ? s : f === cos ? c : (s, c)
end

@inline (j::Jet)(::typeof(Base.literal_pow), ::typeof(^), a::Taylor1, ::Val{N}) where {N} =
    j(^, a, N)

@inline function (j::Jet{T})(::typeof(^), a::Taylor1{T}, r::Real) where {T}
    check_order(j, a)
    c = temporary!(j)
    if r == 2
        TS.sqr!(c, a, zero(T), j.k)
    else
        if iszero(a[0]) && !(isinteger(r) && r >= 0)
            throw(DomainError(a[0], "Power requires a nonzero constant term"))
        end
        TS.pow!(c, a, temporary!(j), r, j.k)
    end
    return c
end

@inline (j::Jet)(::typeof(sqrt), a::Taylor1) = j(^, a, 0.5)

# Preserve indexing, iteration and scalar calculations. Recurse into user
# methods with the original argument types, including typed helper functions.
@dynamo function (j::Jet)(args...)
    ir = IR(args...)
    ir === nothing && return
    mod = ir.meta.method.module
    if mod === TS
        msg = "No Taylor coefficient rule for $(ir.meta.method.name)"
        return :(throw(ArgumentError($msg)))
    end
    (mod === Base || mod === Core) && return
    return recurse!(ir)
end

# The pass only knows the coefficients through order k.
@inline (j::Jet)(::typeof(TS.constant_term), a::Taylor1) = a[0]
(j::Jet)(::Union{typeof(getproperty),typeof(getfield),typeof(getindex)}, a::Taylor1, i) =
    throw(ArgumentError("Use constant_term to inspect a Taylor expansion"))

# A numeric right hand side must have the same order as the state, even
# though all its coefficients of positive order vanish.
@inline function (j::Jet{T})(::typeof(setindex!), rhs::AbstractVector{Taylor1{T}},
        v::Union{Real,Taylor1{T}}, i::Int) where {T}
    rhs === j.rhs || throw(ArgumentError("Only the derivatives may be updated"))
    v isa Taylor1 && return setindex!(rhs, v, i)
    a = temporary!(j)
    TS.identity!(a, convert(T, v), j.k)
    return setindex!(rhs, a, i)
end

# Evaluate the equations once at order zero to allocate the Taylor expansions.
function allocate(f::F, t, x::Taylor1{T}, params) where {F,T}
    j = Jet(0, 0, order(t), Taylor1{T}[], Taylor1{T}[])
    j(f, x, params, t)
    return j
end

function allocate(f::F, t, x, dx, params) where {F}
    j = Jet(0, 0, order(t), empty(dx), similar(dx))
    j(f, j.rhs, x, params, t)
    return j
end

# Scalar integration currently dispatches on RetAlloc. Keep this experimental
# workspace local to this module, including the fallback used at initialization.
@inline function TI.__jetcoeffs!(::Val{P}, f::F, t, x::Taylor1, params, j::Jet) where {P,F}
    return P ? TI.jetcoeffs!(Val(f), t, x, params, j) : TI.jetcoeffs!(f, t, x, params)
end

# Different steps may follow different branches. Within one step the same
# sequence of operations must be evaluated at every order.
@inline function check_count(j, count)
    iszero(j.k) || j.next == count || error("The number of Taylor expansions changed within a step")
    return j.next
end

function coefficients!(f::F, t, x, params, j) where {F}
    check_order(j, t)
    check_order(j, x)
    count = 0
    for k in 0:j.degree-1
        j.k, j.next = k, 0
        dx = j(f, x, params, t)
        count = check_count(j, count)
        if dx isa Real
            x[k+1] = k == 0 ? dx : zero(dx)
        else
            check_order(j, dx)
            TI.solcoeff!(x, dx, k + 1)
        end
    end
    return nothing
end

function coefficients!(f::F, t, x, dx, params, j) where {F}
    # The RHS may refer to x or to a temporary. Keep the entries of dx distinct.
    rhs = j.rhs
    check_order(j, t)
    indices = eachindex(x, dx, rhs)
    for i in indices
        check_order(j, x[i])
        check_order(j, dx[i])
    end
    count = 0
    for k in 0:j.degree-1
        j.k, j.next = k, 0
        j(f, rhs, x, params, t)
        count = check_count(j, count)
        @inbounds for i in indices
            check_order(j, rhs[i])
            TS.identity!(dx[i], rhs[i], k)
            TI.solcoeff!(x[i], dx[i], k + 1)
        end
    end
    return nothing
end

"""
    TaylorizeIR.@taylorize expr

Define the equations of motion and the corresponding methods of
`TaylorIntegration.jetcoeffs!` and `TaylorIntegration._allocate_jetcoeffs!`.
Only the name and argument list are needed at macro expansion time.
"""
macro taylorize(ex)
    parts = Dict{Symbol,Any}()
    TI._capture_fn_args_body!(ex, parts)
    f = esc(parts[:fname])
    n = length(parts[:fnargs])
    n in (3, 4) || throw(ArgumentError("Expected three or four arguments"))
    args = n == 3 ? (:(x::Taylor1{T}),) :
        (:(x::AbstractVector{Taylor1{T}}), :(dx::AbstractVector{Taylor1{T}}))
    vars = n == 3 ? (:x,) : (:x, :dx)
    return quote
        $(esc(ex))
        function TI._allocate_jetcoeffs!(::Val{$f}, t::Taylor1{T}, $(args...),
                params) where {T<:AbstractFloat}
            return allocate($f, t, $(vars...), params)
        end
        function TI.jetcoeffs!(::Val{$f}, t::Taylor1{T}, $(args...), params,
                rv::Jet{T}) where {T<:AbstractFloat}
            return coefficients!($f, t, $(vars...), params, rv)
        end
    end
end

end # module

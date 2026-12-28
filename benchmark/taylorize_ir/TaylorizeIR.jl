# This file is part of the TaylorIntegration.jl package; MIT licensed

module TaylorizeIR

import IRTools
using IRTools: @dynamo, IR
import TaylorIntegration as TI
using TaylorIntegration: Taylor1, order
const TS = TI.TaylorSeries

# The cache holds the Taylor expansions used by the equations. The order k
# and the offset n in tmp are local to a call, including calls inside loops.
mutable struct Jet{T}
    const degree::Int
    const tmp::Vector{Taylor1{T}}
    const aux::Taylor1{T}
    const rhs::Vector{Taylor1{T}}
    const arrays::Vector{Array}
    const lastwrite::Vector{Int}
    used::Int
    # Index the arrays by identity for assignments inside helpers.
    const owned::Base.IdSet{Array}
    # Expansions known to all orders and whether they are still available
    # as initial conditions for a nested call to jetcoeffs!.
    const complete::Vector{Pair{Taylor1{T},Bool}}
    time::Taylor1{T}
end

Jet(t, rhs::Vector{Taylor1{T}}) where {T} =
    Jet(order(t), Taylor1{T}[], zero(t), rhs, Array[], Int[], 0, Base.IdSet{Array}(),
        Pair{Taylor1{T},Bool}[], t)

# A new path through the equations may require more space at the next step.
@noinline function grow!(j::Jet{T}) where {T}
    push!(j.tmp, Taylor1(zero(T), j.degree))
    return last(j.tmp)
end

@inline function temporary!(j::Jet, k, i)
    iszero(k) && i > length(j.tmp) && return grow!(j)
    return j.tmp[i]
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
    @eval @inline function (j::Jet{T})(k, n::Int, ::typeof($op), a::Union{Taylor1{T},Real},
            b::Union{Taylor1{T},Real}; dest=nothing) where {T}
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

# Only a temporary used once in the same block may be overwritten. The
# order of the operations is unchanged, including for c - (a * b).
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

# Julia lowers a + b + c and a * b * c to a single call.
@inline function (j::Jet{T})(k, n::Int, op::Union{typeof(+),typeof(*)},
        a::Union{Taylor1{T},Real}, b::Union{Taylor1{T},Real},
        c::Union{Taylor1{T},Real}, args::Vararg{Union{Taylor1{T},Real},N}) where {T,N}
    ab, m = j(k, n, op, a, b)
    return j(k, m, op, ab, c, args...)
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(muladd), a::Union{Taylor1{T},Real},
        b::Union{Taylor1{T},Real}, c::Union{Taylor1{T},Real}) where {T}
    if a isa Real && b isa Real
        c isa Real && return (muladd(a, b, c), n)
        # muladd promotes all three arguments before multiplying.
        x, y, _ = promote(a, b, zero(T))
        return j(k, n, +, x * y, c)
    end
    ab, m = j(k, n, *, a, b)
    return j(k, m, +, ab, c)
end

@inline (j::Jet{T})(k, n::Int, ::typeof(inv), a::Taylor1{T}) where {T} =
    j(k, n, /, one(T), a)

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

for (sine, cosine, both, rule) in ((sin, cos, sincos, TS.sincos!),
        (sinpi, cospi, sincospi, TS.sincospi!), (sinh, cosh, TS.sinhcosh, TS.sinhcosh!))
    @eval @inline function (j::Jet{T})(k, n::Int,
            f::Union{typeof($sine),typeof($cosine),typeof($both)}, a::Taylor1{T}) where {T}
        check_order(j, a)
        s, c = temporary!(j, k, n+1), temporary!(j, k, n+2)
        $rule(s, c, a, k)
        return (f === $sine ? s : f === $cosine ? c : (s, c)), n+2
    end
end

# As in TaylorSeries, the quadrant affects only the constant term.
@inline function (j::Jet{T})(k, n::Int, ::typeof(atan), y::Taylor1{T}, x::Taylor1{T}) where {T}
    q, m = j(k, n, /, y, x)
    c, m = j(k, m, atan, q)
    iszero(k) && (c[0] = atan(y[0], x[0]))
    return c, m
end

# For real coefficients abs2(a) and a^2 use the same recursion.
@inline (j::Jet)(k, n::Int, ::typeof(abs2), a::Taylor1) =
    j(k, n, Base.literal_pow, ^, a, Val(2))

@inline function (j::Jet)(k, n::Int, ::typeof(Base.literal_pow), ::typeof(^), a::Taylor1,
        ::Val{N}) where {N}
    c, m = j(k, n, ^, a, N)
    return N === 2 ? (; temporary = c, n = m) : (c, m)
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(^), a::Taylor1{T}, r::Real;
        dest=nothing) where {T}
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

# Inline at the call site so that offsets propagate through nested calls.
@inline apply(j, k, n, f::F, args...) where {F} = @inline j(k, n, f, args...)

# Julia lowers calls with splatted arguments to _apply_iterate.
@inline function (j::Jet)(k, n::Int, ::typeof(Core._apply_iterate), iter, f, args...)
    return Core._apply_iterate(iter, apply, (j, k, n, f), args...)
end

include("arrays.jl")
include("nested.jl")

# Preserve indexing, iteration and scalar calculations. Recurse into user
# methods with the original argument types, including typed helper functions.
@dynamo function (j::Jet)(args...)
    meta = IRTools.meta(Tuple{args[3:end]...})
    if meta === nothing || meta.method.module in (Base, Core)
        call = Expr(:call, [:(args[$i]) for i in 3:length(args)]...)
        return quote
            $(Expr(:meta, :inline))
            ($call, args[2])
        end
    end
    if meta.method.module === TS
        msg = "No Taylor coefficient rule for $(meta.method.name)"
        return :(throw(ArgumentError($msg)))
    end
    ir = IR(meta)
    f = first(IRTools.arguments(ir))
    # Turn f(args...) into (value, n) = apply(j, k, n, f, args...). A local
    # variable lets Julia propagate constant offsets and carry the offset
    # over loop iterations and branches without changing their control flow.
    n = IRTools.Slot(gensym(:offset), Int)
    start = IRTools.argument!(ir; at=1)
    k = IRTools.argument!(ir; at=1)
    pushfirst!(ir, Expr(:(=), n, start))

    # Look for v = f(x, y) immediately followed by a[i] = v. Count uses
    # of a other than reading its elements. Passing a to a helper or
    # assigning at a second site prevents the use of a[i] as a destination.
    uses = IRTools.Inner.usecounts(ir)
    array_uses = copy(uses)
    fields = Dict{IRTools.Variable,QuoteNode}()
    targets = Dict{IRTools.Variable,Tuple{IRTools.Variable,Any,IRTools.Variable}}()
    for block in IRTools.blocks(ir)
        rhs = nothing
        for (v, st) in block
            if IRTools.isexpr(st.expr, :call)
                op = st.expr.args
                if op[1] === GlobalRef(Core, :getfield) && length(op) == 3 &&
                        op[2] === f && op[3] isa QuoteNode && isconcretetype(args[3]) &&
                        !ismutabletype(args[3])
                    fields[v] = op[3]
                elseif op[1] === GlobalRef(Base, :getindex) && length(op) == 3 && op[2] isa IRTools.Variable
                    array_uses[op[2]] -= 1
                elseif op[1] === GlobalRef(Base, :setindex!) && length(op) == 4 &&
                        op[2] isa IRTools.Variable && rhs !== nothing && op[3] === rhs &&
                        op[4] isa Union{Int,IRTools.Variable} && op[4] !== rhs && !haskey(uses, v)
                    targets[rhs] = (op[2], op[4], v)
                end
            end
            rhs = v
        end
    end
    results = Dict{IRTools.Variable,IRTools.Variable}()
    checked = Dict{QuoteNode,IRTools.Variable}()
    for (v, st) in ir
        IRTools.isexpr(st.expr, :call) || continue
        operands = st.expr.args
        # Type construction needs no Taylor coefficients. Splatting the
        # arguments through apply can lose the type of a closure when
        # it captures many variables.
        operands[1] === GlobalRef(Core, :apply_type) && continue
        # Core operations such as getfield already have inline methods.
        # Going through apply here can lose the type of the offset inside
        # a function with captured variables.
        core = operands[1] isa GlobalRef && operands[1].mod === Core
        call = core ? Expr(:call, IRTools.self, k, n, operands...) :
            Expr(:call, apply, IRTools.self, k, n, operands...)
        if length(operands) == 3 && haskey(targets, v) &&
                array_uses[targets[v][1]] == 1 && haskey(results, targets[v][1])
            a, i, assignment = targets[v]
            call = Expr(:call, assign_binary!, IRTools.self, k, n, results[a], i, operands...)
            ir[assignment] = nothing
        elseif length(operands) == 3 && operands[1] isa GlobalRef &&
                operands[1].name in (:+, :-)
            left, right = map((operands[2], operands[3])) do x
                if haskey(results, x) && uses[x] == 1 &&
                        IRTools.block(ir, x) == IRTools.block(ir, v)
                    return results[x]
                end
            end
            if !isnothing(left) || !isnothing(right)
                call = Expr(:call, combine, IRTools.self, k, n, operands..., left, right)
            end
        elseif operands[1] === GlobalRef(Base, :setindex!) && length(operands) >= 3 &&
                haskey(results, operands[2])
            # Only assignments need to know where the array came from.
            # Helpers still receive the array itself.
            if haskey(fields, operands[2])
                # A captured array is the same on each iteration of the loop.
                field = fields[operands[2]]
                ok = get!(checked, field) do
                    pushfirst!(ir, Expr(:call, writable, IRTools.self, f, field))
                end
                call = Expr(:call, assign_captured!, IRTools.self, k, n, ok, operands[2:end]...)
            else
                call = Expr(:call, assign!, IRTools.self, k, n, results[operands[2]],
                    operands[3:end]...)
            end
        end
        pair = insert!(ir, v, call)
        results[v] = pair
        insert!(ir, v, Expr(:(=), n, Expr(:call, Core.getfield, pair, 2)))
        ir[v] = Expr(:call, Core.getfield, pair, 1)
    end
    for b in IRTools.blocks(ir), br in IRTools.branches(b)
        IRTools.isreturn(br) || continue
        br.args[1] = push!(b, Expr(:call, Core.tuple, br.args[1], n))
    end
    return ir
end

# The pass only knows the coefficients through order k.
@inline (j::Jet)(k, n::Int, ::typeof(TS.constant_term), a::Taylor1) = (a[0], n)
(j::Jet)(k, n::Int, ::Union{typeof(getproperty),typeof(getfield),typeof(getindex)}, a::Taylor1, i) =
    throw(ArgumentError("Use constant_term to inspect a Taylor expansion"))

# Evaluate the equations once at order zero to allocate the Taylor expansions.
function allocate(f::F, t, x::Taylor1{T}, params) where {F,T}
    j = Jet(t, Taylor1{T}[])
    j(0, 0, f, x, params, t)
    return j
end

function allocate(f::F, t, x, dx, params) where {F}
    j = Jet(t, copy(dx))
    j(0, 0, f, j.rhs, x, params, t)
    return j
end

# Scalar integration currently dispatches on RetAlloc. Keep this experimental
# workspace local to this module, including the fallback used at initialization.
@inline function TI.__jetcoeffs!(::Val{P}, f::F, t, x::Taylor1, params, j::Jet) where {P,F}
    return P ? TI.jetcoeffs!(Val(f), t, x, params, j) : TI.jetcoeffs!(f, t, x, params)
end

# Different steps may follow different branches. Within one step the same
# sequence of operations must be evaluated at every order.
@inline function check_count(k, n, count)
    iszero(k) || n == count || error("The number of Taylor expansions changed within a step")
    return n
end

function coefficients!(f::F, t, x, params::P, j) where {F,P}
    check_order(j, t)
    j.time = t
    empty!(j.complete)
    check_order(j, x)
    count = (0, 0)
    for k in 0:j.degree-1
        j.used = 0
        dx, n = j(k, 0, f, x, params, t)
        count = check_count(k, (n, j.used), count)
        if dx isa Real
            x[k+1] = k == 0 ? dx : zero(dx)
        else
            check_order(j, dx)
            TI.solcoeff!(x, dx, k + 1)
        end
    end
    return nothing
end

function coefficients!(f::F, t, x, dx, params::P, j) where {F,P}
    # The RHS may refer to x or to a temporary. Keep the entries of dx distinct.
    rhs = j.rhs
    check_order(j, t)
    j.time = t
    empty!(j.complete)
    indices = eachindex(x, dx, rhs)
    for i in indices
        check_order(j, x[i])
        check_order(j, dx[i])
        rhs[i] = dx[i]
    end
    # Separate the first evaluation, which may grow tmp, from the remaining
    # orders. Only the latter are repeated in the inner loop.
    iszero(j.degree) && return nothing
    j.used = 0
    _, n = j(0, 0, f, rhs, x, params, t)
    count = (n, j.used)
    for i in indices
        check_order(j, rhs[i])
        TI.solcoeff!(x[i], rhs[i], 1)
    end
    for k in 1:j.degree-1
        j.used = 0
        _, n = @inline j(k, 0, f, rhs, x, params, t)
        check_count(k, (n, j.used), count)
        @inbounds for i in indices
            check_order(j, rhs[i])
            TI.solcoeff!(x[i], rhs[i], k + 1)
        end
    end
    # Only the coefficients of orders 0 through degree-1 have been computed.
    for i in indices
        copyto!(dx[i].coeffs, 1, rhs[i].coeffs, 1, j.degree)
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
        function TI.jetcoeffs!(::Val{$f}, t::Taylor1{T}, $(args...), params::P,
                rv::Jet{T}) where {T<:AbstractFloat,P}
            return coefficients!($f, t, $(vars...), params, rv)
        end
    end
end

end # module

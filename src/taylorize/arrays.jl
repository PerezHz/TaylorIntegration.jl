# This file is part of the TaylorIntegration.jl package; MIT licensed

# Temporary arrays

"""
    workspace!(j, k, dims, S=Taylor1{T})

Return the next temporary array of dimensions `dims` and element type `S`.
Each call, including successive calls in a loop, uses a different array.
Only at order zero can the number or dimensions of the arrays change.
"""
@inline function workspace!(
    j::Jet{T}, k, dims::NTuple{N,Int}, ::Type{S} = Taylor1{T},
) where {T,N,S}
    i = j.used += 1
    if i <= length(j.arrays)
        a = j.arrays[i]
        a isa Array{S,N} && size(a) == dims && return a
    end
    iszero(k) || error("The number or dimensions of the arrays changed within a step")
    return grow!(j, i, dims, S)
end

"""
    grow!(j, i, dims, S)

Allocate or replace the `i`-th temporary array at order zero.
"""
@noinline function grow!(j, i, dims, ::Type{S}) where {S}
    a = Array{S}(undef, dims)
    if i > length(j.arrays)
        push!(j.arrays, a)
        push!(j.lastwrite, 0)
    else
        delete!(j.owned, j.arrays[i])
        j.arrays[i] = a
    end
    push!(j.owned, a)
    return a
end

# Only the methods which obtain an array from workspace! return a named tuple.
# An array constructed with undef can retain its entries between orders.
const Uninitialized = NamedTuple{(:workspace, :n, :slot, :direct)}
const Workspace = Union{Uninitialized,NamedTuple{(:workspace, :n)}}

"""
    uninitialized!(j, k, n, dims)

Return a temporary array together with the number `n` of Taylor expansions
used so far and the index `slot` of the array in `j.arrays`. The value of
`direct` indicates whether the entries assigned at order zero can be used
directly at the remaining orders.
"""
@inline function uninitialized!(j, k, n, dims)
    workspace = workspace!(j, k, dims)
    slot = j.used
    iszero(k) && (j.lastwrite[slot] = 0)
    return (; workspace, n, slot, direct = j.lastwrite[slot] > 0)
end

"""
    (j::Jet)(k, n, A, undef, dims...)
    (j::Jet)(k, n, similar, a, dims...)

Use a temporary array for `A(undef, dims...)` or `similar(a, dims...)`.
The dimensions can also be given in a tuple. For `similar(a)`, use
the dimensions of `a`.
"""
@inline function (j::Jet{T})(
    k, n::Int, A::Type{<:Array{Taylor1{T}}}, ::UndefInitializer, dims::Dims,
) where {T}
    return j(k, n, A, undef, dims...)
end

@inline function (j::Jet{T})(
    k, n::Int, ::Type{Array{Taylor1{T}}}, ::UndefInitializer, dims::Vararg{Int,N},
) where {T,N}
    return uninitialized!(j, k, n, dims)
end

@inline function (j::Jet{T})(
    k, n::Int, ::Type{Array{Taylor1{T},N}}, ::UndefInitializer, dims::Vararg{Int,N},
) where {T,N}
    return uninitialized!(j, k, n, dims)
end

@inline function (j::Jet{T})(
    k, n::Int, ::typeof(similar), a::AbstractArray{Taylor1{T}}, dims::Vararg{Int,N},
) where {T,N}
    return uninitialized!(j, k, n, N == 0 ? size(a) : dims)
end

@inline function (j::Jet{T})(
    k, n::Int, ::typeof(similar), a::AbstractArray{Taylor1{T}}, dims::Dims,
) where {T}
    return uninitialized!(j, k, n, dims)
end

# Assignments

"""
    assign!(j, k, n, result, v, I...)

Assign `v` to the element with indices `I` of the array returned in `result`.
For a temporary array the destination is known. In all other cases the
method for `setindex!` checks the destination before the assignment.
"""
@inline assign!(j, k, n, result, v, I...) =
    apply(j, k, n, setindex!, result[1], v, I...)

@inline assign!(j, k, n, result::Workspace, v, I...) =
    store!(j, k, n, result.workspace, v, I...)

"""
    assign_binary!(j, k, n, result, i, f, a, b)

Compute `v = f(a, b)`, assign it to the `i`-th element of the array in
`result` and return `v` and the updated `n`. For a temporary array with
a single assignment to each element, the Taylor expansion assigned at
order zero can be used as the destination of the operation.
"""
@inline function assign_binary!(j, k, n, result, i, f::F, a, b) where {F}
    if result isa Uninitialized && iszero(k)
        j.lastwrite[result.slot] = -1
    end
    v, n = apply(j, k, n, f, a, b)
    _, n = assign!(j, k, n, result, v, i)
    return v, n
end

@inline function assign_binary!(
    j::Jet{T}, k, n, result::Uninitialized, i::Int,
    f::Union{typeof(+),typeof(-),typeof(*),typeof(/),typeof(^)},
    a::Union{Taylor1{T},Real}, b::Union{Taylor1{T},Real},
) where {T}
    dest = result.workspace
    # Only real powers of a Taylor expansion and arithmetic involving at
    # least one Taylor expansion admit a destination.
    if (a isa Real && b isa Real) || (f === (^) && b isa Taylor1)
        iszero(k) && (j.lastwrite[result.slot] = -1)
        return assign_binary!(j, k, n, (; workspace = dest, n), i, f, a, b)
    end
    if result.direct
        c = dest[i]
    else
        c = temporary!(j, k, n+1)
        dest[i] = c
        # An assignment inside a loop can write to the same element twice.
        # Strictly increasing indices exclude this case.
        if iszero(k)
            last = j.lastwrite[result.slot]
            j.lastwrite[result.slot] = 0 <= last < i ? i : -1
        end
    end
    return j(k, n, f, a, b; dest = c)
end

"""
    writable(j, a)
    writable(j, a, i)
    writable(j, f, name, i)

Return `true` if the array `a` or the field `name` of `f` is the vector
of derivatives or a temporary array allocated by `workspace!`.
When given an index `i`, save the array in `j.captured[i]` for the
remaining orders of the step.
"""
@inline function writable(j, a)
    a === j.rhs && return true
    while !isnothing(j)
        a in j.owned && return true
        j = j.parent
    end
    return false
end

"""
    check_destination(j, a)

Check that `a` is the vector of derivatives, a temporary array or a view
of either of them. The equations of motion must leave the dependent
variables and the parameters unchanged.
"""
@inline function check_destination(j, a)
    writable(j, parent(a)) && return
    throw(ArgumentError("Only the derivatives and temporary arrays may be updated"))
end

# An immutable function can capture an array used throughout a loop.
# Successive orders of a threaded loop usually write to the same arrays.
# Different functions can use the same index i. Check the array itself
# before reusing the result of a previous call.
@inline function writable(j::Jet{T}, f::F, name, i) where {T,F}
    isdefined(f, name) || return false
    a = getfield(f, name)
    a isa Array{Taylor1{T}} || return false
    isassigned(j.captured, i) && j.captured[i] === a && return true
    return writable(j, a, i)
end

# Keep the check separate from the loop for each captured array.
@noinline function writable(j, a, i)
    writable(j, a) || return false
    i > length(j.captured) && resize!(j.captured, i)
    j.captured[i] = a
    return true
end

"""
    assign_captured!(j, k, n, checked, a, v, I...)

Assign an entry of an array captured by a function. If `writable` has
already identified the destination, reuse this information in the loop.
"""
@inline function assign_captured!(j, k, n, checked, a, v, I...)
    checked || return apply(j, k, n, setindex!, a, v, I...)
    # The operation may have updated the expansion assigned at order
    # zero. Avoid writing the same entry of the shared array again.
    if !iszero(k) && v isa Taylor1 && I isa Tuple{Int}
        i = only(I)
        isassigned(a, i) && a[i] === v && return a, n
    end
    return assign!(j, k, n, (; workspace = a, n), v, I...)
end

"""
    (j::Jet)(k, n, setindex!, a, v, I...)

Check the destination of `a[I...] = v` before storing the result.
This includes assignments to a range of indices.
"""
@inline function (j::Jet{T})(
    k, n::Int, ::typeof(setindex!), a::AbstractArray{Taylor1{T}}, v, I::Vararg{Any,N},
) where {T,N}
    check_destination(j, a)
    return store!(j, k, n, a, v, I...)
end

"""
    store!(j, k, n, a, v, I...)

Store `v` in `a[I...]` and return `a` and the updated `n`. For a real number
use a constant Taylor expansion of the same order as the dependent variables.
"""
@inline function store!(j::Jet, k, n, a, v, I::Vararg{Any,N}) where {N}
    # An array of functions of time can have a different coefficient
    # type from the dependent variables. Keep references to its entries.
    if v isa Number && !(v isa eltype(a))
        v, n = expansion!(j, k, n, v)
    end
    return setindex!(a, v, I...), n
end

# Initialized arrays and slices

# Sorting a vector of indices uses no Taylor expansions. Keep the temporary
# arrays of the sorting algorithm local to Base.Sort.
@inline (j::Jet)(k, n::Int, f::Union{typeof(sort),typeof(sort!)}, a::Vector{<:Integer}) =
    (f(a), n)

"""
    (j::Jet)(k, n, zeros, S, dims...)
    (j::Jet)(k, n, ones, S, dims...)
    (j::Jet)(k, n, fill, v, dims...)

Initialize a temporary array with zeros, ones or the Taylor expansion `v`.
As in `fill`, all entries in the last case refer to the same expansion.
"""
@inline function (j::Jet{T})(
    k, n::Int, f::Union{typeof(zeros),typeof(ones)}, ::Type{Taylor1{T}}, dims::Vararg{Int,N},
) where {T,N}
    a = workspace!(j, k, dims)
    v = f === zeros ? zero(TS.numtype(j.time)) : one(TS.numtype(j.time))
    for i in eachindex(a)
        _, n = store!(j, k, n, a, v, i)
    end
    return (; workspace = a, n)
end

@inline function (j::Jet{T})(
    k, n::Int, f::Union{typeof(zeros),typeof(ones)}, S::Type{Taylor1{T}}, dims::Dims,
) where {T}
    return j(k, n, f, S, dims...)
end

@inline function (j::Jet{T})(
    k, n::Int, ::typeof(fill), v::Taylor1{T}, dims::Vararg{Int,N},
) where {T,N}
    return (; workspace = fill!(workspace!(j, k, dims), v), n)
end

@inline (j::Jet{T})(k, n::Int, ::typeof(fill), v::Taylor1{T}, dims::Dims) where {T} =
    j(k, n, fill, v, dims...)

"""
    (j::Jet)(k, n, Base.vect, a, rest...)

Construct a vector of Taylor expansions in a temporary array. Restore
the entries at each order. In particular, both entries of `[a, a]`
refer to the same expansion.
"""
@inline function (j::Jet{T,S})(
    k, n::Int, ::typeof(Base.vect), a::Taylor1{U}, rest::Vararg{Taylor1{U},N},
) where {T,S,U<:Union{T,S},N}
    v = workspace!(j, k, (N + 1,), typeof(a))
    v[1] = a
    for i in eachindex(rest)
        v[i+1] = rest[i]
    end
    return (; workspace = v, n)
end

"""
    (j::Jet)(k, n, copy, a)
    (j::Jet)(k, n, getindex, a, I...)

Copy the entries of `a` or a slice of `a` to a temporary array. For a
single element return the corresponding expansion directly.
"""
@inline function (j::Jet{T,S})(
    k, n::Int, ::typeof(copy), a::AbstractArray{Taylor1{U}},
) where {T,S,U<:Union{T,S}}
    return (; workspace = copyto!(workspace!(j, k, size(a), eltype(a)), a), n)
end

@inline function (j::Jet{T})(
    k, n::Int, ::typeof(getindex), a::AbstractVector{Taylor1{T}},
    r::Union{Colon,AbstractUnitRange{Int}},
) where {T}
    return j(k, n, copy, view(a, r))
end

@inline function (j::Jet{T})(
    k, n::Int, ::typeof(getindex), a::AbstractMatrix{Taylor1{T}},
    i::Union{Int,Colon,AbstractUnitRange{Int}}, l::Union{Int,Colon,AbstractUnitRange{Int}},
) where {T}
    i isa Int && l isa Int && return (a[i,l], n)
    return j(k, n, copy, view(a, i, l))
end

# Broadcasting

const BC = Base.Broadcast

"""
    (j::Jet)(k, n, Base.Broadcast.broadcasted, f, args...)

Keep the expression for the dotted call `f.(args...)`. Evaluate the
individual terms when the result is assigned to an array.
"""
@inline (j::Jet)(k, n::Int, ::typeof(BC.broadcasted), f::F, args::Vararg{Any,N}) where {F,N} =
    (BC.broadcasted(f, args...), n)

"""
    broadcast_value(j, k, n, x, i)

Return the value of `x` at index `i` and the updated `n`. For a dotted
call, use the same recursion relations as for the corresponding scalar call.
"""
@inline broadcast_value(j, k, n, x, i) = (BC._broadcast_getindex(x, i), n)
@inline function broadcast_value(j::Jet{T}, k, n, b::BC.Broadcasted, i) where {T}
    args, m = broadcast_args(j, k, n, b.args, i)
    result = apply(j, k, m, b.f, args...)
    # A constant matrix A is often written as A .* one(t). Its derivative
    # can require the next coefficient already at order zero.
    if b.f === (*) && args isa Union{Tuple{Real,Taylor1{T}},Tuple{Taylor1{T},Real}}
        if iszero(k) && complete(j, args)
            c = result[1]
            for l in 1:j.degree
                TS.mul!(c, args..., l)
            end
            push!(j.complete, c => false)
        end
        # A scalar dotted product can be followed by an addition. Keep
        # the complete expansion separate from the sum.
        return result[1], result[2]
    end
    return result
end

"""
    broadcast_args(j, k, n, args, i)

Evaluate the arguments of a dotted call at index `i`, taking into account
the temporary expansions used by each argument.
"""
@inline broadcast_args(j, k, n, ::Tuple{}, i) = ((), n)
@inline function broadcast_args(j, k, n, args::Tuple, i)
    x, m = broadcast_value(j, k, n, first(args), i)
    xs, m = broadcast_args(j, k, m, Base.tail(args), i)
    return (x, xs...), m
end

"""
    (j::Jet)(k, n, Base.Broadcast.materialize!, dest, bc)
    (j::Jet)(k, n, Base.Broadcast.materialize, bc)

Evaluate a dotted expression `bc` in the array `dest` or in a temporary
array of the corresponding dimensions and element type.
"""
@inline function (j::Jet{T})(
    k, n::Int, ::typeof(BC.materialize!),
    dest::AbstractArray{<:Union{Taylor1{T},Real}}, bc::BC.Broadcasted,
) where {T}
    check_destination(j, dest)
    b = BC.instantiate(BC.Broadcasted(bc.style, bc.f, bc.args, axes(dest)))
    # Overlapping views may require a copy of the source.
    expr = BC.preprocess(dest, b)
    for i in CartesianIndices(dest)
        v, n = broadcast_value(j, k, n, expr, i)
        if eltype(dest) <: Real
            dest[i] = v
        else
            _, n = store!(j, k, n, dest, v, i)
        end
    end
    return dest, n
end

@inline function (j::Jet{T})(
    k, n::Int, ::typeof(BC.materialize!), dest::AbstractArray{<:Union{Taylor1{T},Real}}, a,
) where {T}
    return j(k, n, BC.materialize!, dest, BC.broadcasted(identity, a))
end

@inline function (j::Jet{T})(
    k, n::Int, ::typeof(BC.materialize), bc::BC.Broadcasted{<:BC.DefaultArrayStyle},
) where {T}
    b = BC.instantiate(bc)
    ndims(b) == 0 && return broadcast_value(j, k, n, b, CartesianIndex())
    # Infer the element type without constructing an array for a scalar argument.
    R = Base.promote_op(getindex, typeof(b), CartesianIndex{ndims(b)})
    isconcretetype(R) && R <: Union{Taylor1{T},Real} ||
        throw(ArgumentError("Unsupported broadcast result type $R"))
    dest = workspace!(j, k, size(b), R)
    return j(k, n, BC.materialize!, dest, b)
end

# Matrix operations

# Use the same temporary arrays as in A .+ B and A .- B. The two
# matrices must have the same size, including dimensions of length one.
@inline function (j::Jet{T})(
    k, n::Int, f::Union{typeof(+),typeof(-)}, a::Matrix{Taylor1{T}}, b::Matrix{Taylor1{T}},
) where {T}
    size(a) == size(b) || throw(DimensionMismatch("Inconsistent matrix dimensions"))
    return j(k, n, BC.materialize, BC.broadcasted(f, a, b))
end

# Use the methods of LinearAlgebra for other matrix products.
@inline (j::Jet)(k, n::Int, f::typeof(*), a::AbstractMatrix,
    b::AbstractVecOrMat) = (f(a, b), n)

"""
    (j::Jet)(k, n, *, a::Matrix, b::VecOrMat)

Compute the coefficient of order `k` of each entry of `a * b`. Reserve
one Taylor expansion per entry and accumulate the products as in
`TaylorSeries.matmul!`. If one factor is constant, only the coefficient
of order `k` of the other factor is needed.
"""
function (j::Jet{T})(
    k, n::Int, ::typeof(*),
    a::Union{Matrix{T},Matrix{Taylor1{T}}},
    b::Union{VecOrMat{T},VecOrMat{Taylor1{T}}},
) where {T<:AbstractFloat}
    eltype(a) === T && eltype(b) === T && return (a * b, n)
    size(a, 2) == size(b, 1) || throw(DimensionMismatch("Inconsistent matrix dimensions"))
    for x in a
        x isa Taylor1 && check_order(j, x, k)
    end
    for x in b
        x isa Taylor1 && check_order(j, x, k)
    end
    c = workspace!(j, k, (size(a, 1), Base.tail(size(b))...))
    for col in axes(c, 2), row in axes(c, 1)
        n += 1
        z = temporary!(j, k, n)
        z[k] = zero(T)
        @inbounds for l in axes(a, 2)
            x, y = a[row, l], b[l, col]
            if x isa T
                z[k] += x * y[k]
            elseif y isa T
                z[k] += x[k] * y
            else
                TS.muladd!(z, x, y, k)
            end
        end
        c[row, col] = z
    end
    return (; workspace = c, n)
end

"""
    (j::Jet)(k, n, inv, a::Matrix{<:Taylor1})

Compute the inverse of `a` once per step when all the coefficients are
known at order zero. The zeros outside the diagonal of the inverse of
a diagonal matrix may have order zero. Give these entries the same
order as the original expansions.
"""
function (j::Jet{T})(k, n::Int, ::typeof(inv), a::Matrix{Taylor1{T}}) where {T}
    return at_order_zero(j, k, n, Matrix, a) do a
        b = inv(a)
        for i in eachindex(b)
            if iszero(order(b[i])) && iszero(b[i])
                b[i] = zero(a[i])
            end
        end
        return b
    end
end

# Sums and products

"""
    reduce_terms(j, k, n, f, op, a, lo, hi, block)

Compute the sum or product of `f(a[i])` for `lo ≤ i ≤ hi`. Use the same
order of operations as `Base.mapreduce`, splitting the interval in two
when the number of terms exceeds `block`.
"""
function reduce_terms(j, k, n, f::F, op::G, a, lo, hi, block) where {F,G}
    if hi - lo >= block
        mid = lo + ((hi - lo) >> 1)
        x, n = reduce_terms(j, k, n, f, op, a, lo, mid, block)
        y, n = reduce_terms(j, k, n, f, op, a, mid+1, hi, block)
        s, n = j(k, n, op, x, y)
        return s, n
    end
    s, n = apply(j, k, n, f, a[lo])
    # The first term may be an entry of a. Start reusing storage only
    # after an addition has produced a new temporary expansion.
    reuse = false
    for i in lo+1:hi
        v, n = apply(j, k, n, f, a[i])
        if op === (+) && reuse && v isa typeof(s)
            check_order(j, v, k)
            TS.add!(s, s, v, k)
        else
            result = j(k, n, op, s, v)
            s, n = result
            reuse = result isa Temporary
        end
    end
    return s, n
end

"""
    (j::Jet)(k, n, mapreduce, f, op, a)
    (j::Jet)(k, n, reduce, op, a)
    (j::Jet)(k, n, sum, [f,] a)
    (j::Jet)(k, n, prod, [f,] a)

Return the sum or product over all elements of `a` and the updated `n`.
If `f` is given, apply it to each element before adding or multiplying.
"""
@inline function (j::Jet{T})(
    k, n::Int, ::typeof(mapreduce), f::F,
    op::Union{typeof(+),typeof(*),typeof(Base.add_sum),typeof(Base.mul_prod)},
    a::AbstractArray{Taylor1{T}},
) where {T,F}
    operation = op === (+) || op === Base.add_sum ? (+) : (*)
    if isempty(a)
        f === identity || f === abs2 || return (mapreduce(f, op, a), n)
        c = temporary!(j, k, n+1)
        operation === (+) ? TS.zero!(c, k) : TS.one!(c, k)
        return c, n+1
    end
    block = IndexStyle(a) isa IndexLinear ? Base.pairwise_blocksize(f, op) : length(a)
    return reduce_terms(j, k, n, f, operation, a, firstindex(a), lastindex(a), block)
end

@inline function (j::Jet{T})(
    k, n::Int, ::typeof(reduce), op::Union{typeof(+),typeof(*)}, a::AbstractArray{Taylor1{T}},
) where {T}
    return j(k, n, mapreduce, identity, op, a)
end

@inline function (j::Jet{T})(
    k, n::Int, op::Union{typeof(sum),typeof(prod)}, f::F, a::AbstractArray{Taylor1{T}},
) where {T,F}
    return j(k, n, mapreduce, f, op === sum ? Base.add_sum : Base.mul_prod, a)
end

@inline function (j::Jet{T})(
    k, n::Int, op::Union{typeof(sum),typeof(prod)}, a::AbstractArray{Taylor1{T}},
) where {T}
    return j(k, n, op, identity, a)
end

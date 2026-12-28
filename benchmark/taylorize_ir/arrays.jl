# This file is part of the TaylorIntegration.jl package; MIT licensed

# Each call to an array constructor gets its own storage, including successive
# calls in a loop. The dimensions may change at the beginning of a step.
@inline function workspace!(j::Jet{T}, k, dims::NTuple{N,Int}, ::Type{S}=Taylor1{T}) where {T,N,S}
    i = j.used += 1
    if i <= length(j.arrays)
        a = j.arrays[i]
        a isa Array{S,N} && size(a) == dims && return a
    end
    iszero(k) || error("The number or dimensions of the arrays changed within a step")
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

# Only an uninitialized array can retain its entries between orders.
const Uninitialized = NamedTuple{(:workspace, :n, :slot, :direct)}
const Workspace = Union{Uninitialized,NamedTuple{(:workspace, :n)}}

@inline function uninitialized!(j, k, n, dims)
    workspace = workspace!(j, k, dims)
    slot = j.used
    iszero(k) && (j.lastwrite[slot] = 0)
    return (; workspace, n, slot, direct = j.lastwrite[slot] > 0)
end

@inline function (j::Jet{T})(k, n::Int, A::Type{<:Array{Taylor1{T}}}, ::UndefInitializer,
        dims::Dims) where {T}
    return j(k, n, A, undef, dims...)
end

@inline function (j::Jet{T})(k, n::Int, ::Type{Array{Taylor1{T}}}, ::UndefInitializer,
        dims::Vararg{Int,N}) where {T,N}
    return uninitialized!(j, k, n, dims)
end

@inline function (j::Jet{T})(k, n::Int, ::Type{Array{Taylor1{T},N}}, ::UndefInitializer,
        dims::Vararg{Int,N}) where {T,N}
    return uninitialized!(j, k, n, dims)
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(similar), a::AbstractArray{Taylor1{T}},
        dims::Vararg{Int,N}) where {T,N}
    return uninitialized!(j, k, n, N == 0 ? size(a) : dims)
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(similar), a::AbstractArray{Taylor1{T}},
        dims::Dims) where {T}
    return uninitialized!(j, k, n, dims)
end

# Only the rules that obtain an array from workspace! name the result.
# In all other cases, including a call that returns one of its arguments,
# use the usual setindex! rule to check the destination.
@inline assign!(j, k, n, result, args...) =
    apply(j, k, n, setindex!, result[1], args...)

@inline function assign!(j::Jet{T}, k, n, result::Workspace,
        v::Union{Real,Taylor1{T}}, I::Vararg{Union{Int,CartesianIndex},N}) where {T,N}
    return store!(j, k, n, result.workspace, v, I...)
end

@inline function assign_binary!(j, k, n, result, i, f::F, a, b) where {F}
    if result isa Uninitialized && iszero(k)
        j.lastwrite[result.slot] = -1
    end
    v, n = apply(j, k, n, f, a, b)
    _, n = assign!(j, k, n, result, v, i)
    return v, n
end

@inline function assign_binary!(j::Jet{T}, k, n, result::Uninitialized, i::Int,
        f::Union{typeof(+),typeof(-),typeof(*),typeof(/),typeof(^)},
        a::Union{Taylor1{T},Real}, b::Union{Taylor1{T},Real}) where {T}
    dest = result.workspace
    # The rules with an optional destination apply to real powers of a
    # Taylor expansion and to arithmetic involving at least one expansion.
    if (a isa Real && b isa Real) || (f === (^) && b isa Taylor1)
        iszero(k) && (j.lastwrite[result.slot] = -1)
        return assign_binary!(j, k, n, (; workspace=dest, n), i, f, a, b)
    end
    if result.direct
        c = dest[i]
    else
        c = temporary!(j, k, n+1)
        dest[i] = c
        # At order zero, bind each element to the corresponding temporary.
        # A single assignment inside a loop can still write the same element
        # twice. Strictly increasing indices exclude this case.
        if iszero(k)
            last = j.lastwrite[result.slot]
            j.lastwrite[result.slot] = 0 <= last < i ? i : -1
        end
    end
    return j(k, n, f, a, b; dest=c)
end

@inline writable(j, a) = a === j.rhs || a in j.owned

@inline function check_destination(j, a)
    writable(j, parent(a)) && return
    throw(ArgumentError("Only the derivatives and temporary arrays may be updated"))
end

# An immutable function can capture an array used throughout a loop.
# Check its destination once per call, without reading an undefined field
# or rejecting a branch that never writes to the array.
@inline function writable(j::Jet{T}, f::F, name) where {T,F}
    isdefined(f, name) || return false
    a = getfield(f, name)
    return a isa Array{Taylor1{T}} && writable(j, a)
end

@inline function assign_captured!(j, k, n, checked, a, args...)
    checked && return assign!(j, k, n, (; workspace = a, n), args...)
    return apply(j, k, n, setindex!, a, args...)
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(setindex!), a::AbstractArray{Taylor1{T}},
        v::Union{Real,Taylor1{T}}, I::Vararg{Union{Int,CartesianIndex},N}) where {T,N}
    check_destination(j, a)
    return store!(j, k, n, a, v, I...)
end

# A numeric right hand side must have the same order as the state.
@inline function store!(j::Jet{T}, k, n, a, v, I::Vararg{Any,N}) where {T,N}
    v isa Taylor1 && return (setindex!(a, v, I...), n)
    c = temporary!(j, k, n+1)
    TS.identity!(c, convert(T, v), k)
    return setindex!(a, c, I...), n+1
end

@inline function (j::Jet{T})(k, n::Int, f::Union{typeof(zeros),typeof(ones)},
        ::Type{Taylor1{T}}, dims::Vararg{Int,N}) where {T,N}
    a = workspace!(j, k, dims)
    v = f === zeros ? zero(T) : one(T)
    for i in eachindex(a)
        _, n = store!(j, k, n, a, v, i)
    end
    return (; workspace = a, n)
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(fill), v::Taylor1{T},
        dims::Vararg{Int,N}) where {T,N}
    return (; workspace = fill!(workspace!(j, k, dims), v), n)
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(copy), a::AbstractArray{Taylor1{T}}) where {T}
    return (; workspace = copyto!(workspace!(j, k, size(a)), a), n)
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(getindex), a::AbstractVector{Taylor1{T}},
        r::Union{Colon,AbstractUnitRange{Int}}) where {T}
    return j(k, n, copy, view(a, r))
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(getindex), a::AbstractMatrix{Taylor1{T}},
        i::Union{Int,Colon,AbstractUnitRange{Int}}, l::Union{Int,Colon,AbstractUnitRange{Int}}) where {T}
    i isa Int && l isa Int && return (a[i,l], n)
    return j(k, n, copy, view(a, i, l))
end

# Keep the lazy broadcast expression until materialization. Evaluate the
# scalar calls in it with the same coefficient rules as the rest of the ODE.
const BC = Base.Broadcast
@inline (j::Jet)(k, n::Int, ::typeof(BC.broadcasted), f::F, args::Vararg{Any,N}) where {F,N} =
    (BC.broadcasted(f, args...), n)

@inline broadcast_value(j, k, n, x, i) = (BC._broadcast_getindex(x, i), n)
@inline function broadcast_value(j, k, n, b::BC.Broadcasted, i)
    args, m = broadcast_args(j, k, n, b.args, i)
    return apply(j, k, m, b.f, args...)
end

@inline broadcast_args(j, k, n, ::Tuple{}, i) = ((), n)
@inline function broadcast_args(j, k, n, args::Tuple, i)
    x, m = broadcast_value(j, k, n, first(args), i)
    xs, m = broadcast_args(j, k, m, Base.tail(args), i)
    return (x, xs...), m
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(BC.materialize!),
        dest::AbstractArray{<:Union{Taylor1{T},Real}}, bc::BC.Broadcasted) where {T}
    check_destination(j, dest)
    b = BC.instantiate(BC.Broadcasted(bc.style, bc.f, bc.args, axes(dest)))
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

@inline function (j::Jet{T})(k, n::Int, ::typeof(BC.materialize!),
        dest::AbstractArray{<:Union{Taylor1{T},Real}}, a) where {T}
    return j(k, n, BC.materialize!, dest, BC.broadcasted(identity, a))
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(BC.materialize),
        bc::BC.Broadcasted{<:BC.DefaultArrayStyle}) where {T}
    b = BC.instantiate(bc)
    ndims(b) == 0 && return broadcast_value(j, k, n, b, CartesianIndex())
    # Inferring the type from scalar indexing avoids constructing [t] when
    # a Taylor expansion is broadcast with an array.
    R = Base.promote_op(getindex, typeof(b), CartesianIndex{ndims(b)})
    isconcretetype(R) && R <: Union{Taylor1{T},Real} ||
        throw(ArgumentError("Unsupported broadcast result type $R"))
    dest = workspace!(j, k, size(b), R)
    return j(k, n, BC.materialize!, dest, b)
end

# Follow the order of the pairwise sums and products in Base.mapreduce.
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
            check_order(j, v)
            TS.add!(s, s, v, k)
        else
            result = j(k, n, op, s, v)
            s, n = result
            reuse = result isa Temporary
        end
    end
    return s, n
end

@inline function (j::Jet{T})(k, n::Int, ::typeof(mapreduce), f::F,
        op::Union{typeof(+),typeof(*),typeof(Base.add_sum),typeof(Base.mul_prod)},
        a::AbstractArray{Taylor1{T}}) where {T,F}
    operation = op === (+) || op === Base.add_sum ? (+) : (*)
    if isempty(a)
        f === identity || f === abs2 || return (mapreduce(f, op, a), n)
        c = temporary!(j, k, n+1)
        TS.identity!(c, operation === (+) ? zero(T) : one(T), k)
        return c, n+1
    end
    block = IndexStyle(a) isa IndexLinear ? Base.pairwise_blocksize(f, op) : length(a)
    return reduce_terms(j, k, n, f, operation, a, firstindex(a), lastindex(a), block)
end

@inline (j::Jet{T})(k, n::Int, ::typeof(reduce), op::Union{typeof(+),typeof(*)},
    a::AbstractArray{Taylor1{T}}) where {T} = j(k, n, mapreduce, identity, op, a)

for (f, op) in ((sum, Base.add_sum), (prod, Base.mul_prod))
    @eval begin
        @inline (j::Jet{T})(k, n::Int, ::typeof($f), a::AbstractArray{Taylor1{T}}) where {T} =
            j(k, n, mapreduce, identity, $op, a)
        @inline (j::Jet{T})(k, n::Int, ::typeof($f), g::F, a::AbstractArray{Taylor1{T}}) where {T,F} =
            j(k, n, mapreduce, g, $op, a)
    end
end

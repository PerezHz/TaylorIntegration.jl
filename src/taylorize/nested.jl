# This file is part of the TaylorIntegration.jl package; MIT licensed

# In jet transport the coefficients of the time and the dependent
# variables may have different types.
@inline complete_expansions(j::Jet{T}, a::Taylor1) where {T} =
    a isa Taylor1{T} ? j.complete : j.shifts

"""
    complete(j, a)

Return `true` if all the Taylor coefficients of `a` are known at order zero.
For an array, tuple or named tuple of parameters, check each entry.
"""
@inline function complete(j::Jet, a::Taylor1)
    return a === j.time || any(p -> first(p) === a, complete_expansions(j, a)) ||
        (!isnothing(j.parent) && complete(j.parent, a))
end
@inline complete(j, params::Union{Tuple,NamedTuple,AbstractArray}) =
    all(x -> complete(j, x), params)
@inline function complete(j, a::Array{<:Taylor1})
    # In a threaded loop another group may still be assigning entries
    # of a shared array. Only inspect arrays local to this group.
    isnothing(j.parent) || a in j.owned || return false
    return all(i -> isassigned(a, i) && complete(j, a[i]), eachindex(a))
end
@inline complete(j, x) = isbits(x)

"""
    at_order_zero(f, j, k, n, R, args...)

Save the result of `f(args...)` in temporary expansions at order zero.
All coefficients of the arguments must be known at that order. For
an array restore the entries at each order, as in a delayed evaluation.
"""
function at_order_zero(
    f::F, j::Jet{T,S}, k, n, ::Type{Taylor1}, args::Vararg{Any,N},
) where {F,T,S,N}
    U = T !== S && Base.promote_op(f, map(typeof, args)...) === Taylor1{S} ? S : T
    # The result can be one of the arguments. Keep the reference so that
    # a subsequent call to jetcoeffs! can update its coefficients.
    saved = workspace!(j, k, (), Taylor1{U})
    if iszero(k)
        complete(j, args) || throw(ArgumentError("Expected complete Taylor expansions"))
        a = f(args...)::Taylor1{U}
        check_order(j, a)
        saved[] = a
        push!(complete_expansions(j, a), a => false)
    end
    return saved[], n
end

function at_order_zero(
    f::F, j::Jet{T,S}, k, n, ::Type{R}, args::Vararg{Any,N},
) where {F,T,S,R<:Array,N}
    U = T !== S && Base.promote_op(f, map(typeof, args)...) === R{Taylor1{S}} ? S : T
    if iszero(k)
        complete(j, args) || throw(ArgumentError("Expected complete Taylor expansions"))
        a = f(args...)::R{Taylor1{U}}
        result = workspace!(j, k, size(a), eltype(a))
    else
        j.used += 1
        result = j.arrays[j.used]::R{Taylor1{U}}
    end
    for i in eachindex(result)
        c = temporary!(j, k, n+i, U)
        if iszero(k)
            check_order(j, a[i])
            TS.identity!(c, a[i])
            push!(complete_expansions(j, c), c => false)
        end
        result[i] = c
    end
    return (; workspace = result, n = n+length(result))
end

"""
    j(k, n, numtype, a)
    j(k, n, order, a)

Return the type of the coefficients or the order of `a` and leave `n` unchanged.
"""
@inline function (j::Jet)(k, n::Int, f::Union{typeof(TS.numtype),typeof(order)}, a::Taylor1)
    # The default method of jetcoeffs! truncates the dependent variables
    # at order k. The temporary expansions keep their full order.
    if f === order && !complete(j, a)
        throw(ArgumentError("Use the order of the independent variable"))
    end
    return f(a), n
end

"""
    j(k, n, Taylor1, T, degree)
    j(k, n, Taylor1, x, degree)
    j(k, n, Taylor1, degree)

Construct the independent variable of type `Taylor1{T}` or the constant
Taylor expansion of `x`. As in TaylorSeries, the default type is `Float64`.
"""
@inline function (j::Jet{T})(
    k, n::Int, ::Type{Taylor1}, x::Union{Type{T},T}, degree::Int,
) where {T}
    degree == j.degree || throw(DimensionMismatch("Inconsistent Taylor orders"))
    c = temporary!(j, k, n+1)
    # A call to jetcoeffs! may have changed the initial conditions.
    TS.zero!(c)
    if x isa TS.AbstractSeries
        check_coefficient(j, x)
        TS.identity!(c[0], x)
    elseif x isa Type && T <: TS.AbstractSeries
        degree > 0 && TS.one!(c[1], 0)
    elseif x isa Type
        degree > 0 && (c[1] = one(T))
    else
        c[0] = x
    end
    iszero(k) && push!(j.complete, c => true)
    return c, n+1
end

@inline (j::Jet{Float64})(k, n::Int, ::Type{Taylor1}, degree::Int) =
    j(k, n, Taylor1, Float64, degree)

"""
    j(k, n, collect, g)

Evaluate a vector comprehension of Taylor expansions. As in a `for`
loop, each iteration uses its own temporary expansions.
"""
@inline function (j::Jet{T})(
    k, n::Int, ::typeof(collect), g::Base.Generator{<:AbstractVector},
) where {T}
    Base.promote_op(g.f, eltype(g.iter)) === Taylor1{T} || return (collect(g), n)
    a = workspace!(j, k, (length(g.iter),))
    for (i, x) in enumerate(g.iter)
        a[i], n = apply(j, k, n, g.f, x)
    end
    return (; workspace = a, n)
end

"""
    j(k, n, jetcoeffs!, Val(f!), t, x, dx, params, rv)

Compute the Taylor expansion of the solution of a second system of ODEs
at the beginning of each step. The initial conditions `x`, derivatives
`dx` and auxiliary variables `rv` must be independent of those of the
original system.
"""
function (j::Jet{T})(
    k, n::Int, ::typeof(TI.jetcoeffs!), f::Val, t::Taylor1{T},
    x::Vector{Taylor1{T}}, dx::Vector{Taylor1{T}}, params, rv,
) where {T}
    if iszero(k)
        complete(j, t) || throw(ArgumentError("The inner time must be known to all orders"))
        complete(j, params) ||
            throw(ArgumentError("The inner parameters must be known to all orders"))
        rv === j && throw(ArgumentError("The two systems must have distinct caches"))
        length(x) == length(dx) || throw(DimensionMismatch("Inconsistent inner arrays"))
        x === dx && throw(ArgumentError("The inner arrays must be distinct"))
        for a in (x, dx)
            a in j.owned || throw(ArgumentError("Expected a temporary array"))
            # Only a newly constructed expansion may be used. Mark it as
            # used to exclude repeated entries in either x or dx.
            for c in a
                i = findfirst(p -> first(p) === c, j.complete)
                if c === t || isnothing(i) || !last(j.complete[i])
                    throw(ArgumentError("Expected independent Taylor expansions"))
                end
                j.complete[i] = c => false
            end
        end
        TI.jetcoeffs!(f, t, x, dx, params, rv)
    end
    # Expressions preceding this call must see the initial conditions.
    # Restore the solution here without replacing the entries of x and dx.
    for a in (x, dx), c in a
        n += 1
        saved = temporary!(j, k, n)
        if iszero(k)
            check_order(j, c)
            TS.identity!(saved, c)
        else
            TS.identity!(c, saved)
        end
    end
    return nothing, n
end

"""
    linear_shift!(c, a, shift)

Evaluate the polynomial with coefficients in `a` at a linear expansion
`shift`. Only two terms of each product contribute. Start at the highest
order so that `c[r-1]` is still available when computing `c[r]`. As in
`mul!`, start each sum at zero to preserve signed zeros.
"""
function linear_shift!(c::Taylor1{T}, a, shift) where {T}
    TS.zero!(c)
    @inbounds for l in reverse(eachindex(a))
        for r in min(order(c), lastindex(a)-l):-1:1
            c[r] = (zero(T) + c[r-1] * shift[1]) + c[r] * shift[0]
        end
        c[0] = (zero(T) + c[0] * shift[0]) + a[l]
    end
    return c
end

"""
    j(k, n, evaluate, x, shift)

Evaluate the Taylor expansions in `x` at `shift` once per step. If the
constant term of `shift` is nonzero, even the constant term of the result
can depend on all the coefficients of `x`.
"""
function (j::Jet{T})(
    k, n::Int, ::typeof(TS.evaluate), x::Vector{Taylor1{T}}, shift::Taylor1{T},
) where {T}
    y = workspace!(j, k, size(x))
    if iszero(k)
        complete(j, shift) && complete(j, x) ||
            throw(ArgumentError("A delayed evaluation needs complete Taylor expansions"))
    end
    linear = T <: Real && iszero(k) && j.degree > 0 && findlast(shift) <= 1
    for i in eachindex(x)
        c = temporary!(j, k, n+i)
        if iszero(k)
            a = x[i]
            linear && linear_shift!(c, a, shift)
            # A product with a zero coefficient cannot be omitted if
            # the other factor is infinite or NaN.
            if !linear || !all(isfinite, c.coeffs)
                TS.zero!(c)
                TS._horner!(c, a, shift, j.aux)
            end
            push!(j.complete, c => false)
        end
        # The equations may have assigned another expansion to y[i].
        y[i] = c
    end
    return (; workspace = y, n = n+length(x))
end

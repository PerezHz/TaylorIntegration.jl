# This file is part of the TaylorIntegration.jl package; MIT licensed

@inline (j::Jet)(k, n::Int, f::Union{typeof(TS.numtype),typeof(order)}, a::Taylor1) =
    (f(a), n)

# The independent variable and constants are known to all orders. Restore
# them before each evaluation since an inner call can change them.
@inline function (j::Jet{T})(k, n::Int, ::Type{Taylor1}, x::Union{Type{T},T},
        degree::Int) where {T}
    degree == j.degree || throw(DimensionMismatch("Inconsistent Taylor orders"))
    c = temporary!(j, k, n+1)
    TS.zero!(c)
    if x isa Type
        degree > 0 && (c[1] = one(T))
    else
        c[0] = x
    end
    iszero(k) && push!(j.complete, c => true)
    return c, n+1
end

@inline (j::Jet{Float64})(k, n::Int, ::Type{Taylor1}, degree::Int) =
    j(k, n, Taylor1, Float64, degree)

@inline complete(j, a::Taylor1) = a === j.time || any(x -> first(x) === a, j.complete)
@inline complete(j, params::Union{Tuple,NamedTuple,AbstractArray}) =
    all(x -> complete(j, x), params)
@inline complete(j, x) = isbitstype(typeof(x))

# Evaluate the body of a vector comprehension with the same rules as
# a loop. Each iteration keeps its own expansion between orders.
@inline function (j::Jet{T})(k, n::Int, ::typeof(collect),
        g::Base.Generator{<:AbstractVector}) where {T}
    Base.promote_op(g.f, eltype(g.iter)) === Taylor1{T} || return (collect(g), n)
    a = workspace!(j, k, (length(g.iter),))
    for (i, x) in enumerate(g.iter)
        a[i], n = apply(j, k, n, g.f, x)
    end
    return (; workspace = a, n)
end

# The inner problem must have its own initial conditions and work arrays.
# Its solution is computed in full at the beginning of each outer step.
function (j::Jet{T})(k, n::Int, ::typeof(TI.jetcoeffs!), f::Val, t::Taylor1{T},
        x::Vector{Taylor1{T}}, dx::Vector{Taylor1{T}}, params, rv) where {T}
    if iszero(k)
        complete(j, t) || throw(ArgumentError("The inner time must be known to all orders"))
        complete(j, params) || throw(ArgumentError("The inner parameters must be known to all orders"))
        length(x) == length(dx) || throw(DimensionMismatch("Inconsistent inner arrays"))
        x === dx && throw(ArgumentError("The inner arrays must be distinct"))
        for a in (x, dx)
            a in j.owned || throw(ArgumentError("Expected a temporary array"))
            # Only a fresh constructor result can be used as an initial
            # condition. Mark it as used to exclude aliases in either array.
            for c in a
                i = findfirst(x -> first(x) === c, j.complete)
                if c === t || isnothing(i) || !last(j.complete[i])
                    throw(ArgumentError("Expected independent Taylor expansions"))
                end
                j.complete[i] = c => false
            end
        end
        TI.jetcoeffs!(f, t, x, dx, params, rv)
    end
    # An expression before this call must see the initial conditions.
    # Restore the inner solution here, preserving references to its entries.
    for a in (x, dx), c in a
        n += 1
        saved = temporary!(j, k, n)
        if iszero(k)
            check_order(j, c)
            copyto!(saved.coeffs, c.coeffs)
        else
            copyto!(c.coeffs, saved.coeffs)
        end
    end
    return nothing, n
end

# A nonzero shift uses all coefficients of the inner solution, even for
# the constant term. Use the same Horner recurrence as TaylorSeries.
function (j::Jet{T})(k, n::Int, ::typeof(TS.evaluate), x::Vector{Taylor1{T}},
        shift::Taylor1{T}) where {T}
    y = workspace!(j, k, size(x))
    if iszero(k)
        complete(j, shift) && complete(j, x) ||
            throw(ArgumentError("A delayed evaluation needs complete Taylor expansions"))
    end
    linear = iszero(k) && j.degree > 0 && findlast(shift) <= 1
    for i in eachindex(x)
        c = temporary!(j, k, n+i)
        if iszero(k)
            a = x[i]
            if linear
                # For a shift of the form u - τ only two terms of each
                # product contribute. Start at the highest order so that
                # c[r-1] is still available when computing c[r]. As in
                # mul!, start each sum at zero to preserve signed zeros.
                TS.zero!(c)
                @inbounds for l in reverse(eachindex(a))
                    for r in (j.degree-l):-1:1
                        c[r] = (zero(T) + c[r-1] * shift[1]) + c[r] * shift[0]
                    end
                    c[0] = (zero(T) + c[0] * shift[0]) + a[l]
                end
            end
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

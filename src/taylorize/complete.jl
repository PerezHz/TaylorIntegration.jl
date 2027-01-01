# This file is part of the TaylorIntegration.jl package; MIT licensed

# Later assignments can complete a temporary array. Keep the choice made
# at the call site at order zero so the same temporary expansions are used
# at every order of the step.
@inline function complete_at_zero(j, k, args)
    saved = workspace!(j, k, (), Bool)
    iszero(k) && (saved[] = complete(j, args))
    return saved[]
end

"""
    complete_argument(j, k, n, f, args...)

An argument of another function may be needed at all orders, for
example when differentiating a function of time. Keep the ordinary
recursion if a dependent variable enters the calculation.
"""
@inline function complete_argument(j::Jet{T}, k, n, f::F, args...) where {T,F}
    if any(a -> a isa Taylor1{T}, args) &&
            all(a -> a isa Union{Taylor1{T},Real,typeof(^),Val}, args) &&
            Base.promote_op(f, map(typeof, args)...) === Taylor1{T} &&
            complete_at_zero(j, k, args)
        return at_order_zero(f, j, k, n, Taylor1, args...)
    end
    a, m = apply(j, k, n, f, args...)
    return a, m
end

# The usual recursion for a time shift already gives all the
# coefficients at order zero and does not allocate a new expansion.
@inline complete_argument(j::Jet, k, n, f::Union{typeof(+),typeof(-)}, a::Taylor1, b::Real) =
    apply(j, k, n, f, a, b)

"""
    complete_arguments(ir)

Find the arithmetic operations used to form the arguments of a call.
Do this before replacing calls in the equations. In particular, a
product such as sin(t) * x[1] needs only one coefficient at a time.
"""
function complete_arguments(ir)
    pending = Variable[]
    for (_, st) in ir
        IRTools.isexpr(st.expr, :call) || continue
        op = st.expr.args
        op[1] isa GlobalRef || continue
        f = binding(op[1])
        f isa Function || ismissing(f) || continue
        f isa Function && parentmodule(f) in (Base, Core, TS, TI, Threads) && continue
        for arg in @view op[2:end]
            arg isa Variable && push!(pending, arg)
        end
    end
    needed = Set{Variable}()
    while !isempty(pending)
        v = pop!(pending)
        (v in needed || !haskey(ir, v)) && continue
        ex = ir[v].expr
        IRTools.isexpr(ex, :call) || continue
        op = ex.args
        f = binding(op[1])
        f isa Function && parentmodule(f) === Base || continue
        f === Base.literal_pow || haskey(TS._dict_binary_ops, nameof(f)) ||
            haskey(TS._dict_unary_ops, nameof(f)) || continue
        push!(needed, v)
        for arg in @view op[2:end]
            arg isa Variable && push!(pending, arg)
        end
    end
    return needed
end

"""
    by_order(j, k, n, f, coefficients, constants, args...)

Save an array of Taylor expansions or the result of an operation on
the coefficients. The same method can be called with the time or with
a dependent variable. In the latter case use the usual recursion.
"""
@inline function by_order(j::Jet{T}, k, n, f::F, coefficients, constants, args...) where {T,F}
    R = Base.promote_op(f, map(typeof, args)...)
    if constants && (R === Matrix{Taylor1{T}} || R === Vector{Taylor1{T}} ||
            (coefficients && R === Taylor1{T}))
        if (coefficients || !any(a -> a isa R, args)) && complete_at_zero(j, k, args)
            result = at_order_zero(f, j, k, n,
                R === Taylor1{T} ? Taylor1 : R === Matrix{Taylor1{T}} ? Matrix : Vector, args...)
            return result[1], result[2]
        end
    end
    return j(k, n, by_order, f, args...)
end

"""
    expansion_result(ir, types)

Consider only functions of Taylor expansions and numerical constants.
Exclude assignments to the arguments, captured variables and calls
with a separate effect. An explicit rule for a function takes precedence.
"""
function expansion_result(ir, types)
    Base.@nospecialize types
    Base.issingletontype(first(types)) && !ir.meta.method.isva || return
    series = Union{Taylor1,Array{<:Taylor1}}
    any(t -> t <: series, types[2:end]) || return
    all(t -> t <: series || (t <: Real && isbitstype(t)), types[2:end]) || return
    inputs = IRTools.arguments(ir)
    results = [only(br.args) for b in IRTools.blocks(ir) for br in IRTools.branches(b)
        if IRTools.isreturn(br) && length(br.args) == 1]
    length(results) == 1 || return
    result = only(results)
    result isa Variable && haskey(ir, result) || return
    ex = ir[result].expr
    IRTools.isexpr(ex, :call) || return
    constructor = binding(ex.args[1])
    # Copying an array returned by identity or by an accessor would
    # separate it from the array used in the rest of the equations.
    coefficients = constructor === zero
    cached = constructor === getindex
    coefficients || cached || any(f -> f === constructor,
        (hvcat, vcat, hcat, Base.vect, +, -, *, /, Base.materialize)) || return
    arrays = [a for (a, t) in zip(inputs, types) if t <: Array]
    uses = IRTools.Inner.usecounts(ir)
    globals = Set{GlobalRef}()
    updated = false
    for (v, st) in ir
        ex = st.expr
        ex isa QuoteNode && continue
        if ex isa GlobalRef
            push!(globals, ex)
            continue
        end
        IRTools.isexpr(ex, :call) || return
        op = ex.args
        f = binding(op[1])
        f === setindex! && return
        # Passing the array on to another function could change entries
        # needed by the equations at the remaining orders.
        for i in 2:length(op)
            op[i] in arrays && !(i == 2 && f === getindex) && return
            op[i] isa GlobalRef && push!(globals, op[i])
        end
        if !haskey(uses, v)
            # Only a call writing to the new expansion or to the local
            # auxiliary variables can have an unused return value.
            if coefficients && length(op) >= 3 && op[2] === result
                updated = true
                continue
            end
            cached && length(op) == 3 && op[2] in inputs &&
                op[3] isa Variable && haskey(ir, op[3]) || return
            init = ir[op[3]].expr
            IRTools.isexpr(init, :call) && init.args[2:end] == [op[2]] || return
            array = ir[result].expr.args[2]
            array isa Variable && haskey(ir, array) || return
            field = ir[array].expr
            IRTools.isexpr(field, :call) && field.args[1] === GlobalRef(Base, :getproperty) &&
                field.args[2] === op[3] || return
            updated = true
            continue
        end
    end
    (coefficients || cached) && !updated && return
    # Constants in another package may have been defined after the
    # transformation. Check them in the generated method of the equations.
    constants = true
    for arg in globals
        constants = :($constants && binding($(QuoteNode(arg))) isa
            Union{Module,Function,Number,Array{<:Real}})
    end
    return :(by_order(methodinstance, args[1], args[2], args[3],
        $coefficients, $constants, args[4:end]...))
end

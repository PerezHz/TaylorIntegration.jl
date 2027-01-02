# This file is part of the TaylorIntegration.jl package; MIT licensed

# Compare functions themselves, including those imported from another module.
function binding(x)
    x isa GlobalRef && isdefined(x.mod, x.name) && isconst(x.mod, x.name) || return missing
    return getfield(x.mod, x.name)
end

# Some functions, such as sinpi and cospi, are defined in Base.Math.
base_function(f) = parentmodule(f) === Base || parentmodule(f) === Base.Math

# Use the same criterion when the module is known only in the generated method.
function external_function(f)
    mod = parentmodule(f)
    return !base_function(f) && mod !== Core && mod !== TS && mod !== TI && mod !== Threads
end

# Operations for which the coefficient of the current order suffices.
function arithmetic(f)
    return f isa Function && base_function(f) &&
        (f === Base.literal_pow || haskey(TS._dict_binary_ops, nameof(f)) ||
            haskey(TS._dict_unary_ops, nameof(f)))
end

# Later assignments can complete a temporary array. Keep the choice made
# at the call site at order zero so the same temporary expansions are used
# at every order of the step.
@inline function complete_at_zero(j, k, args)
    saved = workspace!(j, k, (), Bool)
    iszero(k) && (saved[] = complete(j, args))
    return saved[]
end

"""
    complete_argument(j, k, n, needed, f, args...)

Compute the complete expansion of an argument only if another function
needs its higher coefficients at order zero. For example, in
`g(sin(t))` a derivative needs the following coefficient of `sin(t)`,
whereas a negation only uses the coefficient of the current order.
"""
@inline function complete_argument(
    j::Jet{T,S}, k, n, needed, f::F, args::Vararg{Any,N},
) where {T,S,F,N}
    needed || return apply(j, k, n, f, args...)
    if f isa Function && !base_function(f)
        if !needs_complete(f) && order_zero_call(f, args...).result
            return by_order(j, k, n, f, true, true, args...)
        end
    elseif any(a -> a isa Union{Taylor1{T},Taylor1{S}}, args) &&
            all(a -> a isa Union{Taylor1{T},Taylor1{S},Real,typeof(^),Val}, args) &&
            Base.promote_op(f, map(typeof, args)...) in (Taylor1{T}, Taylor1{S}) &&
            complete_at_zero(j, k, args)
        return at_order_zero(f, j, k, n, Taylor1, args...)
    end
    # A product can return a named tuple for reuse in a sum. Keep the
    # same return type here as for a complete expansion.
    value, m = apply(j, k, n, f, args...)
    return value, m
end

# A time shift already gives all the coefficients at order zero.
@inline complete_argument(j::Jet, k, n, needed, f::Union{typeof(+),typeof(-)}, a::Taylor1, b::Real) =
    apply(j, k, n, f, a, b)

# A qualified name can appear as a call to getproperty on a module.
# If the module is not yet defined, keep the reference and the name
# to check the binding in the generated method.
function reference(ir, v)
    v isa Variable && haskey(ir, v) || return v
    ex = ir[v].expr
    ex isa GlobalRef && return ex
    IRTools.isexpr(ex, :call) && length(ex.args) == 3 &&
        ex.args[1] === GlobalRef(Base, :getproperty) && ex.args[3] isa QuoteNode &&
        ex.args[3].value isa Symbol || return v
    ref = reference(ir, ex.args[2])
    mod = binding(ref)
    mod isa Module && return GlobalRef(mod, ex.args[3].value)
    return ismissing(mod) && ref isa GlobalRef ? (ref, ex.args[3].value) : v
end

"""
    complete_arguments(ir)

Follow the arguments of calls in the equations through arithmetic
operations and indexing. Keep all the functions using a given result
so that a temporary shared by two calls is evaluated only once.
"""
function complete_arguments(ir)
    target = Union{GlobalRef,Tuple{GlobalRef,Symbol}}
    function helper(ref)
        ref isa target || return false
        f = binding(ref)
        return ismissing(f) || (f isa Function && external_function(f))
    end
    pending = Tuple{Variable,target,Int}[]
    for (_, st) in ir
        IRTools.isexpr(st.expr, :call) || continue
        op = st.expr.args
        ref = reference(ir, op[1])
        helper(ref) || continue
        for arg in @view op[2:end]
            arg isa Variable && push!(pending, (arg, ref, length(op) - 1))
        end
    end
    needed = Dict{Variable,Set{Tuple{target,Int}}}()
    while !isempty(pending)
        v, caller, nargs = pop!(pending)
        haskey(ir, v) || continue
        ex = ir[v].expr
        IRTools.isexpr(ex, :call) || continue
        op = ex.args
        ref = reference(ir, op[1])
        f = binding(ref)
        if f === getindex && length(op) >= 2 && op[2] isa Variable
            push!(pending, (op[2], caller, nargs))
            continue
        elseif f === getfield && length(op) == 3 && op[3] === 1 &&
                op[2] isa Variable && haskey(ir, op[2])
            # In s, c = sincos(t), the first field of indexed_iterate
            # gives the value. Its second field holds the iteration state.
            pair = ir[op[2]].expr
            if IRTools.isexpr(pair, :call) && pair.args[1] === GlobalRef(Base, :indexed_iterate) &&
                    length(pair.args) >= 2 && pair.args[2] isa Variable
                push!(pending, (pair.args[2], caller, nargs))
            end
            continue
        end
        arithmetic(f) || helper(ref) || continue
        calls = get!(Set{Tuple{target,Int}}, needed, v)
        (caller, nargs) in calls && continue
        push!(calls, (caller, nargs))
        for arg in @view op[2:end]
            arg isa Variable && push!(pending, (arg, caller, nargs))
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
@inline function by_order(
    j::Jet{T,S}, k, n, f::F, coefficients, constants, args::Vararg{Any,N},
) where {T,S,F,N}
    R = Base.promote_op(f, map(typeof, args)...)
    if constants && coefficients && R in (Taylor1{T}, Taylor1{S}) && complete_at_zero(j, k, args)
        return at_order_zero(f, j, k, n, Taylor1, args...)
    elseif constants && isconcretetype(R) && R <: VecOrMat &&
            eltype(R) in (Taylor1{T}, Taylor1{S}) && !any(a -> a isa R, args)
        # Keep references to the expansions. A nested call to jetcoeffs!
        # may update one of them after the array has been constructed.
        saved = workspace!(j, k, (), Union{Nothing,R})
        if iszero(k)
            result = complete(j, args) ? f(args...) : nothing
            saved[] = result
            if !isnothing(result)
                for a in result
                    check_order(j, a)
                    push!(complete_expansions(j, a), a => false)
                end
            end
        end
        result = saved[]
        if !isnothing(result)
            # Restore the entries in case of assignments to the array.
            a, m = j(k, n, copy, result)
            return a, m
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
    constructor = binding(reference(ir, ex.args[1]))
    # Copying an array returned by identity or by an accessor would
    # separate it from the array used in the rest of the equations.
    coefficients = constructor === zero
    cached = constructor === getindex
    literal = constructor === Base.vect
    coefficients || cached || literal || arithmetic(constructor) ||
        any(f -> f === constructor, (hvcat, vcat, hcat, Base.materialize)) || return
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
    return (; coefficients, literal, constants)
end

"""
    order_zero_call(f, args...)

A function containing only arithmetic operations needs one coefficient
at a time. Compute all the coefficients of its result or of a vector
such as `[sin(t), cos(t)]` only when required by a subsequent call.
"""
function order_zero_call end

@dynamo function order_zero_call(args...)
    unknown = :(return (inputs = true, result = false))
    first(args) <: Function || return unknown
    ir = IR(args...)
    isnothing(ir) && return unknown
    # The other arguments can be parameters. For a call with several
    # arguments require a method which accepts them independently of type.
    generic = length(args) == 2 || Tuple{first(args),Vararg{Any,length(args)-1}} <:
        ir.meta.method.sig
    simple = all(ir) do (v, st)
        ex = st.expr
        ref = reference(ir, v)
        if ref isa GlobalRef
            f = binding(ref)
            return f isa Module || arithmetic(f)
        end
        IRTools.isexpr(ex, :call) || return false
        f = binding(reference(ir, ex.args[1]))
        return arithmetic(f) || f === Base.vect
    end
    result = expansion_result(ir, args)
    save = !isnothing(result) && (result.literal || simple) && result.constants
    return :(return (inputs = $(!(generic && simple)), result = $save))
end

"""
    needs_complete(j, ref, nargs)

Check for an explicit rule or a function of Taylor expansions that
needs its arguments at all orders. A branch which is never taken need
not have defined the function.
"""
@inline function needs_complete(j::Jet{T,S}, ref, nargs) where {T,S}
    if ref isa GlobalRef
        mod, name = ref.mod, ref.name
    else
        parent, name = ref
        isdefined(parent.mod, parent.name) || return false
        mod = getfield(parent.mod, parent.name)
    end
    mod isa Module && isdefined(mod, name) || return false
    f = getfield(mod, name)
    needs_complete(f) && return true
    f isa Function && !external_function(f) && return false
    # Only the type of the expansion enters the choice of method.
    return order_zero_call(f, ntuple(_ -> j.aux, Val(nargs))...).inputs ||
        (T !== S && order_zero_call(f, ntuple(_ -> j.time, Val(nargs))...).inputs)
end

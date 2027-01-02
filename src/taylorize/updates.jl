# This file is part of the TaylorIntegration.jl package; MIT licensed

# Exclude branches which read other global variables and require that
# the result is nothing, also when a function has several return statements.
function returns_nothing(ir)
    for block in IRTools.blocks(ir), br in IRTools.branches(block)
        br.condition isa Union{Nothing,Bool,Variable} || return false
        if IRTools.isreturn(br)
            value = only(br.args)
            isnothing(value) || isnothing(binding(value)) || return false
        else
            all(x -> x isa Variable, br.args) || return false
        end
    end
    return true
end

"""
    writes_solution(f, T)

Check that `f(y, p, t)` fills the coefficients of `y` before writing
individual entries. Allow loops and scalar arithmetic, reading the
coefficients of `p` and the initialized entries of `y`.
"""
function writes_solution(ir::Union{Nothing,IR}, T::Type)
    isnothing(ir) && return false
    inputs = IRTools.arguments(ir)
    length(inputs) == 4 && returns_nothing(ir) || return false
    dest = source = nothing
    initialized = read = written = false
    for (v, st) in ir
        ex = st.expr
        ex isa QuoteNode && ex.value === T && continue
        IRTools.isexpr(ex, :call) || return false
        op = ex.args
        fn = binding(op[1])
        if fn === getproperty
            length(op) == 3 && op[3] === QuoteNode(:coeffs) || return false
            if op[2] === inputs[2]
                dest = v
            elseif op[2] === inputs[3]
                source = v
            else
                return false
            end
            continue
        end
        # Only the coefficients, the scalar argument and local variables
        # can enter the computation, including the limits of the loops.
        for i in 2:length(op)
            x = op[i]
            x isa QuoteNode && x.value === T && continue
            x isa Union{Variable,Int,Base.IEEEFloat,Nothing} || return false
            x isa Variable || continue
            x in @view(inputs[1:3]) && return false
            if x === dest || x === source
                i == 2 && any(g -> g === fn,
                    (fill!, setindex!, getindex, firstindex, lastindex, eachindex)) || return false
            end
        end
        if fn === fill!
            length(op) == 3 && op[2] === dest &&
                IRTools.block(ir, v) == first(IRTools.blocks(ir)) || return false
            initialized = true
        elseif fn === setindex!
            length(op) == 4 && initialized && op[2] === dest || return false
            written = true
        elseif fn === getindex
            length(op) == 3 && (op[2] === source || (initialized && op[2] === dest)) ||
                return false
            read |= op[2] === source
        elseif !any(g -> g === fn, (zero, eachindex, firstindex, lastindex, reverse,
                iterate, getfield, ===, Base.not_int, (:), +, -, *))
            return false
        end
    end
    return read && written && !isnothing(dest) && !isnothing(source)
end

@dynamo function writes_solution(args...)
    F, U = args
    T = U.parameters[1]
    ir = IR(F, Taylor1{T}, Taylor1{T}, T)
    matched = writes_solution(ir, T)
    return :(return $matched)
end

"""
    solution_update(ir, types)

Look for a call of the form `f(b.y[i], b.sol.p[ind, i], t)`, where
`b.sol` is a Taylor solution and `f` computes all the coefficients of
the destination. Return the function and its arguments, or `nothing`
in all other cases.
"""
function solution_update(ir::IR, types::Tuple)
    Base.@nospecialize types
    length(types) >= 4 && types[1] <: Function &&
        all(T -> T <: Union{Int,Base.IEEEFloat}, types[3:end]) || return
    B = types[2]
    isconcretetype(B) && !ismutabletype(B) && !(B <: TI.TaylorSolution) || return nothing
    inputs = IRTools.arguments(ir)
    length(inputs) == length(types) && length(IRTools.blocks(ir)) == 1 &&
        returns_nothing(ir) || return nothing
    # The first two arguments of j are the order and the number of
    # temporary expansions. Follow the fields and indices of the others.
    refs = Dict{Variable,Tuple{Type,Expr}}(
        x => (types[i], :(args[$(i+2)])) for (i, x) in pairs(inputs)
    )
    p = source = dest = array = nothing
    for (idx, (v, st)) in enumerate(ir)
        IRTools.isexpr(st.expr, :call) || return
        op = st.expr.args
        length(op) >= 3 && haskey(refs, op[2]) || return
        A, a = refs[op[2]]
        fn = binding(op[1])
        if fn === getproperty
            length(op) == 3 && op[3] isa QuoteNode || return
            name = op[3].value
            name isa Symbol && hasfield(A, name) || return
            if A <: TI.TaylorSolution && name === :p
                isnothing(p) || return
                p = v
            elseif op[2] !== inputs[2]
                return
            end
            # An overloaded getproperty need not give the value of the field.
            meta = IRTools.meta(Tuple{typeof(getproperty),A,Symbol})
            !isnothing(meta) && meta.method.module === Base || return
            T = fieldtype(A, name)
            isconcretetype(T) || return
            refs[v] = (T, :(getfield($a, $(op[3]))))
        elseif fn === getindex
            A <: Array{<:Taylor1{<:Base.IEEEFloat}} || return
            indices = @view op[3:end]
            all(i -> i in inputs && first(refs[i]) === Int, indices) || return
            refs[v] = (eltype(A), Expr(:ref, a, (last(refs[i]) for i in indices)...))
            if op[2] === p
                isnothing(source) || return
                source = v
            else
                isnothing(dest) || return
                dest = v
                array = a
            end
        elseif op[1] isa GlobalRef && length(op) == 4 && op[2] === dest &&
                op[3] === source && op[4] in inputs && idx == length(ir)
            source isa Variable || return
            T, t = refs[op[4]]
            T <: Base.IEEEFloat && A === first(refs[source]) === Taylor1{T} || return
            return (; array, dest = a, source = last(refs[source]), time = t, f = op[1],
                check = :(writes_solution($(op[1]), $T)))
        else
            return
        end
    end
    return nothing
end

# Check the actual argument types of a call inside a threaded loop.
@dynamo function solution_update(args...)
    F, signature = args
    types = (F, signature.parameters[1].parameters...)
    F <: Function && all(T -> T <: Union{Int,Base.IEEEFloat}, types[3:end]) ||
        return :(return false)
    ir = IR(types...)
    isnothing(ir) && return :(return false)
    result = solution_update(ir, types)
    return isnothing(result) ? :(return false) : result.check
end

"""
    cached_update(ir, types)

Look for a call computing the coefficients in a RetAlloc, followed by
loops copying them into the first argument. The input expansion must
be complete, including when this method also accepts a dependent
variable to specify the type of the destination. Check only the entries
written by the call and distinguish assignments to all the coefficients
of an expansion from assignments to a single coefficient.
"""
function cached_update(ir, types)
    Base.@nospecialize types
    length(types) >= 4 && types[end] <: TI.RetAlloc{<:Taylor1} &&
        types[2] <: Array{<:Taylor1} && !ir.meta.method.isva && !isempty(ir) || return
    inputs = IRTools.arguments(ir)
    value, st = first(ir)
    # Julia can represent a qualified name by a reference to the
    # function or by a call to getproperty on the module.
    qualified = st.expr isa GlobalRef || (IRTools.isexpr(st.expr, :call) &&
        length(st.expr.args) == 3 && st.expr.args[1] === GlobalRef(Base, :getproperty) &&
        st.expr.args[2] isa GlobalRef)
    if qualified
        length(ir) >= 2 || return
        _, (_, st) = ir
        IRTools.isexpr(st.expr, :call) && length(st.expr.args) == 3 &&
            st.expr.args[1] === value || return
    end
    IRTools.isexpr(st.expr, :call) && length(st.expr.args) >= 2 || return
    i = findfirst(==(st.expr.args[2]), inputs)
    isnothing(i) && return
    types[i] <: Taylor1 || return
    S = eltype(fieldtype(types[end], :v0))
    # A method for nested time can pass the expansion in time to another
    # method of the same function. Check the latter for unused arguments.
    if types[i] === Taylor1{S} && length(ir) == 2
        _, (_, call) = ir
        m = ir.meta.method
        IRTools.isexpr(call.expr, :call) && length(st.expr.args) == 2 &&
            call.expr.args == [GlobalRef(m.module, m.name), inputs[2:i-1]..., value,
                              inputs[i+1:end]...] || return
        ir = IR(types[1:i-1]..., S, types[i+1:end]...)
        (isnothing(ir) || isempty(ir) || ir.meta.method.isva) && return
        inputs = IRTools.arguments(ir)
        _, st = first(ir)
    elseif types[i] !== S
        return
    end
    IRTools.isexpr(st.expr, :call) && st.expr.args[2:end] == [inputs[i], inputs[end]] || return
    uses = IRTools.Inner.usecounts(ir)
    get(uses, inputs[i], 0) == 1 || return
    for l in 3:length(types)-1
        l == i || types[l] <: Base.BitInteger || iszero(get(uses, inputs[l], 0)) || return
    end
    all(br.args == [inputs[2]] for bb in IRTools.blocks(ir)
        for br in IRTools.branches(bb) if IRTools.isreturn(br)) || return
    # After the call allow only loops copying entries from rv to dest.
    origins = Dict(inputs[2] => :dest, inputs[end] => :cache)
    indices = nothing
    ranges = Dict{Variable,Expr}()
    loops = 0
    wrote = false
    full = false
    for (v, st) in Iterators.drop(ir, 1 + qualified)
        st.expr isa QuoteNode && continue
        IRTools.isexpr(st.expr, :call) || return
        op = st.expr.args
        if op[1] === GlobalRef(Base, :getindex) && op[2] === inputs[2]
            # All references to dest must select the same entry in a
            # given iteration, e.g. dest[i, j, body] in a loop over i, j.
            isnothing(indices) || indices == op[3:end] || return
            indices = op[3:end]
            origins[v] = :entry
        elseif op[1] in (GlobalRef(Base, :getindex), GlobalRef(Base, :getproperty))
            haskey(origins, op[2]) || return
            origins[v] = origins[op[2]] === :entry ? :coefficient : origins[op[2]]
        elseif op[1] === GlobalRef(Base, :iterate) && length(op) == 2
            # Follow the range from iterate to the loop variable.
            branches = IRTools.branches(IRTools.block(ir, v))
            length(branches) == 2 && op[2] isa Variable && haskey(ir, op[2]) || return
            br = last(branches)
            br.args == [v] && !IRTools.isreturn(br) || return
            args = IRTools.arguments(IRTools.block(ir, br.block))
            range = ir[op[2]].expr
            length(args) == 1 && IRTools.isexpr(range, :call) || return
            ranges[only(args)] = range
            loops += 1
        elseif op[1] === GlobalRef(Core, :getfield) && op[3] === 1 && haskey(ranges, op[2])
            ranges[v] = ranges[op[2]]
        elseif op[1] === GlobalRef(Core, :apply_type)
            origins[v] = :type
        elseif get(origins, op[1], nothing) === :type && length(op) == 2 &&
                get(origins, op[2], nothing) === :cache
            origins[v] = :cache
        elseif op[1] === GlobalRef(Base, :setindex!)
            target = get(origins, op[2], nothing)
            !wrote && target in (:entry, :coefficient) &&
                get(origins, op[3], nothing) === :cache || return
            wrote = true
            # Only a loop over eachindex(dest[...]) writing coefficient
            # k at each iteration supplies the complete Taylor expansion.
            if target === :entry && length(op) == 4 && haskey(ranges, op[4]) &&
                    IRTools.block(ir, op[4]) == IRTools.block(ir, v)
                range = ranges[op[4]].args
                full = length(range) == 2 && binding(range[1]) === eachindex &&
                    get(origins, range[2], nothing) === :entry &&
                    IRTools.block(ir, v) in IRTools.successors(IRTools.block(ir, v))
            end
        elseif !(op[1] isa GlobalRef && op[1].name in
                (:axes, :eachindex, :iterate, :not_int, :(===), :getfield))
            return
        end
    end
    wrote && !isnothing(indices) || return
    # Use the same ranges as the copy. With linear indexing, axes(A, 1)
    # and eachindex(A) need not select the same entries of a matrix.
    dimensions = 0
    for (d, index) in pairs(indices)
        index isa Int && continue
        l = findfirst(==(index), inputs)
        if !isnothing(l) && types[l] <: Base.BitInteger
            indices[d] = :(args[$(l+2)])
        elseif haskey(ranges, index)
            range = ranges[index].args
            if binding(range[1]) === axes && range[2:end] == [inputs[2], d]
                indices[d] = :(axes(dest, $d))
            elseif length(indices) == 1 && binding(range[1]) === eachindex &&
                    range[2:end] == [inputs[2]]
                indices[d] = :(eachindex(dest))
            else
                return
            end
            dimensions += 1
        else
            return
        end
    end
    # Each loop has an initial and a subsequent call to iterate. Branches
    # within the loops can omit entries of the destination.
    full &= length(IRTools.blocks(ir)) == 2loops + 1 && loops == dimensions + 1
    # Keep the original call, replacing just the time by a copy. Pass
    # the expansions separately to avoid iterating over a tuple of
    # expansions, indices and auxiliary variables at each entry.
    call = Expr(:call, (l == i ? :saved : :(args[$(l+2)]) for l in eachindex(types))...)
    inputs = [:(args[$(l+2)]) for l in 3:length(types)-1 if types[l] <: Taylor1]
    return quote
        j = methodinstance
        k, n, dest, t = args[1], args[2], args[4], args[$(i+2)]
        saved = temporary!(j, k, n+1, TS.numtype(t))
        if iszero(k)
            complete(j, t) || throw(ArgumentError("Expected complete time"))
            writable(j, dest) && throw(ArgumentError("Expected a separate destination"))
            entries = view(dest, $(indices...))
            for a in entries
                check_output!(j, n, a, nothing, $(inputs...))
            end
            TS.identity!(saved, t)
            $call === dest && isequal(saved.coeffs, t.coeffs) ||
                throw(ArgumentError("Unexpected result at order zero"))
            if $full
                for a in entries
                    push!(complete_expansions(j, a), a => false)
                end
            end
        end
        return dest, n+1
    end
end

"""
    check_output!(j, n, a, source, inputs...)

An expansion written at order zero must keep its coefficients throughout
the step. Exclude the inputs, time, dependent variables, derivatives and
previous destinations. When evaluating a Taylor solution, its expansion
`source` must also be independent of the quantities changing at each order.
Each group of iterations records its own destinations.
"""
function check_output!(
    j::Jet{T,S,N}, n, a::Taylor1{U}, source::Union{Nothing,Taylor1{U}},
    inputs::Vararg{Taylor1,M},
) where {T,S,N,U,M}
    check_order(j, a)
    id = only(Base.dataids(a.coeffs))
    aliases(x) = Base.mightalias(a.coeffs, x.coeffs)
    overlaps(x) = aliases(x) || (!isnothing(source) && Base.mightalias(source.coeffs, x.coeffs))
    if (!isnothing(source) && aliases(source)) || any(aliases, inputs)
        throw(ArgumentError("Expected independent Taylor expansions"))
    end
    # A previous result must keep its coefficients. A constructor or an
    # arithmetic operation can also overwrite a temporary expansion at
    # the next order, even in a separate array.
    complete(j, a) && throw(ArgumentError("Expected a separate destination"))
    function check_temporaries(group, n)
        tmp = T === U ? group.tmp : group.times
        for i in 1:min(n, length(tmp))
            overlaps(tmp[i]) && throw(ArgumentError("Expected a separate destination"))
        end
    end
    root = j
    while true
        # Inspect only the expansions used so far in this step. Other
        # groups of the current loop may still be writing their entries.
        check_temporaries(root, n)
        for (group, count) in root.finished
            check_temporaries(group, count)
        end
        isnothing(root.parent) && break
        root = root.parent
        n = root.nouter
    end
    # The equations can reassign entries of j.rhs in a threaded loop.
    # Check the caller's original arrays, which keep their entries.
    state, rhs = root.state, root.derivatives
    if state isa Array{Taylor1{T},N} && rhs isa Array{Taylor1{T},N} && size(state) == size(rhs)
        shared = any(i -> overlaps(state[i]) || overlaps(rhs[i]), eachindex(state))
    else
        shared = any(overlaps, state) || any(overlaps, rhs)
    end
    if shared || aliases(root.time)
        throw(ArgumentError("Expected independent Taylor expansions"))
    end
    remember!(j, id)
    return nothing
end

# Check for repeated writes within a group and between groups.
@inline function remember!(j, id)
    Base.in!(id, j.written) && throw(ArgumentError("Repeated assignment at order zero"))
    return nothing
end

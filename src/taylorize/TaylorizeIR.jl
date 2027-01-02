# This file is part of the TaylorIntegration.jl package; MIT licensed

"""
    TaylorizeIR

Compute Taylor coefficients using Julia's intermediate representation
(IR) of the equations of motion. See [Calling other functions from the
equations of motion](@ref taylorize_ir).
"""
module TaylorizeIR

using PrecompileTools: @compile_workload
import IRTools
using IRTools: @dynamo, IR, Variable
import ..TaylorIntegration as TI
using ..TaylorIntegration: Taylor1, TaylorN, order
const TS = TI.TaylorSeries

"""
    Worker()

Auxiliary variables for a task executing one group of iterations.
The calling task sets `ready` when the loop body is available. The
worker clears it when the iterations are complete.
"""
mutable struct Worker
    @atomic ready::Bool
    task::Union{Nothing,Task}
    loop::Union{Nothing,Vector}
end

Worker() = Worker(false, nothing, nothing)

"""
    Jet(t, rhs, x = t, parent = nothing)
    (j::Jet)(k, n, f, args...)

Auxiliary variables for the computation of the Taylor coefficients of the
solution. Successive evaluations in a loop have separate entries in `tmp`.
A sum or difference may reuse a temporary expansion. Powers and evaluation
at a shifted time share the auxiliary expansion `aux`. For a system of ODEs,
`rhs` holds the Taylor expansions of the right-hand side.

For jet transport the coefficients of the dependent variables can have a
different type from those of the time. The expansion `x` determines the
order and variables of these coefficients. At each order `ntime` counts
the temporary expansions of the time type stored in `times`.

`arrays` holds the temporary arrays in the order in which the equations
create them. At each order `used` counts the arrays used so far.
Each task of a threaded loop has its own auxiliary variables. It can
also use the arrays allocated by the enclosing equations in `parent`.
The outermost loops share the tasks in `workers` during a call to `jetcoeffs!`.

Calling `j` computes the coefficient of order `k` of `f(args...)`. Here
`n` is the number of temporary Taylor expansions already used at this
order. The first two entries of the returned tuple are the result and
the updated value of `n`. The methods for array constructors also return
information on the assignments to the array.
"""
mutable struct Jet{T,S,N} <: TI.AbstractRetAlloc{Taylor1{T}}
    const degree::Int
    const tmp::Vector{Taylor1{T}}
    const times::Vector{Taylor1{S}}
    ntime::Int
    const aux::Taylor1{T}
    const rhs::Array{Taylor1{T},N}
    # Identities of the arrays of numerical coefficients of dx and t.
    storage::Union{Nothing,Matrix{UInt}}
    const arrays::Vector{Array}
    const lastwrite::Vector{Int}
    used::Int
    # Check assignments in other functions without searching all the arrays.
    const owned::Base.IdSet{Array}
    # Arrays captured by a function and checked during this step.
    const captured::Vector{Array}
    # Expansions known to all orders and whether they are still available
    # as initial conditions for a nested call to jetcoeffs!.
    const complete::Vector{Pair{Taylor1{T},Bool}}
    const shifts::Vector{Pair{Taylor1{S},Bool}}
    # Disjoint storage for in-place calculations at order zero.
    state::AbstractArray{Taylor1{T},N}
    derivatives::AbstractArray{Taylor1{T},N}
    const written::Set{UInt}
    time::Taylor1{S}
    const parent::Union{Nothing,Jet{T,S,N}}
    # Number of temporary expansions in use when starting a threaded loop.
    nouter::Int
    # Temporary expansions used by groups which have finished at order zero.
    const finished::Vector{Tuple{Jet{T,S,N},Int}}
    workers::Union{Nothing,Vector{Worker}}
    # The scope inherited by the tasks is only compared for identity.
    worker_scope::Any
    in_step::Bool
end

function Jet(
    t::Taylor1{S}, rhs::Array{Taylor1{T},N}, x::Taylor1{T} = t, parent = nothing,
) where {T,S,N}
    tmp = Taylor1{T}[]
    times = T === S ? tmp : Taylor1{S}[]
    complete = Pair{Taylor1{T},Bool}[]
    shifts = T === S ? complete : Pair{Taylor1{S},Bool}[]
    return Jet(
        order(t), tmp, times, 0, zero(x), rhs, nothing, Array[], Int[], 0, Base.IdSet{Array}(),
        Array[], complete, shifts, rhs, rhs, Set{UInt}(), t, parent, 0,
        Tuple{Jet{T,S,N},Int}[], nothing, nothing, false,
    )
end

"""
    grow!(tmp, x)

Allocate another temporary Taylor expansion. Keep the allocation separate
so that inlining the arithmetic operations in the equations of motion
does not repeat this code for each operation.
"""
@noinline function grow!(tmp, x)
    push!(tmp, zero(x))
    return last(tmp)
end

"""
    temporary!(j, k, i, U = T)

Return the `i`-th temporary Taylor expansion, with coefficients of type
`U`. Only the evaluation at order zero may require additional allocations.
"""
@inline function temporary!(j::Jet{T,S}, k, i, ::Type{U} = T) where {T,S,U}
    if T !== S
        if U === S
            i = j.ntime += 1
            iszero(k) && i > length(j.times) && return grow!(j.times, j.time)
            return j.times[i]
        end
        i -= j.ntime
    end
    iszero(k) && i > length(j.tmp) && return grow!(j.tmp, j.aux)
    return j.tmp[i]
end

"""
    check_order(j, a, k = 0)

Check the order of `a` before using the in-place methods of TaylorSeries.
This also applies to Taylor expansions passed as parameters.
"""
@inline function check_order(j::Jet{T,S}, a::Taylor1{U}, k = 0) where {T,S,U}
    U === T || U === S || throw(ArgumentError("Incompatible coefficient type"))
    order(a) == j.degree || throw(DimensionMismatch("Inconsistent Taylor orders"))
    if U <: TS.AbstractSeries && iszero(k)
        # The order in the initial conditions may differ between coefficients.
        for c in a.coeffs
            check_coefficient(j, c)
        end
    end
    return nothing
end

"""
    check_coefficient(j, a)

Check that the polynomial `a` has the same order and variables as the
coefficients of the dependent variables.
"""
@inline function check_coefficient(j, a)
    x = j.aux[0]
    typeof(a) === typeof(x) && order(a) == order(x) &&
        (!(a isa TaylorN) || TS.space(a) === TS.space(x)) ||
        throw(DimensionMismatch("Inconsistent Taylor variables or orders"))
    return nothing
end

"""
    polynomials(a)

Return the polynomials with numerical coefficients in `a`.
"""
polynomials(a::Taylor1) = (a,)
polynomials(a::TaylorN) = a.coeffs

"""
    original(j, storage, i, a, time = nothing)

Check the orders of `a` and compare the arrays of numerical coefficients
with those recorded in column `i` of `storage`. For TaylorN coefficients
the time has a single array of numerical coefficients. Check it separately.
"""
@inline function original(j, storage, i, a, time = nothing)
    order(a) == j.degree || return false
    r = 0
    @inbounds for c in a.coeffs
        check_coefficient(j, c)
        for h in polynomials(c)
            r += 1
            only(Base.dataids(h.coeffs)) == storage[r, i] || return false
            !isnothing(time) && Base.mightalias(h.coeffs, time.coeffs) && return false
        end
    end
    return true
end

"""
    reset!(j, t)

Set the time for the new step and discard the list of Taylor expansions
known to all orders at the previous step.
"""
function reset!(j, t)
    j.time = t
    isempty(j.written) || empty!(j.written)
    empty!(j.finished)
    empty!(j.captured)
    empty!(j.complete)
    j.shifts === j.complete || empty!(j.shifts)
    return nothing
end

include("rules.jl")
include("arrays.jl")
include("nested.jl")
include("complete.jl")
include("updates.jl")
include("threads.jl")

"""
    evaluate_order!(j, k, n, f!, x, params, t)

Evaluate the equations of motion at order `k`, starting with `n` temporary
Taylor expansions already in use. Return the derivatives and the updated
value of `n`. For a system with fixed indices the derivatives can be
returned as a tuple. For Taylor1 coefficients save the operands of sums
and differences in the tuple or, for loops and larger systems, in an
auxiliary vector. In the latter case the other derivatives are in `j.rhs`.
"""
# Pass both k and n as arguments so that Julia need not infer the equations
# again for their initial values. Inlining still allows Julia to combine
# successive increments of n and omit calls to grow! at higher orders.
Base.@constprop :none @inline function evaluate_order!(
    j::Jet{T}, k, n, f::F, x, params::P, t,
) where {T,F,P}
    # solcoeff! can save numerical coefficients of the derivative in the
    # same loop. Higher nested expansions need a copy of their coefficients.
    if j.rhs isa Vector && (T <: TS.NumberNotSeries ||
            (T <: Union{Taylor1,TaylorN} && TS.numtype(j.aux[0]) <: TS.NumberNotSeries))
        result = @inline j(k, n, evaluate_order!, f, j.rhs, x, params, t)
        isnothing(result) || return result
    end
    _, n = @inline j(k, n, f, j.rhs, x, params, t)
    return j.rhs, n
end

include("transform.jl")

"""
    initial_order!(j, f!, x, params, t)

Evaluate the equations of motion at order zero. Use the same compiled
method when allocating the auxiliary variables and at the beginning of
each integration step.
"""
@noinline function initial_order!(j::Jet{T}, f::F, x, params::P, t) where {T,F,P}
    rhs, n = evaluate_order!(j, 0, 0, f, x, params, t)
    rhs isa Tuple && checkbounds(j.rhs, length(rhs))
    if rhs isa Vector{Derivative{T}}
        # A later assignment can replace a saved operation, even in a slice.
        for i in eachindex(rhs, j.rhs)
            j.rhs[i] === j.aux || (rhs[i] = Derivative(j))
        end
    end
    return rhs, n
end

"""
    allocate(f, t, x, params)
    allocate(f!, t, x, dx, params, independent = false)

Evaluate the equations of motion at order zero to allocate the auxiliary
Taylor expansions and arrays for `jetcoeffs!`.
"""
function allocate(f::F, t, x::Taylor1{T}, params) where {F,T}
    j = Jet(t, Taylor1{T}[], x)
    j.state = [x]
    dx, n = j(0, 0, f, x, params, t)
    expansion!(j, 0, n, dx)
    return j
end

function allocate(f::F, t, x, dx, params, independent = false) where {F}
    j = Jet(t, Array{eltype(dx)}(undef, size(dx)), first(x))
    init_rhs!(j, x, dx)
    rhs, _ = initial_order!(j, f, x, params, t)
    if rhs isa Tuple || rhs isa Vector{<:Derivative}
        save_derivatives!(j, t, dx, independent)
    end
    return j
end

"""
    save_derivatives!(j, t, dx, independent)

Save the identities of the arrays of numerical coefficients when the
derivatives can be updated independently. Include the time in the last
column if its coefficients have the same type as those of the derivatives.
Only `init_expansions` guarantees independent storage. For a direct call
check the arrays before saving them.
"""
save_derivatives!(j, t, dx, independent) = nothing

function save_derivatives!(
    j::Jet{T,S}, t, dx::Vector, independent,
) where {T<:Union{Taylor1,TaylorN},S}
    rows = (j.degree + 1) * length(polynomials(j.aux[0]))
    storage = Matrix{UInt}(undef, rows, length(dx) + (T === S))
    for i in axes(storage, 2)
        a = i <= length(dx) ? dx[i] : t
        r = 0
        for c in a.coeffs, h in polynomials(c)
            r += 1
            storage[r, i] = only(Base.dataids(h.coeffs))
        end
    end
    (independent || allunique(storage)) && (j.storage = storage)
    return nothing
end

"""
    init_rhs!(j, x, dx, t = j.time)

Give the equations their own array so that `dx[i] = x[l]` does not replace
the expansion used to store the i-th derivative. The equations may use
`constant_term(dx[i])` before the first assignment. Keep the entries
already assigned and initialize the others, e.g., when `dx = similar(x)`.
Return `true` if the derivatives can be saved at each order.
"""
@noinline function init_rhs!(j::Jet{T,S}, x, dx, t = j.time) where {T,S}
    j.state = x
    j.derivatives = dx
    storage = T <: TS.AbstractSeries && dx isa Vector ? j.storage : nothing
    direct = !isnothing(storage) && size(storage, 2) == length(dx) + (T === S) &&
        (T !== S || original(j, storage, length(dx) + 1, t))
    direct && T === S || check_order(j, t)
    shared = false
    @inbounds for i in eachindex(x, dx, j.rhs)
        check_order(j, x[i])
        isassigned(dx, i) || (dx[i] = zero(x[i]))
        a = dx[i]
        if a === t
            # An earlier derivative may share just one coefficient of t.
            # Distinguish assigning t from leaving this entry unchanged.
            i != firstindex(dx) && j.time === t && (j.time = Taylor1(t.coeffs, j.degree))
            shared = true
        end
        # A caller may replace just one homogeneous polynomial in dx.
        direct = direct && original(j, storage, i, a, T === S ? nothing : t)
        direct || check_order(j, a)
        j.rhs[i] = a
    end
    return T <: TS.AbstractSeries ? direct : !shared
end

"""
    check_count(k, n, count)

Check that the number of temporary expansions and arrays is the same at
each order of an integration step. It may change from one step to the next.
"""
@inline function check_count(k, n, count)
    iszero(k) || n == count ||
        error("The number of temporary Taylor expansions or arrays changed within a step")
    return n
end

"""
    coefficients!(f, t, x, params, j)
    coefficients!(f!, t, x, dx, params, j)

Compute the Taylor coefficients of the solution by evaluating the equations
one order at a time. At order `k` the temporary expansions in `j` already
contain the coefficients of orders `0` through `k-1`.
"""
function coefficients!(f::F, t, x, params::P, j::Jet{T}) where {F,P,T}
    check_order(j, t)
    @inline reset!(j, t)
    (j.state::Vector{Taylor1{T}})[1] = x
    check_order(j, x)
    count = (0, 0, 0)
    for k in 0:j.degree-1
        j.used = j.ntime = 0
        dx, n = @inline j(k, 0, f, x, params, t)
        dx, n = expansion!(j, k, n, dx)
        count = check_count(k, (n, j.used, j.ntime), count)
        check_order(j, dx, k)
        TI.solcoeff!(x, dx, k + 1)
    end
    return nothing
end

function coefficients!(f::F, t, x, dx, params::P, j::Jet{T}) where {F,P,T}
    local rhs
    reset!(j, t)
    direct = init_rhs!(j, x, dx, t)
    t = j.time
    indices = eachindex(x, dx, j.rhs)
    iszero(j.degree) && return nothing
    count = (0, 0, 0)
    for k in 0:j.degree-1
        j.used = j.ntime = 0
        rhs, n = if iszero(k)
            initial_order!(j, f, x, params, t)
        else
            evaluate_order!(j, k, 0, f, x, params, t)
        end
        count = check_count(k, (n, j.used, j.ntime), count)
        if rhs isa Vector{Derivative{T}}
            solution!(j, x, rhs, k, direct ? dx : nothing)
            continue
        elseif rhs isa Tuple
            # Use any unassigned derivatives before updating dx. Two
            # entries of dx may have the same array of coefficients.
            @inbounds for i in length(rhs)+1:length(dx)
                TI.solcoeff!(x[i], dx[i], k + 1)
            end
            solution!(j, x, dx, rhs, k, direct)
            continue
        end
        @inbounds for i in indices
            check_order(j, rhs[i], k)
            TI.solcoeff!(x[i], rhs[i], k + 1)
        end
    end
    direct && (rhs isa Tuple || rhs isa Vector{Derivative{T}}) && return nothing
    if rhs isa Vector{Derivative{T}}
        return copy_derivatives!(j, dx, j.rhs, rhs)
    end
    return copy_derivatives!(j, dx, rhs, nothing)
end

"""
    solution!(j, x, dx, rhs::Tuple, k, direct)

Compute the coefficients of order `k+1` of the solution for the derivatives
in `rhs`. Save their coefficients of order `k` in `dx` if `direct` is true.
"""
@inline function solution!(j, x, dx, rhs::Tuple, k, direct)
    ntuple(Val(length(rhs))) do i
        @inline
        @inbounds begin
            a = rhs[i]
            if a isa Derivative
                deriv = direct ? dx[i].coeffs[k+1].coeffs : nothing
                coefficient!(x[i].coeffs[k+2].coeffs, j, a, k, k+1, deriv)
            else
                check_order(j, a, k)
                if direct
                    TI.solcoeff!(x[i], a, k + 1, dx[i])
                else
                    TI.solcoeff!(x[i], a, k + 1)
                end
            end
        end
    end
    return nothing
end

"""
    solution!(j, x, buf, k, dx)

Compute the coefficients of order `k+1` of the solution from the saved
operands in `buf` or the expansions in `j.rhs`. If the derivatives have
independent coefficients, save their values before dividing by `k+1`.
"""
@inline function solution!(j, x, buf, k, dx)
    @inbounds for i in eachindex(x, buf)
        d = buf[i]
        dest = x[i].coeffs[k+2].coeffs
        deriv = isnothing(dx) ? nothing : dx[i].coeffs[k+1].coeffs
        if d.op === identity
            check_order(j, j.rhs[i], k)
            TI.solcoeff!(dest, j.rhs[i].coeffs[k+1].coeffs, k+1, deriv)
        else
            coefficient!(dest, j, d, k, k+1, deriv)
        end
    end
    return nothing
end

"""
    copy_derivatives!(j, dx, rhs, buf)

Copy the derivatives after computing all the coefficients of the solution.
Keep the order of the assignments when entries of `dx` share coefficients.
"""
@noinline function copy_derivatives!(j, dx, rhs, buf)
    # An earlier assignment to dx may change the time, even when it
    # occurs in a sum or difference. The last order no longer needs aux.
    if any(a -> uses_time(j, a), rhs) || (!isnothing(buf) && any(a -> uses_time(j, a), buf))
        TS.identity!(j.aux, j.time)
    end
    if rhs isa Tuple
        ntuple(Val(length(rhs))) do i
            @inline
            @inbounds copy_derivative!(j, dx[i], rhs[i])
        end
    else
        for i in eachindex(dx, rhs)
            if !isnothing(buf) && buf[i].op !== identity
                copy_derivative!(j, dx[i], buf[i])
            else
                copy_derivative!(j, dx[i], rhs[i])
            end
        end
    end
    return nothing
end

"""
    uses_time(j, a)

Return `true` if the derivative `a` is the time or has the time as an operand.
"""
@inline uses_time(j, a) = a === j.time
@inline uses_time(j, d::Derivative) = d.a === j.time || d.b === j.time

"""
    copy_derivative!(j, dx, a)

Copy the coefficients of orders `0` through `degree-1` of the derivative
`a` to `dx`, using the saved operands when available.
"""
# Compile the copy once for all entries of the tuple.
@noinline function copy_derivative!(j, dx, d::Derivative)
    @inbounds for k in 0:j.degree-1
        coefficient!(dx.coeffs[k+1].coeffs, j, d, k; time = j.aux)
    end
    return nothing
end

@noinline function copy_derivative!(j, dx, rhs)
    # An unassigned entry still refers to dx. Copying the saved time
    # here could undo an assignment to a shared derivative.
    rhs === dx && return nothing
    value = rhs === j.time ? j.aux : rhs
    if value[0] isa Taylor1 && TS.numtype(j.aux[0]) <: TS.NumberNotSeries
        # For Taylor1 coefficients we can copy the numerical entries directly.
        a, b = dx.coeffs, value.coeffs
        @inbounds for k in 1:j.degree
            dest, src = a[k].coeffs, b[k].coeffs
            for l in eachindex(dest, src)
                dest[l] = src[l]
            end
        end
    elseif value[0] isa TS.AbstractSeries
        for k in 0:j.degree-1
            TS.identity!(dx, value, k)
        end
    else
        copyto!(dx.coeffs, 1, value.coeffs, 1, j.degree)
    end
    return nothing
end

"""
    @taylorize expr

Define the equations of motion and the corresponding methods of
`TaylorIntegration.jetcoeffs!` and `TaylorIntegration._allocate_jetcoeffs!`.
The macro uses the name and arguments of the function. When the types of
the arguments are known, Julia provides an intermediate representation
(IR) of the equations of motion. The calls in these equations, including
those in other functions, are used to compute the Taylor coefficients.

The dependent variables can be real or complex. For jet transport use
Taylor1 or TaylorN polynomials of the same order and in the same variables.
With Taylor1 initial conditions the coefficients of the time are constant
polynomials in the initial perturbation, as in the default method of `jetcoeffs!`.
See [Calling other functions from the equations of motion](@ref taylorize_ir).
"""
macro taylorize(ex)
    ex isa Expr && ex.head in (:function, :(=)) ||
        throw(ArgumentError("Expected a function defining the equations of motion"))
    # Only the signature is needed. The body is available to IRTools once
    # the method and the types of the arguments are known.
    parts = Dict{Symbol,Any}()
    signature = ex.args[1]
    while signature isa Expr && signature.head in (:(::), :where)
        signature = signature.args[1]
    end
    signature isa Expr && TI._capture_fn_args_body!(signature, parts)
    haskey(parts, :fname) || throw(ArgumentError("Expected a named function"))
    f = esc(parts[:fname])
    # Only positional arguments distinguish a single ODE from a system.
    n = count(arg -> !Meta.isexpr(arg, :parameters), parts[:fnargs])
    n in (3, 4) || throw(ArgumentError("Expected three or four positional arguments"))
    if n == 3
        args = (:(x::Taylor1{T}),)
        vars = (:x,)
        allocargs, allocvars = (:params,), (:params,)
        dim, dims = 1, ()
    else
        args = (:(x::AbstractArray{Taylor1{T},N}), :(dx::AbstractArray{Taylor1{T},N}))
        vars = (:x, :dx)
        allocargs = (:params, Expr(:kw, :(independent::Bool), false))
        allocvars = (:params, :independent)
        dim, dims = :N, (:N,)
    end
    return quote
        Base.@__doc__ $(esc(ex))
        function TI._allocate_jetcoeffs!(::Val{$f}, t::Taylor1{S}, $(args...),
                $(allocargs...)) where {S<:Union{Real,Taylor1},T<:Number,$(dims...)}
            time = TI.timejet(t, x)
            return allocate($f, time, $(vars...), $(allocvars...))
        end
        function TI.jetcoeffs!(::Val{$f}, t::Taylor1{S}, $(args...), params::P,
                rv::Jet{T,R,$dim}) where {S<:Union{Real,Taylor1},T<:Number,$(dims...),P,R}
            # coefficients! checks the orders of t and x against the cache.
            # A direct call may still supply a time with real coefficients.
            time = S === R ? t : TI.timejet(t, x)
            return with_workers(rv) do
                coefficients!($f, time, $(vars...), params, rv)
            end
        end
    end
end

# Compile the methods shared by systems of ODEs on a small example.
@taylorize function oscillator!(dx, x, p, t)
    dx[1] = x[2]
    dx[2] = -x[1]
    return nothing
end

# Exercise a loop with Taylor1 initial conditions for jet transport.
function oscillator!(dx, x, indices::AbstractUnitRange, t)
    for i in indices
        dx[i] = x[i+1]
        dx[i+1] = -x[i]
    end
    return nothing
end

@compile_workload begin
    x0 = [0.25, 0.0]
    cache = TI.init_cache(Val(false), 0.0, x0, 16, 12, oscillator!, nothing)
    TI.taylorinteg!(Val(false), oscillator!, x0, 0.0, 0.1, 1e-12, cache, nothing;
        copy_solution = Val(false))
    x = [0.25 + Taylor1(1), zero(Taylor1(1))]
    TI.init_cache(Val(false), 0.0, x, 16, 12, oscillator!, 1:1)
end

end # module

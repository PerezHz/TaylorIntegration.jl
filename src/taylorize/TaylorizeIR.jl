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
using ..TaylorIntegration: Taylor1, order
const TS = TI.TaylorSeries

"""
    Jet(t, rhs)
    (j::Jet)(k, n, f, args...)

Auxiliary variables for the computation of the Taylor coefficients of the
solution. Successive evaluations in a loop have separate entries in `tmp`.
A sum or difference may reuse a temporary expansion. Powers and evaluation
at a shifted time share the auxiliary expansion `aux`. For a system of ODEs,
`rhs` holds the Taylor expansions of the right-hand side.

`arrays` holds the temporary arrays in the order in which the equations
create them. At each order `used` counts the arrays used so far.

Calling `j` computes the coefficient of order `k` of `f(args...)`. Here
`n` is the number of temporary Taylor expansions already used at this
order. The first two entries of the returned tuple are the result and
the updated value of `n`. The methods for array constructors also return
information on the assignments to the array.
"""
mutable struct Jet{T} <: TI.AbstractRetAlloc{Taylor1{T}}
    const degree::Int
    const tmp::Vector{Taylor1{T}}
    const aux::Taylor1{T}
    const rhs::Vector{Taylor1{T}}
    const arrays::Vector{Array}
    const lastwrite::Vector{Int}
    used::Int
    # Check assignments in other functions without searching all the arrays.
    const owned::Base.IdSet{Array}
    # Expansions known to all orders and whether they are still available
    # as initial conditions for a nested call to jetcoeffs!.
    const complete::Vector{Pair{Taylor1{T},Bool}}
    time::Taylor1{T}
end

Jet(t, rhs::Vector{Taylor1{T}}) where {T} =
    Jet(order(t), Taylor1{T}[], zero(t), rhs, Array[], Int[], 0, Base.IdSet{Array}(),
        Pair{Taylor1{T},Bool}[], t)

"""
    grow!(j)

Allocate another temporary Taylor expansion. Keep the allocation separate
so that inlining the arithmetic operations in the equations of motion
does not repeat this code for each operation.
"""
@noinline function grow!(j::Jet{T}) where {T}
    push!(j.tmp, Taylor1(zero(T), j.degree))
    return last(j.tmp)
end

"""
    temporary!(j, k, i)

Return the `i`-th temporary Taylor expansion. Only the evaluation at order
zero may require additional allocations.
"""
@inline function temporary!(j::Jet, k, i)
    iszero(k) && i > length(j.tmp) && return grow!(j)
    return j.tmp[i]
end

"""
    check_order(j, a)

Check the order of `a` before using the in-place methods of TaylorSeries.
This also applies to Taylor expansions passed as parameters.
"""
@inline function check_order(j, a::Taylor1)
    order(a) == j.degree || throw(DimensionMismatch("Inconsistent Taylor orders"))
end

include("rules.jl")
include("arrays.jl")
include("nested.jl")
include("transform.jl")

"""
    allocate(f, t, x, params)
    allocate(f!, t, x, dx, params)

Evaluate the equations of motion at order zero to allocate the auxiliary
Taylor expansions and arrays for `jetcoeffs!`.
"""
function allocate(f::F, t, x::Taylor1{T}, params) where {F,T}
    j = Jet(t, Taylor1{T}[])
    j(0, 0, f, x, params, t)
    return j
end

function allocate(f::F, t, x, dx, params) where {F}
    # Give the equations their own vector so that dx[i] = x[l] does not
    # replace the expansion used to store the i-th derivative.
    j = Jet(t, collect(dx))
    j(0, 0, f, j.rhs, x, params, t)
    return j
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
    # Before the first assignment the equations may use constant_term(dx[i]).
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
    TaylorIntegration.TaylorizeIR.@taylorize expr

Define the equations of motion and the corresponding methods of
`TaylorIntegration.jetcoeffs!` and `TaylorIntegration._allocate_jetcoeffs!`.
The macro uses the name and arguments of the function. When the types of
the arguments are known, Julia provides an intermediate representation
(IR) of the equations of motion. The calls in these equations, including
those in other functions, are used to compute the Taylor coefficients.

The time and initial conditions must have the same floating-point type.
Use `parse_eqs = false` to check the solution with the default method.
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

# Compile the methods shared by systems of ODEs on a small example.
@taylorize function oscillator!(dx, x, p, t)
    dx[1] = x[2]
    dx[2] = -x[1]
    return nothing
end

@compile_workload begin
    x0 = [0.25, 0.0]
    cache = TI.init_cache(Val(false), 0.0, x0, 16, 12, oscillator!, nothing)
    TI.taylorinteg!(Val(false), oscillator!, x0, 0.0, 0.1, 1e-12, cache, nothing;
        copy_solution = Val(false))
end

end # module

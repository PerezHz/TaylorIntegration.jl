# [Optimizing: `@taylorize`](@id taylorize)

The macro [`@taylorize`](@ref) defines methods specialized on the equations of
motion to speed up [`taylorinteg`](@ref) and [`lyap_taylorinteg`](@ref).
The macro exported by TaylorIntegration.jl is the same as
`TaylorIntegration.TaylorizeIR.@taylorize`.

For equations of motion that call other functions, see
[Calling other functions from the equations of motion](@ref taylorize_ir).

!!! warning
    Check the results of the integration carefully. We can compare them
    with those obtained using `parse_eqs = false`, as illustrated below.
    For jet transport with `Taylor1` initial conditions, use `t::Taylor1`
    or omit the type declaration for `t` before making this comparison.

## [Some context and the idea](@id idea)

The default method of [`TaylorIntegration.jetcoeffs!`](@ref) calls the
function defining the equations of motion at each order of the Taylor
expansion of the solution. In doing so, some operations on the coefficients
of lower orders are repeated and some temporary arrays are allocated
more than once.

Julia represents the body of a function as a sequence of operations,
including calls to other functions. This is called an *intermediate
representation* (IR). [`@taylorize`](@ref) uses this representation to
obtain the recursion relations for the equations of motion. The new
method of [`TaylorIntegration.jetcoeffs!`](@ref) computes the coefficients
one order at a time. The corresponding method of
`TaylorIntegration._allocate_jetcoeffs!` allocates the temporary Taylor
expansions and arrays, which are reused at successive orders.

## An example

In order to explain how the macro works, we shall use as an example the
[mathematical pendulum](@ref pendulum). First, we carry out the integration
using the default method, as described [before](@ref pendulum).

```@example taylorize
using TaylorIntegration

function pendulumNP!(dx, x, p, t) # `pendulum!` ODEs, not parsed
    dx[1] = x[2]
    dx[2] = -sin(x[1])
    return dx
end

# Initial time (t0), final time (tf) and initial condition (q0)
t0 = 0.0
tf = 10000.0
q0 = [1.3, 0.0]

# The actual integration
sol1 = taylorinteg(pendulumNP!, q0, t0, tf, 25, 1e-20, maxsteps=50000); # warm-up run
e1 = @elapsed taylorinteg(pendulumNP!, q0, t0, tf, 25, 1e-20, maxsteps=50000);
all1 = @allocated taylorinteg(pendulumNP!, q0, t0, tf, 25, 1e-20, maxsteps=50000);
e1, all1
```

We now use [`@taylorize`](@ref) in front of the function defining the
same equations of motion.

```@example taylorize
@taylorize function pendulum!(dx, x, p, t)
    dx[1] = x[2]
    dx[2] = -sin(x[1])
    return dx
end

println(methods(pendulum!))
```

We see that there is only one method of `pendulum!`. We can inspect
the new methods specialized on `pendulum!` by looking for the argument
of type `Val{pendulum!}`.

```@example taylorize
using InteractiveUtils: methodswith
methodswith(Val{pendulum!}, TaylorIntegration.jetcoeffs!)
```

```@example taylorize
methodswith(Val{pendulum!}, TaylorIntegration._allocate_jetcoeffs!)
```

By default, `parse_eqs = true`, so [`taylorinteg`](@ref) uses the
specialized method when available.

```@example taylorize
sol2 = taylorinteg(pendulum!, q0, t0, tf, 25, 1e-20, maxsteps=50000); # warm-up run
e2 = @elapsed taylorinteg(pendulum!, q0, t0, tf, 25, 1e-20, maxsteps=50000);
all2 = @allocated taylorinteg(pendulum!, q0, t0, tf, 25, 1e-20, maxsteps=50000);
e2, all2
```

We can compare the integration times and the number of bytes allocated.
```@example taylorize
e1/e2, all1/all2
```

We can check that both integrations yield the same results.
```@example taylorize
sol1.t == sol2.t && sol1.x == sol2.x
```

To use the default method of [`TaylorIntegration.jetcoeffs!`](@ref) with
`pendulum!`, set `parse_eqs = false` in [`taylorinteg`](@ref) or
[`lyap_taylorinteg`](@ref).
```@example taylorize
taylorinteg(pendulum!, q0, t0, tf, 25, 1e-20, maxsteps=50000, parse_eqs=false); # warm-up run

e3 = @elapsed taylorinteg(pendulum!, q0, t0, tf, 25, 1e-20, maxsteps=50000, parse_eqs=false);
all3 = @allocated taylorinteg(pendulum!, q0, t0, tf, 25, 1e-20, maxsteps=50000, parse_eqs=false);
e1/e3, all1/all3
```

We now illustrate the possibility of exploiting the macro
when using `TaylorIntegration.jl` from `DifferentialEquations.jl`.
```@example taylorize
using OrdinaryDiffEq

prob = ODEProblem(pendulum!, q0, (t0, tf), nothing) # no parameters
solT = solve(prob, TaylorMethod(25), abstol=1e-20, parse_eqs=true); # warm-up run
e4 = @elapsed solve(prob, TaylorMethod(25), abstol=1e-20, parse_eqs=true);

e1/e4
```
Note that there is an additional cost to using `solve` in comparison
with `taylorinteg`, but still `@taylorize` yields improved running times.

## [Calling other functions from the equations of motion](@id taylorize_ir)

Suppose we want to integrate several independent pendula and have already
written a function for the acceleration of each pendulum. Can we use this
function in the equations of motion and still compute the Taylor
coefficients one order at a time?

```@example taylorize_ir
using TaylorIntegration

acceleration(q) = -sin(q)

@taylorize function pendula!(dx, x, n, t)
    for i in 1:n
        dx[i] = x[n+i]
        dx[n+i] = acceleration(x[i])
    end
    return nothing
end

n = 2
x0 = [1.3, 0.7, 0.0, 0.0]
sol = taylorinteg(pendula!, x0, 0.0, 10.0, 25, 1e-18, n)
sol.x[end, :]
```

Here the first `n` entries of `x` are the angles and the remaining entries
are the angular velocities. Only `pendula!` needs the macro. As before,
the macro defines the original function and the corresponding methods of
`TaylorIntegration.jetcoeffs!` and `TaylorIntegration._allocate_jetcoeffs!`.
The same procedure applies to a single ODE of the form `f(x, params, t)`.

Once the types of the arguments are known, the package IRTools.jl gives
access to the operations in `pendula!` and `acceleration`. For example,
at order `k`, the call to `sin` computes the coefficients of order `k`
of the sine and cosine of `x[i]` using the coefficients of lower orders.
The coefficients of the cosine are needed in the recursion for the sine.
Each iteration of the loop has its own temporary Taylor expansions. The
method of `_allocate_jetcoeffs!` allocates these expansions by evaluating
the equations at order zero. Successive orders reuse them. In some cases
two operations can also share a temporary expansion. For example, in
`a*b + c` the sum can be stored in the expansion of the product, since
the computation of the next coefficient of `a*b` only requires `a` and `b`.

We can check which method of `jetcoeffs!` is used by inspecting the cache.
The field `parse_eqs` indicates whether the equations were parsed, and
`rv` contains the auxiliary variables for the corresponding method.

```@example taylorize_ir
cache = TaylorIntegration.init_cache(Val(false), 0.0, x0, 500, 25, pendula!, n)
@assert cache.parse_eqs === Val(true)
@assert cache.rv isa TaylorIntegration.TaylorizeIR.Jet
```

We can then check the solution by integrating the same equations with
the default method of `jetcoeffs!`.

```@example taylorize_ir
ref = taylorinteg(pendula!, x0, 0.0, 10.0, 25, 1e-18, n; parse_eqs = false)
@assert sol.t ≈ ref.t
@assert sol.x ≈ ref.x
maximum(abs.(sol.x .- ref.x))
```

To compute the Taylor coefficients at the initial time, we can call the
specialized method of `jetcoeffs!` directly. For a system of ODEs,
`init_expansions` initializes the Taylor expansions of the time, the
dependent variables and their derivatives, and the auxiliary arrays.

```@example taylorize_ir
(; t, x, dx, rv) = TaylorIntegration.init_expansions(0.0, x0, 25, pendula!, n)
TaylorIntegration.jetcoeffs!(Val(pendula!), t, x, dx, n, rv)
@assert x[1][1] == x0[n+1]
@assert x[n+1][1] ≈ acceleration(x0[1])
```

We can use the same equations for jet transport. For a single pendulum,
let `u` and `v` denote variations of the initial angle and angular velocity,
respectively. The following integration gives the Taylor expansion of the
solution in these two variables up to order two.

```@example taylorize_ir
u, v = variables(JetSpace(order = 2, variables = [:u, :v]))
q0 = [1.3 + u, v]
cache = TaylorIntegration.init_cache(Val(false), 0.0, q0, 500, 25, pendula!, 1)
@assert cache.parse_eqs === Val(true)
@assert cache.rv isa TaylorIntegration.TaylorizeIR.Jet
jet = taylorinteg(pendula!, q0, 0.0, 10.0, 25, 1e-18, 1)
@assert constant_term.(jet.x[end, :]) ≈ sol.x[end, [1, 3]]
jet.x[end, 1]
```

Here the Taylor expansion of the time has coefficients of type `Float64`.
The coefficients of the dependent variables are of type `TaylorN{Float64}`.
The temporary expansions used to compute the solution have the same
variables and order in `u` and `v` as the initial conditions.

## Limitations and some advice

- The time is real and the dependent variables can be real or complex.
  For jet transport in one variable we can use `Taylor1` polynomials
  as initial conditions. The Taylor expansions in time then have
  coefficients of type `Taylor1`. Use the same order for all the initial
  polynomials. This order can differ from the order of the integration.
  For `TaylorN` polynomials use the same variables as well. The macro
  also works with real coefficients such as `Taylor1S` from NEOs.jl.
- The product of a `Float64` parameter and a `Taylor1{Float32}` is a
  `Taylor1{Float64}`. If the temporary expansions cannot store the result
  at this precision, `taylorinteg` issues a warning during initialization
  and uses the default method of `jetcoeffs!`.
- With `Taylor1` initial conditions, each coefficient of the time `t` is
  a constant polynomial in the initial perturbation, as in the default method
  of [`TaylorIntegration.jetcoeffs!`](@ref). Use `t::Taylor1` or omit the
  type declaration for `t` in the equations of motion. The macro respects
  the types declared in the equations. A declaration such as
  `t::Taylor1{<:Real}` excludes a time with `Taylor1` coefficients. In this
  case `taylorinteg` throws an `ArgumentError` when initializing the
  specialized method. With `parse_eqs = false`, the default method issues
  a warning and uses a time with real coefficients. Products such as
  `sin(t) * x[1]` may then give incorrect results.
- In `sin(t) * x[1]` the coefficients of `sin(t)` are computed at
  successive orders in time.
  For a polynomial parameter `p` in `sin(p) * x[1]`, all the coefficients
  of `sin(p)` are computed at order zero.
- At each step the equations must perform the same operations on the same
  variables at every order. A condition may depend on a parameter or on
  `constant_term(x[i])`. The number of iterations of a loop may change
  from one integration step to the next.
- For systems of ODEs, assign all the entries of `dx` and leave `x` and the
  parameters unchanged. When calling `jetcoeffs!` directly, use Taylor
  expansions for `dx` independent of those in `x` and the parameters.
  Temporary arrays, dotted operations such as
  `sin.(x)`, and sums and products over arrays are supported. Do not retain
  references to temporary arrays between evaluations.
- We can also use `@simd` and `@inbounds` in the equations of motion.
  The operations on the Taylor coefficients need not be vectorized
  and some bounds checks may remain in the method of `jetcoeffs!`.
- In the example of the independent pendula we can replace `for i in 1:n`
  by `Threads.@threads for i in 1:n`. Each iteration updates a different
  pair of derivatives. Check that the loop is thread-safe. The default
  schedule, `:dynamic` and `:static` are supported. In these cases each group of
  iterations reuses its own temporary Taylor expansions at successive orders.
- In a call to `jetcoeffs!`, the first loop with the default or `:dynamic`
  schedule starts the tasks. Subsequent loops and Taylor orders reuse
  them. Julia schedules `:static` loops, loops within another threaded
  loop and loops with different [scoped values](https://docs.julialang.org/en/v1/base/scopedvalues/)
  separately. For short loops, waiting for the tasks may take longer
  than the computation. With `:greedy` the groups may change from one
  order to the next, so the integrator uses the default method of
  `jetcoeffs!`.
- If a method of `jetcoeffs!` for a second system of ODEs is called within
  the equations, use separate arrays of Taylor expansions and separate
  auxiliary variables. All the coefficients of the initial conditions,
  time and parameters of the second system must be known at order zero.
  Its solution can then be evaluated at a shifted time. A nonzero shift
  requires all the coefficients even to compute the new constant term.
- The first integration includes compilation of the new methods. For
  large systems this can take considerably longer than subsequent
  integrations. If the method cannot be used during initialization,
  `taylorinteg` issues a warning and uses `parse_eqs = false`. Always
  check the result, as in the example above.

## Functions evaluated at order zero

At the beginning of each step we know all the Taylor coefficients of
the independent variable `t`. We call such an expansion *complete*.
The same holds for the solution of a second system of ODEs after
calling `jetcoeffs!` for that system. For a dependent variable `x[i]`,
on the other hand, we only know the constant term at order zero.

Consider the derivative of a function of time. Computing the coefficient
of order `k` of the derivative requires the coefficient of order `k+1`
of the function. We can use

```julia
function time_slope(a)
    c = zero(a)
    for k in eachindex(c)
        TaylorSeries.differentiate!(c, a, k)
    end
    return c
end

@taylorize function forced!(dx, x, p, t)
    dx[1] = time_slope(2 * sin(t)) - x[1]
    return nothing
end
```

Here `@taylorize` computes the complete expansion of `2 * sin(t)` and
evaluates `time_slope` once per step. We can also define
`wave(t) = 2 * sin(t)` and write `time_slope(wave(t))`. In jet transport
these functions of time can have real coefficients even when the
coefficients of `x[1]` are Taylor polynomials.

Replacing `t` by `x[1]` in this call would require coefficients which
are still unknown. If `f(a) = -a`, the coefficient of order `k` of
`f(sin(t))` only requires the coefficient of the same order of `sin(t)`.
In this case `@taylorize` uses the usual recursion.

The macro also recognizes some functions that return a new vector
or matrix of Taylor expansions, and some in-place evaluations of a
`TaylorSolution` or computations with auxiliary variables in a
`RetAlloc`. The result must depend only on the arguments and constants.
As in Julia, both entries of `[a, a]` refer to the same Taylor expansion.
For instance, if a call to `jetcoeffs!` computes the coefficients of
`a`, we can read them from either entry after the call.

For in-place evaluations, use independent storage for each result and
leave its coefficients unchanged for the rest of the step. When evaluating
a `TaylorSolution`, its Taylor expansions must not share storage with
the dependent variables or their derivatives.

For instance, we can pass the array of results in the parameters. If we
construct its entries with `Taylor1(0.0, order(t))` in the equations of
motion, the constructor resets their coefficients at each order. The same
occurs if the entries are computed in a threaded loop at each order.
In these cases `taylorinteg` uses the default method of `jetcoeffs!`.

In a threaded loop each iteration must write to a different destination.
If a function only needs `a[i]` from a shared array `a`, we can pass
`a[i]` directly. This allows `@taylorize` to check whether the coefficients
of that entry are known at order zero without reading the other entries.

Two calls can write to different entries of the same array. For instance,
if a loop copies all the coefficients from the auxiliary variables in a
`RetAlloc` to `a[i]`, we can use `time_slope(a[i])` after the call.
Assigning only the constant term of `a[i]` does not suffice.

For other functions that compute all the coefficients at order zero
we can give an explicit rule. For instance, suppose that
`ephemeris!(y, t)` stores the result in `y` and returns `nothing`. We
can indicate that this function need only be called at order zero with

```julia
using TaylorIntegration.TaylorizeIR: @order_zero
@order_zero ephemeris!
```

If the function returns `y`, use `@order_zero ephemeris! 1` instead.
The integer gives the position of the argument returned by the
function. At the remaining orders the call gives the same `y`.

If the function returns a new Taylor expansion, a vector or a matrix
of Taylor expansions, we can indicate the type of the result. For
example, suppose that `rotation(t)` returns a rotation matrix at time
`t`. With

```julia
@order_zero rotation::Matrix
```

the method of `jetcoeffs!` evaluates `rotation(t)` once at the beginning
of each step and saves the Taylor expansions of the matrix entries.
Use `::Taylor1` for a single expansion and `::Vector` for a vector.
The order and the type of the coefficients must be the same as those
of the time or the dependent variables.

This declaration applies to all positional methods of the function.
The quantities needed for the computation must be known at order zero
and the result must remain available throughout the step. In particular,
we cannot use this declaration for a function which needs the successive
coefficients of the dependent variables.

The original function is called at order zero, including any threaded
loops in its definition. If the only operation in a threaded loop is a
call to a function such as `ephemeris!` which stores the result in one
of its arguments, the method of `jetcoeffs!` can also omit the loop at
the remaining orders. A loop which also computes a derivative still
runs at each order.

## Previous implementation of `@taylorize`

The previous implementation is available as
`TaylorIntegration.@taylorize_legacy`. It uses
[Espresso.jl](https://github.com/dfdx/Espresso.jl) to parse the expression
defining the equations of motion. We thank Andrei Zhabinski for his help
and comments. The methods generated by this macro use
[`TaylorIntegration.RetAlloc`](@ref) for the auxiliary variables.
`TaylorIntegration.@taylorize2` uses the same parser and also defines a
method of the equations of motion with an additional argument for these
variables.

If a field `rv` of a structure is declared as `rv::RetAlloc{T}`, we can
use `rv::R` and add `R` to the type parameters of the structure. The
default constructor infers `R` from the auxiliary variables returned by
`TaylorIntegration._allocate_jetcoeffs!` for either macro. To keep the
declaration `rv::RetAlloc{T}`, use `TaylorIntegration.@taylorize_legacy`.

The limitations of the original parser still apply to these two macros.
For example, write `(a+b)+c` for a sum of three terms, use `local` for
constant parameters and avoid broadcasting. To inspect the expressions
generated by the parser, see
[`TaylorIntegration._make_parsed_jetcoeffs`](@ref).

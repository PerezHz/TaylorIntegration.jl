# [Optimizing: `@taylorize`](@id taylorize)

Here, we describe the use of the macro [`@taylorize`](@ref), which
parses the functions containing the ODEs to be integrated, allowing
[`taylorinteg`](@ref) and [`lyap_taylorinteg`](@ref) to be sped up.

For equations of motion that call other functions, see also
[Calling other functions from the equations of motion](@ref taylorize_ir).

!!! warning
    The macro [`@taylorize`](@ref) is still in an experimental state;
    be cautious of the resulting integration, which has to be tested
    carefully.

## [Some context and the idea](@id idea)

The way in which [`taylorinteg`](@ref) works by default is repeatedly calling
the function where the ODEs of the problem are defined, in
order to compute the recurrence relations that are used to construct
the Taylor expansion of the solution. This is done for each order of
the series in [`TaylorIntegration.jetcoeffs!`](@ref). These computations are
not optimized: they waste memory due to repeated allocations of some temporary
arrays, and perform some operations whose result has already been previously
computed.

Here we describe one way to optimize this: The idea is to replace the
default method of [`TaylorIntegration.jetcoeffs!`](@ref) by another
method (same function name) which is called by dispatch, and that in principle
performs better.
The new method is constructed specifically for the function
defining the equations of motion by parsing its expression. This new
method performs in principle *exactly* the same operations, but avoids
repeating some operations and the extra allocations.
To achieve the latter, the macro also creates an *internal*
function `TaylorIntegration._allocate_jetcoeffs!`, which allocates all temporary
`Taylor1` objects as well as the declared `Array{Taylor1,N}`s, which are stored
in a [`TaylorIntegration.RetAlloc`](@ref) struct for efficiency, and include arrays (of `Taylor1{T}`
objects) with up-to-three indices.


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

The initial number of methods defined for
`TaylorIntegration.jetcoeffs!` is 2; yet, since `@taylorize` was used
in [an example previously](@ref diffeqinterface), the current number
of methods is 3, as explained below.
```@example taylorize
println(methods(TaylorIntegration.jetcoeffs!)) # default methods
```
Similarly, the number of methods for `TaylorIntegration._allocate_jetcoeffs!` originally is 2, and for the same reasons it is
currently 3.
```@example taylorize
println(methods(TaylorIntegration._allocate_jetcoeffs!)) # default methods
```
Using `@taylorize` will increase this number by creating a new method
for these functions.

The macro [`@taylorize`](@ref) is intended to be used in front of the function
that implements the equations of motion. The macro does the following: it
first parses the function as it is, so the integration can still be computed
using [`taylorinteg`](@ref) as above, by explicitly using the keyword
argument `parse_eqs=false`; this also declares the function of the ODEs, whose name
is used for parsing. It then creates and evaluates a new method of
[`TaylorIntegration.jetcoeffs!`](@ref), which is the specialized method
(through `Val`) on the specific function passed to the macro as well as a specialized
`TaylorIntegration._allocate_jetcoeffs!`.

```@example taylorize
@taylorize function pendulum!(dx, x, p, t)
    dx[1] = x[2]
    dx[2] = -sin(x[1])
    return dx
end

println(methods(pendulum!))
```

```@example taylorize
println(methods(TaylorIntegration.jetcoeffs!)) # result should be 4
```

We see that there is only one method of `pendulum!`, and
there is a *new* method (four in total) of `TaylorIntegration.jetcoeffs!`,
whose signature appears
in this documentation as `Val{Main.pendulum!}`. It is
a specialized version for the function `pendulum!` (with some extra information
about the module where the function was created). This method
is selected internally if it exists (default), exploiting dispatch, when
calling [`taylorinteg`](@ref) or [`lyap_taylorinteg`](@ref). In order to integrate
using the hard-coded standard (default) method of [`TaylorIntegration.jetcoeffs!`](@ref) of the
integration above, the keyword argument `parse_eqs` has to be set to `false`.
Similarly, one can check that there exists a new method of
`TaylorIntegration._allocate_jetcoeffs!`.

Now we carry out the integration using the specialized method; note that we
use the same instruction as above; the default value for the keyword argument `parse_eqs`
is `true`, so we may omit it.

```@example taylorize
sol2 = taylorinteg(pendulum!, q0, t0, tf, 25, 1e-20, maxsteps=50000); # warm-up run
e2 = @elapsed taylorinteg(pendulum!, q0, t0, tf, 25, 1e-20, maxsteps=50000);
all2 = @allocated taylorinteg(pendulum!, q0, t0, tf, 25, 1e-20, maxsteps=50000);
e2, all2
```

We note the difference in the performance and allocations:
```@example taylorize
e1/e2, all1/all2
```

We can check that both integrations yield the same results.
```@example taylorize
sol1.t == sol2.t && sol1.x == sol2.x
```

As stated above, in order to allow opting out of using the specialized method
created by [`@taylorize`](@ref), [`taylorinteg`](@ref) and
[`lyap_taylorinteg`](@ref) recognize the keyword argument `parse_eqs`;
setting it to `false` causes the standard method to be used.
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

The speed-up obtained comes from the design of the new (specialized) method of
`TaylorIntegration.jetcoeffs!` as described [above](@ref idea): it avoids some
allocations and some repeated computations. This is achieved by knowing the
specific AST of the function of the ODEs integrated, which is walked
through and *translated* into the actual implementation, where some
required auxiliary arrays are created and reused, and the low-level functions defined in
`TaylorSeries.jl` are used.
For this, we heavily rely on [`Espresso.jl`](https://github.com/dfdx/Espresso.jl) and
some metaprogramming; we thank Andrei Zhabinski for his help and comments.

The new `TaylorIntegration.jetcoeffs!` and `TaylorIntegration._allocate_jetcoeffs!`
methods can be inspected by
constructing the expression corresponding to the function, and using
[`TaylorIntegration._make_parsed_jetcoeffs`](@ref):

```@example taylorize
ex = :(function pendulum!(dx, x, p, t)
    dx[1] = x[2]
    dx[2] = -sin(x[1])
    return dx
end)

new_ex1, new_ex2 = TaylorIntegration._make_parsed_jetcoeffs(ex)
```

The first function has a similar structure as the hard-coded method of
`TaylorIntegration.jetcoeffs!`, but uses low-level functions in `TaylorSeries`
(e.g., `sincos!` above). Temporary `Taylor1` objects as well as declared
arrays are allocated once by `TaylorIntegration._allocate_jetcoeffs!`.
More complex functions quickly become very difficult to read. Note that,
if necessary, one can further optimize `new_ex` manually.


## Limitations and some advice

The construction of the internal function obtained by using
[`@taylorize`](@ref) is somewhat complicated and limited. Here we
list some limitations and provide some advice.

- Expressions must involve two arguments at most, which requires using
  parentheses appropriately: For example, `res = a+b+c` should be written as
  `res = (a+b)+c`.  This may lead to more parentheses used in compound
  expressions than would be typical outside of the `@taylorize` context.
  It also means the sequence of operations will be explicit for a compound
  expression rather than implicit.

- Updating operators such as `+=`, `*=`, etc., are not supported. For
  example, the expression `x += y` is not recognized by `@taylorize`. Likewise,
  expressions such as `x = x+y` are not supported by `@taylorize` and should be
  replaced by equivalent expressions in which variables appear only on one side
  of the assignment; e.g. `z = x+y; x = z`. The introduction of such temporary
  variables `z` is left to the user.

- The macro allows the use of array declarations through `Array` or `Vector`, but other ways
  (e.g. `similar`) are not yet implemented. Note that certain temporary arrays
  may be introduced to avoid re-computating certain expressions; only up-to-three
  indices expressions are currently handled.

- Avoid using variables prefixed by an underscore, in particular `_T`, `_S`,
  `_N` and `__idx`, as well as `ord`; using them may lead to name collisions
  with some internal variables used in the constructed expressions.

- Broadcasting is not recognized by `@taylorize`.

- The macro may be used in combination with the [common interface with
  `DifferentialEquations.jl`](@ref diffeqinterface), for functions using the
  `(du, u, p, t)` in-place form, as we showed above. Other extensions allowed by
  `DifferentialEquations` may not be able to exploit it.

- `if-else` blocks are recognized in their long form, but short-circuit
  conditional operators (`&&` and `||`) are not.  When comparing to a
  Taylor expansion, use operators such as `iszero` for `if-else` tests
  rather than comparing against numeric literals.

- Input and output lengths should be determined at the time of `@taylorize`
  application (parse time), not at runtime.  Avoid using the length of the input as an
  implicit indicator of whether to write all elements of the output.  If
  conditional output of auxiliary equations is desired use explicit methods,
  such as through parameters or by setting auxiliary vector elements
  to zero, and assigning unwanted auxiliary outputs zero.

- Expressions which correspond to function calls (so the `head` field is
  `:call`) which are not recognized by the parser are simply copied. The
  heuristics used, especially for vectors, may not work for all cases.

- Use `local` for internal parameters, e.g., simple constant values; this improves
  performance. Do not use it if the variable is needed to be Taylor expanded
  during the integration step.

- To examine the code generated for `jetcoeffs!` and `_allocate_jetcoeffs!`
  for a specific ODE function, follow the pendulum example above; create an expression
  by wrapping the ODE function (without `@taylorize` prefix) in a `:()`-block, and
  supply the expression to `TaylorIntegration._make_parsed_jetcoeffs`.  This
  can help in debugging issues with either function generated by `@taylorize`.

- `@taylorize` supports multi-threading via `Threads.@threads`. **WARNING**:
  this feature is experimental. Since thread-safety depends on the definition
  of each ODE, we cannot guarantee the resulting code to be thread-safe in
  advance. The user should check the resulting code to ensure that it is indeed
  thread-safe. For more information about multi-threading, the reader is
  referred to the [Julia documentation](https://docs.julialang.org/en/v1/manual/multi-threading/#man-multithreading).

We recommend to skim `test/taylorize.jl`, which implements different
cases and highlights examples where the macro does not work, and how to solve the problem;
read the information that is in the comments.

Please report any problems you may encounter.

## [Calling other functions from the equations of motion](@id taylorize_ir)

Suppose we want to integrate several independent pendula and have already
written a function for the acceleration of each pendulum. Can we use this
function in the equations of motion and still compute the Taylor
coefficients one order at a time?

Julia represents the body of a function as a sequence of operations,
including calls to other functions. This is called an *intermediate
representation* (IR). The experimental macro
`TaylorIntegration.TaylorizeIR.@taylorize` uses this representation to
obtain the recursion relations for the equations of motion. We can
import this version of the macro explicitly in a new Julia session.

```@example taylorize_ir
using TaylorIntegration
using TaylorIntegration.TaylorizeIR: @taylorize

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

Some considerations when using this version of the macro follow.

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
  type declaration for `t` in the equations of motion. In `sin(t) * x[1]` the
  coefficients of `sin(t)` are computed at successive orders in time.
  For a polynomial parameter `p` in `sin(p) * x[1]`, all the coefficients
  of `sin(p)` are computed at order zero.
- At each step the equations must perform the same operations on the same
  variables at every order. A condition may depend on a parameter or on
  `constant_term(x[i])`. The number of iterations of a loop may change
  from one integration step to the next.
- For systems of ODEs, assign all the entries of `dx` and leave `x` and the
  parameters unchanged. Temporary arrays, dotted operations such as
  `sin.(x)`, and sums and products over arrays are supported. Do not retain
  references to temporary arrays between evaluations.
- We can also use `@simd` and `@inbounds` in the equations of motion.
  The operations on the Taylor coefficients need not be vectorized
  and some bounds checks may remain in the method of `jetcoeffs!`.
- In the example of the independent pendula we can replace `for i in 1:n`
  by `Threads.@threads for i in 1:n`. Each iteration updates a different
  pair of derivatives. As with the exported macro, the user must check
  that the loop is thread-safe. The default schedule, `:dynamic` and
  `:static` are supported. In these cases each group of iterations reuses
  its own temporary Taylor expansions at successive orders.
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

### Functions evaluated at order zero

In some cases a single call computes all the Taylor coefficients at
order zero. For instance, the evaluation of an ephemeris at a shifted
time gives the coefficients at all orders. Suppose that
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
of the dependent variables.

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

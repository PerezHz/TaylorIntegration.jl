# Experimental `@taylorize` using Julia IR

The experimental macro lives in [src/taylorize](../../src/taylorize).
This directory contains tests and benchmarks comparing it with the
`@taylorize` exported by TaylorIntegration.jl. Run from the root of
TaylorIntegration.jl with Julia 1.11 or later.

```sh
julia --project=benchmark/taylorize_ir -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/runtests.jl
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/benchmarks.jl
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/benchmarks.jl --reverse
```

To try the macro in a fresh session with this environment, import it explicitly.

```julia
using TaylorIntegration: taylorinteg, Taylor1
using TaylorIntegration.TaylorizeIR: @taylorize

force(q::Taylor1) = -sin(q)

@taylorize function pendula!(dx, x, n, t)
    for i in 1:n
        dx[i] = x[n+i]
        dx[n+i] = force(x[i])
    end
    return nothing
end

sol = taylorinteg(pendula!, [0.1, 0.2, 0.0, 0.0], 0.0, 10.0, 28, 1e-18, 2)
```

## How it works

The macro defines the original function and the methods of `jetcoeffs!` and
`_allocate_jetcoeffs!` specialized on `Val{f}`. It only inspects the function
signature. The distinction between primitive and derived rules follows
[Mooncake's forward mode](https://chalk-lab.github.io/Mooncake.jl/stable/developer_documentation/forwards_mode_design/).

* `IRTools.@dynamo` gives us the lowered Julia code for the argument types.
  Each transformed call receives the order `k` and the number `n` of temporary
  expansions used so far. It returns the result and the updated `n`. Julia
  dispatch selects a TaylorSeries recurrence for a supported operation or
  applies the transformation to the next helper. The result may be of
  unknown type, for example if a threaded loop captures a parameter which
  can be `nothing`. The second entry is always an `Int`. Asserting this
  type keeps it known to Julia in the rest of the equations.
* The pass leaves `Core.apply_type` unchanged. Julia uses this call to
  construct types, including the type of a closure. It needs no temporary
  expansions and does not change `n`.
* `_allocate_jetcoeffs!` evaluates the equations at order zero. Different
  iterations of a loop have their own temporary Taylor expansions. A sum
  or difference can reuse one of these expansions as described below.
  All storage belongs to the cache.
* The cache also holds the temporary arrays in the order in which the
  equations construct them. Each call to an array constructor inside a loop
  gets a separate array. A different size or element type at the beginning
  of a new step replaces the corresponding array.
* `jetcoeffs!` loops over orders 0 through `degree-1`. It starts each
  order with `n = 0` and resets the number of temporary arrays in use.
  The evaluation at order zero may require more temporary expansions
  or arrays. The remaining orders must use the same number of each.
  For vector equations we ask Julia to insert the body of the equations
  directly into the loop (inlining) for these remaining orders.
  At each order `solcoeff!` updates the state. For vector equations,
  `jetcoeffs!` copies orders 0 through `degree-1` of each derivative to
  `dx` at the end of the step. For `Taylor1` and `TaylorN` coefficients it uses
  `TaylorSeries.identity!` to copy each polynomial. This keeps `dx` and `x`
  separate even for assignments such as `dx[1] = x[2]`.

For example, `force(q) = -sin(q)` uses `tmp[n+1]` and `tmp[n+2]` for the sine
and cosine, and `tmp[n+3]` for the negation. The offset is a local variable
in the transformed function. Inlining the helper lets Julia combine these
updates into a single increment of three per pendulum. The loop length is
still a runtime value. Different numbers of pendula use the same compiled
method when the argument types are the same.

### Reusing temporary Taylor expansions

Consider `x * y + z`. At order `k`, the product uses the coefficients of
`x` and `y` up to order `k`. The addition only needs the coefficients of
order `k` of the product and `z`. We can therefore store the sum in the
same expansion as the product. At the next order the multiplication
will leave the coefficients of the sum through order `k` unchanged.

This also works for sums and differences of two expansions, squares
with a literal exponent and `abs2`. The result must be used only once
in the same block of operations, i.e., without a branch or a loop
between its computation and its use. For instance, `y = x * x` followed
by `(t - y) * y` needs the product twice. A quotient also needs its own
expansion since the recursion uses lower coefficients of the quotient.
For expansions with scalar coefficients, a single auxiliary expansion
suffices for all calls to `pow!` and for evaluation at a shifted time.

For `sum(a)` the first addition creates a new expansion. The remaining
additions in the same group of terms update this expansion. The entries
of `a` are left unchanged, as is the order of the additions.

To inspect the generated code, run the following in a fresh session.

```julia
using InteractiveUtils
include("benchmark/taylorize_ir/problems.jl")
f, p = Derived.nested!, (3, 1:3)
t, x, dx = TI.init_expansions(0.0, ones(6), 28)
j = TI._allocate_jetcoeffs!(Val(f), t, x, dx, p)
@code_typed TaylorizeIR.coefficients!(f, t, x, dx, p, j)
@code_llvm debuginfo=:none TaylorizeIR.coefficients!(f, t, x, dx, p, j)
```

## Scope

The time is real. The initial conditions can be real numbers, complex
numbers, `Taylor1` or `TaylorN` polynomials. For jet transport, use the same
order and variables for all the polynomials.
The equations must assign every derivative and leave the state and
parameters unchanged. In a threaded loop, iterations must be independent.

| Operations | Functions |
|:--|:--|
| Arithmetic | `+`, `-`, `*`, `/`, `^` with a real exponent, `sqrt`, `inv`, `muladd`, `abs`, `abs2`, `zero`, `one` |
| Exponential and logarithmic | `exp`, `expm1`, `log`, `log1p` |
| Trigonometric | `sin`, `cos`, `sincos`, `sinpi`, `cospi`, `sincospi`, `tan`, `asin`, `acos`, `atan`, `deg2rad`, `rad2deg` |
| Hyperbolic | `sinh`, `cosh`, `TaylorSeries.sinhcosh`, `tanh`, `asinh`, `acosh`, `atanh` |

Sums and products of three or more terms use the binary recursions from
left to right. For two Taylor expansions, `atan(y, x)` uses the series for
`atan(y/x)` and sets the constant term according to the quadrant. This
requires a nonzero constant term in `x`.

### Temporary arrays, broadcasting and reductions

[arrays.jl](../../src/taylorize/arrays.jl) provides rules for ordinary arrays of Taylor
expansions. These include `Array{S}(undef, ...)`, `Vector{S}`, `Matrix{S}`,
`similar`, `zeros`, `ones`, `fill`, `copy` and vector and matrix slices.
Elements of an uninitialized array must be assigned before they are read.
The equations may update the derivatives and temporary arrays. References
to these arrays must not be kept between evaluations.

For `a = similar(q)` followed by `a[i] = v`, the transformation keeps
the result of the constructor rule. This lets `assign!` store `v`
without searching the cache for `a`. Other calls receive the array
itself. For instance, a method specialized on `Vector{Taylor1{T}}` still
applies. If a helper returns an array, the assignment checks the
destination since the helper might return the state or a parameter.

A function defined inside the equations can use an array from the
enclosing function. Julia calls this a *captured* variable. When the
reference to the array cannot change during the call, the prototype
checks once on entry whether it belongs to the cache. In that case
the loop can write to the array without repeating the search. Otherwise
the usual check takes place at the assignment, so the same function
can also read the state without modifying it.

For `a[i] = x - y`, the subtraction can write directly to `a[i]`.
The same applies to addition, multiplication, division and real powers.
The array must come from `similar` or an uninitialized array constructor.
The two calls must be adjacent in the same block of Julia IR. The
assignment must be the only use of the array apart from reading elements.

At order zero the prototype assigns an expansion from `tmp` to each
element and records the last index written. If the indices are strictly
increasing, the remaining orders use the expansion in `a[i]` directly.
There is no need to look it up in `tmp` or repeat the assignment. The
offset in `tmp` still advances by the same amount. Repeated or decreasing
indices keep the original assignments. Each step checks the indices anew.

For a dotted expression such as `dq .= sin.(q .+ t) .* q .^ 2`, Julia
builds a single broadcast expression. The prototype applies the scalar
rules at each index and writes the result to `dq`. For an expression
such as `s = sin.(q)`, it also reserves an array for `s`. Overlapping
views can require a copy of the source during assignment.

The rules for `sum`, `prod`, `reduce` and `mapreduce` cover sums and
products over a whole array of Taylor expansions, including mapped
operations such as `sum(abs2, q)`. Reductions along selected dimensions,
reductions over generators and arbitrary array types are outside this experiment.

Within a step the same operations on the same operands must run at every
order. Conditions may depend on parameters or on `constant_term`. The
prototype checks the number of temporaries and rejects direct coefficient
access. It cannot detect every change of operands or arbitrary side effect.
A longer path at the start of another step can allocate additional storage.
A new cache is required for a change of dimension or Taylor order.

Use `parse_eqs = false` to check a new example. An unsupported rule during
cache initialization can trigger TaylorIntegration's usual warning and
fallback. An error after initialization propagates to the caller.

### Nested calls to `jetcoeffs!`

[delays.jl](delays.jl) computes the expansion of a driven oscillator at
the beginning of a step and evaluates it at two earlier times. The
outer problem uses both delayed states. The inner problem has its own
method of `jetcoeffs!` and its own cache, as in PlanetaryEphemeris.jl.

[nested.jl](../../src/taylorize/nested.jl) provides rules for `numtype`, `order`,
`Taylor1(T, degree)`, `Taylor1(x, degree)` and vector comprehensions of
Taylor expansions. The order and coefficient type must agree with those
of the outer problem. For Float64 the independent variable can also be
written as `Taylor1(degree)`.

A call to `jetcoeffs!(Val(f!), t, x, dx, params, rv)` needs two distinct
temporary vectors of fresh Taylor expansions. The time and parameters
must be known to all orders. The rules accept `isbits` values,
tuples, named tuples and arrays of supported parameters. Use a separate
cache `rv` for the inner equations, with the same order as the outer ones.

The prototype computes the inner solution at order zero and saves the
coefficients of both `x` and `dx`. At subsequent orders the constructors
restore the initial conditions and the call restores the saved solution.
Expressions on either side of the call thus see the corresponding values.

For `evaluate(x, u - τ)`, even the constant term can depend on all orders
of `x`. The prototype applies the Horner recurrence of TaylorSeries once
per step. It requires complete expansions for both `x` and the time shift.
An independent variable shifted by a real constant satisfies this condition.

If the argument has the form `b + m*u`, each multiplication in the
recurrence uses only two coefficients. The coefficient of order `r > 0`
of the product is `c[r-1]*m + c[r]*b`. Updating the coefficients in
decreasing order allows us to reuse `c`. After multiplying `l` times,
only coefficients through order `l` can be nonzero. This reduces the
number of operations for a polynomial of order `n` from order `n^3`
to order `n^2`. For other arguments or a nonfinite result the prototype
uses the general recurrence in TaylorSeries.

## Equations of motion

[dynamics.jl](dynamics.jl) includes a driven pendulum, the planar circular
restricted three-body problem from [test/common.jl](../../test/common.jl)
and the Newtonian N-body problem. In the last example only `nbody!` needs
`@taylorize`. For each pair of bodies, `pair!` calls `inverse_cube` and adds
the contributions to both accelerations. Each pair uses its own temporary
expansions, so the workspace grows quadratically with the number of bodies.

To integrate the system of eight bodies in the benchmarks, run the
following in a fresh session.

```julia
include("benchmark/taylorize_ir/problems.jl")
q, μ = planetary_system(8)
sol = taylorinteg(Derived.nbody!, q, 0.0, 2π, 28, 1e-18, μ)
```

The initial conditions describe a unit mass and smaller masses on
inclined orbits. The tests compare the Taylor coefficients and solutions
with generic integration and check conservation of energy and linear
momentum. They also check a circular two-body orbit in both directions
and the Jacobi constant of the restricted three-body problem.

[array_problems.jl](array_problems.jl) includes the coupled harmonic
oscillators from [test/taylorize.jl](../../test/taylorize.jl) and the
Kuramoto model. The former uses a temporary matrix and a vector. The
latter computes the sums of the sines and cosines of the phases and
broadcasts the resulting coupling over the oscillators.

## Benchmarks

The driver compares the exported macro and the prototype on identical
equations. An asterisk in the output indicates that the method fell back
to generic integration. To include a previous revision of the prototype,
set `TAYLORIZE_IR_BASELINE` to the path of its `TaylorizeIR.jl`. Keep
any files it includes, such as `arrays.jl` and `nested.jl`, in the same directory.
The following commands use the revision before adding complex and
`Taylor1` initial conditions. Add the package project to the load path
so that the previous implementation can load PrecompileTools.

```sh
baseline="$(mktemp -d)"
git archive 0e122878 src/taylorize | tar -x -C "$baseline"
export TAYLORIZE_IR_BASELINE="$baseline/src/taylorize/TaylorizeIR.jl"
export JULIA_LOAD_PATH="@:$PWD:@stdlib"
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/benchmarks.jl
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/benchmarks.jl --reverse
```

BenchmarkTools measures cache initialization separately from repeated
`taylorinteg!` calls after warmup. The examples in `benchmarks.jl` use
order 28, absolute tolerance 1e-18, a reusable cache, no dense output and
`copy_solution = Val(false)`. The driver checks the selected method and
compares time and state arrays before reporting the results. Ratios use
the time for the exported macro as the denominator.

Append `--jet-transport` to compare the exported macro and the IR macro on
six of these examples with `TaylorN` initial conditions. Each coordinate
has an independent variation of size 1e-4, with terms through order two.
Append `--coefficients` to run the Riccati equation with a complex initial
condition and the pendulum with `Taylor1` initial conditions of order four.
Both options check the solutions against generic integration.

The `tmp` column counts the temporary Taylor expansions for both the
dependent variables and the time.
It excludes the state, the derivatives and the shared auxiliary expansion.
A dash indicates a method that does not use `j.tmp`.

For the cost of defining the equations and compiling the first solve,
run each of the following in a fresh process.

```sh
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/latency.jl current
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/latency.jl previous
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/latency.jl ir
```

The `previous` option loads the source of the earlier macro before
timing the definitions. To include the effect of package precompilation
in both versions, run `latency.jl ir` in each of the two checkouts.

### NEOs.jl

[neos.jl](neos.jl) integrates asteroid 2023 DW for one year forwards and
backwards from JD 2460000.5. It uses the initial state from the propagation
tests in NEOs.jl, the installed solar system ephemeris, ten perturbing
bodies, order 15 and absolute tolerance 1e-12.

To run this optional benchmark, add an instantiated NEOs.jl checkout
to the load path. The same `TAYLORIZE_IR_BASELINE` setting applies.
Append `--reverse` to run the methods in reverse order.

```sh
julia --project=benchmark/taylorize_ir -t 1 -e \
    'push!(LOAD_PATH, abspath(ARGS[1])); include("benchmark/taylorize_ir/neos.jl")' \
    /path/to/NEOs.jl
```

The reference is the method of `jetcoeffs!` shipped with NEOs.jl. The two
prototypes call the serial method of `NEOs.newtonian!` with the same
dynamical parameters. In [neos_model.jl](neos_model.jl) we use
`@order_zero` for the evaluation of an ephemeris component, since the
shift computes all coefficients at once. The earlier prototype uses
separate methods of `Jet` for the selection of the segment and the
evaluation of each component. The driver also measures
`jetcoeffs!` separately and compares the state and derivative coefficients
at the initial epoch and the time and state arrays with `parse_eqs = false`.

Append `--jet-transport` after the path to NEOs.jl to run both directions
with `TaylorN` and `NEOs.Taylor1S` initial conditions. For `TaylorN` we
vary all six coordinates independently up to order two. For `Taylor1S`
we vary all coordinates along a single direction up to order four.
In each case we multiply the variations by 1e-8. The earlier prototype
is omitted. As above, use `--reverse` to reverse the order of the methods.

[neos_latency.jl](neos_latency.jl) measures compilation of the larger
`nongravs!` model for the same asteroid over 0.1 years, with all three
non-gravitational parameters initially zero. Use `current` for the method
in NEOs.jl or `ir` for the experimental macro. Append `--jet-transport`
for order two in nine variables or `--taylor1s` for order four along a
single direction. Use `-t 2` to run the threaded equations.
With `ir --direct`, call `NEOs.nongravs!(dx, x, p, t)` and let NEOs
choose the method using `p.threads` and the number of threads. Julia can
then compile both methods. By default the benchmark selects the method
before compilation using `Val(false)` or `Val(true)`.
Run each case in a fresh Julia process.

Append `--ephemeris` to check the Taylor coefficients obtained with
`evalpoly` against the serial evaluation of the solar system ephemeris
in NEOs. Both methods use the same segment and active columns. The
coefficients of the polynomials are copied before timing. The timing
of `jetcoeffs!` includes the integration of one variable per column.

```sh
julia --project=benchmark/taylorize_ir -t 1 -e \
    'push!(LOAD_PATH, abspath(popfirst!(ARGS))); include("benchmark/taylorize_ir/neos_latency.jl")' \
    /path/to/NEOs.jl ir --jet-transport
```

Constructing a `PropagationBuffer` for `NEOs.nongravs!` can already compile
its method of `jetcoeffs!`. To obtain the same dynamical parameters before
timing either method we use a function calling the serial equations without
the macro. We also use this function for the reference integration.
With two threads the method shipped by NEOs.jl and the IR method both
reuse tasks at successive orders. The IR method follows the
`Threads.@threads` loops in the equations.

The script measures the first call to `init_cache`, the first solve and
the time spent compiling during both calls. It then checks the coefficients
and the solution and measures repeated calls to `jetcoeffs!` and `taylorinteg!`.

### PlanetaryEphemeris.jl

[orientation.jl](orientation.jl) evaluates the DE430 model of Earth
orientation at order 15 using the scalar equations and the rotation
matrices in PlanetaryEphemeris. It checks the coefficients against
`c2t_jpl_de430` and times both the in-place method and the computation
of the Taylor coefficients for a system with the nine matrix entries
as derivatives. Run it as below, replacing `de430.jl` by `orientation.jl`.

[de430.jl](de430.jl) uses the J2000 initial conditions in PlanetaryEphemeris
0.15.1, 354 bodies, 2,137 state variables and order 4. It checks the state
and derivative coefficients at each order against generic integration and
times a preallocated step of 0.001 days with absolute tolerance 1e-10.
The last column gives the maximum absolute difference in the coefficients.

Add an instantiated environment containing PlanetaryEphemeris to the load
path. The optional flags `--small` and `--reverse` select the 11-body
problem and reverse the order of the methods, respectively. Use `--current`
or `--ir` to time a single method in a fresh Julia process. The full
problem needs several GiB of memory and can take several minutes to compile.

```sh
julia --project=benchmark/taylorize_ir -t 1 -e \
    'push!(LOAD_PATH, abspath(ARGS[1])); include("benchmark/taylorize_ir/de430.jl")' \
    /path/to/environment
```

Both prototypes call the original `PlanetaryEphemeris.DE430!`.
In [de430_model.jl](de430_model.jl) we use `@order_zero` for the
inertia matrix, its time derivative and the Earth orientation matrix.
The delayed positions and the time are known to all orders at the
beginning of each step. In particular, the coefficient of order `k`
of the derivative requires the coefficient of order `k+1` of the
original expansion.

If a previous revision includes its own `de430_model.jl`, keep it
next to its `TaylorizeIR.jl` to use the
corresponding rules. These use the package functions for the inertia and
rotation matrices. Earlier prototypes used a separate rule to run the
threaded loops on a single Julia thread. The IR macro now handles these
loops directly. Use `-t 2` with `--ir --small` to check two threads.

The function `planet!` passes all its arguments to `DE430!` unchanged.
In this case the macro lets Julia decide whether to inline the call.
Compiling the equations separately allows Julia to use the same method
at order zero and at the remaining orders.

The inner expansion for the delayed tidal interactions uses the 11-body
method of `jetcoeffs!` supplied by PlanetaryEphemeris. The outer expansion
uses the prototype. No package source files need to be changed.

The `init s` column gives the time in seconds for the first call to
`init_cache`. For the first method this precedes the reference integration,
which can itself compile some of the methods. The `compile s`
column gives the portion spent compiling during that call. The timings
exclude the construction of the parameters and compilation of the
inner system. Use a fresh Julia process for each comparison of first
calls since earlier calls may have compiled some of the methods.

To compare with an earlier version of the IR macro in `src`, instantiate
the benchmark environment in a separate checkout. For NEOs.jl use the
same `neos_latency.jl` in both runs and change `--project` to point to
the environment in each checkout. For DE430 keep the `de430_model.jl`
of each revision, since the rules for threaded loops differ.

## Checking which methods are used

The package tests run [the same examples](../../test/taylorize.jl)
in [separate modules](../../test/taylorize_macros.jl) with each macro.
This allows us to call the methods generated for the equations of
motion directly. Tests of the parser and of the additional method of
the equations generated by `@taylorize2` apply only to the original macro.

When testing a package that already defines methods of `jetcoeffs!`,
check both `cache.parse_eqs === Val(true)` and
`cache.rv isa TaylorIntegration.TaylorizeIR.Jet`. The first check alone
also succeeds for the methods generated by the original macro. Compare
all coefficients of the solution and the coefficients through order
`order(t)-1` of the derivatives with the default method.

We made the following substitutions in separate copies of the packages.

* For PlanetaryEphemeris 0.15.1 we applied the macro to both `DE430!`
  and `NBP_pN_A_J23E_J23M_J2S_threads!` in place of the methods supplied
  by the package. We used the rules in [de430_model.jl](de430_model.jl)
  and made the type of the auxiliary variables in `DE430Params` a type
  parameter. Both systems gave the same coefficients as the default
  method for 11 bodies at order 4 on one Julia thread.
* For NEOs 0.46.3 we used the serial equations of `newtonian!`,
  `sunearthmoon!`, `gravityonly!` and `nongravs!` with the rules in
  [neos_model.jl](neos_model.jl). The last two models also require
  computing the Earth orientation matrix with `t2c_earth!` at order zero.
  Since this name refers to a function in PlanetaryEphemeris, we defined
  a function in NEOs calling `t2c_earth!` and applied the rule to it.
  We allowed the cache in `PropagationBuffer` to use either type of
  auxiliary variables. For asteroid 2023 DW at order 15 the coefficients
  and the five steps of a propagation over 0.1 years agreed exactly with
  the default method for all four models. We repeated this check with
  `TaylorN` of order two in six variables (nine for `nongravs!`) and
  `Taylor1S` of order four. In all eight cases `PropagationBuffer` used
  the IR method and the coefficients and solutions agreed exactly.

### Jet transport

The time and state can have different coefficient types. For example,
with `TaylorN{Float64}` initial conditions the dependent variables are of
type `Taylor1{TaylorN{Float64}}`, while the time and a time shift such as
`t - 0.25` are of type `Taylor1{Float64}`. The same method of `jetcoeffs!`
applies in ordinary integration and jet transport. The cache stores the
temporary expansions of these two types in `tmp` and `times`, respectively.
They are the same vector when the two coefficient types agree.

The temporary expansions of the dependent variables are obtained from
`zero(x[1])` for a system of ODEs. This preserves the variables and order
of the initial conditions, even when they differ from the defaults.
A parameter of type `TaylorN` is constant with respect to time. For
example, in `x' = p*x`, the constant coefficient of the expansion of `p`
in time is the whole polynomial. A change of variables or order requires
a new cache.

We ran [benchmarks.jl](benchmarks.jl) with `--jet-transport` on Julia
1.13.2 with one thread, TaylorSeries 0.23.6 and IRTools 0.4.27. Each
pair gives the median time in μs for a preallocated solve after compilation,
first in the order of the columns and then with `--reverse` in a fresh
process. Both macros used their specialized methods. All step times and
solutions agreed exactly with generic integration.

| Problem | Steps | Exported `@taylorize` | IR |
|:--|--:|--:|--:|
| Riccati | 14 | 160.88 / 159.67 | 162.79 / 163.04 |
| Pendulum | 105 | 1681.42 / 1656.88 | 1707.79 / 1717.58 |
| Lorenz | 35 | 1130.54 / 1143.56 | 1159.81 / 1140.88 |
| Kepler | 39 | 3328.54 / 3358.25 | 3339.58 / 3359.85 |
| Kepler loops | 39 | 3491.58 / 3467.35 | 3403.29 / 3338.67 |
| Restricted three-body problem | 141 | 23645.31 / 23481.96 | 22904.75 / 22804.12 |

The median ratio of the IR time to the time with the exported macro was
1.008 and 0.999 in the two runs. Allocations per solve agreed for the
first five problems. For the restricted three-body problem they decreased
from 50,784 to 3,408.

For the one-year propagation of asteroid 2023 DW we ran [neos.jl](neos.jl)
with `--jet-transport` in both orders. The reference was the method of
`jetcoeffs!` generated by the exported macro and shipped with NEOs 0.46.3.
The table gives median times in ms after compilation. Both methods took
36 steps forwards and 42 backwards and agreed exactly with the default
method in both directions.

| Coefficients | Direction | NEOs.jl | IR | Allocations in NEOs.jl | Allocations with IR |
|:--|:--|--:|--:|--:|--:|
| `TaylorN` | Forwards | 20.272 / 20.623 | 19.439 / 19.703 | 1368 | 1332 |
| `TaylorN` | Backwards | 23.280 / 24.159 | 22.602 / 23.217 | 1591 | 1549 |
| `Taylor1S` | Forwards | 1.569 / 1.530 | 1.569 / 1.605 | 36 | 0 |
| `Taylor1S` | Backwards | 1.811 / 1.799 | 1.856 / 1.813 | 43 | 1 |

Cache initialization used 1,381,232 bytes instead of 2,854,416 for
`TaylorN`, and 386,896 bytes instead of 495,152 for `Taylor1S`. After
initialization a call to `jetcoeffs!` alone made one allocation of 160
bytes with the NEOs.jl method and none with the IR method for both types.

### Complex initial conditions and jet transport with Taylor1

We used Julia 1.13.2 with one thread, TaylorSeries 0.23.6 and IRTools
0.4.27 on Apple Silicon. Each pair gives the median time in μs for
a preallocated integration with `--coefficients`, first in the order
of the columns and then with `--reverse` in a fresh process. The
integration order was 28. For the pendulum the initial conditions
were polynomials of order four in one variable.

| Problem | Exported `@taylorize` | IR at `0e122878` | IR with complex and Taylor1 coefficients |
|:--|--:|--:|--:|
| Riccati, `ComplexF64` | 8.58 / 8.29 | 45.54 / 44.08 | 9.46 / 9.08 |
| Pendulum, `Taylor1{Float64}` | 492.21 / 476.96 | 7494.62 / 7300.50 | 501.96 / 511.96 |

At `0e122878` both examples used the default method, with 1,176 and
197,614 allocations per integration, respectively. Both macros now
use the specialized methods, with 0 and 424 allocations, respectively.
All step times and solutions agreed exactly with the default method.
For the other 18 examples and the six examples with `TaylorN` initial
conditions the number of allocations per integration was unchanged
from `0e122878`. Initializing a cache for a system of ODEs used 16
additional bytes.

For the first integration of three pendula we ran [latency.jl](latency.jl)
in three fresh processes per method, after precompiling each revision.
The median time to define the equations, initialize the cache and
integrate was 2.622 s with the exported macro, 0.553 s with the IR
macro at `0e122878` and 0.583 s with these changes.

### Threaded loops

With the default schedule, `:dynamic` or `:static`, `Threads.@threads`
divides the iterations into groups. Julia passes the index of the group
to the function executing the loop body. The IR macro uses this index to
select the temporary expansions and arrays for each group. A task can
move between threads without changing its group. The implementation uses
`Threads.threading_run`, an internal function of Julia, and relies on the
same partition of the iterations at each Taylor order.

Each call to a threaded loop uses a different temporary array to store
these auxiliary variables. This is needed, for instance, when a serial
loop contains a threaded loop. A task can assign entries of an array
created before the threaded loop. The user must ensure that iterations
do not modify the same entries. The `:greedy` schedule can change the
assignment of iterations between orders. Here the integrator issues a
warning and uses the default method.
This check takes place before starting the task that supplies the loop
indices through a `Channel`. Other calls to the same `Channel` constructor
with a function, a size and keyword arguments are also unsupported.

In [threads.jl](../../src/taylorize/threads.jl) each call to `jetcoeffs!`
starts tasks only when it reaches a loop with the default or `:dynamic`
schedule. If the calling task belongs to the default thread pool, it
runs the first group of iterations. Otherwise, all groups run on new
tasks in the default pool. Each subsequent loop uses the same tasks
and its own auxiliary variables. This also works if the equations
contain no threaded loop during allocation and use one in a later step.
Julia schedules `:static` and nested threaded loops separately.

The values captured by the loop body can change with the order.
We store the current body in a temporary vector with the corresponding
element type. Setting `ready` to `true` tells a worker that the body is
available. The worker sets it to `false` after computing the coefficients
of its group. Only then can the calling task use the results and empty
the vector. These assignments and the corresponding reads are atomic.
For short loops the tasks check the flag directly before yielding to
Julia's scheduler. On return from `jetcoeffs!`, including in case of an
error, all tasks started by the method have finished.

A local function may use a field of the parameters whose type is
`Union{Nothing,T}`, where `T` is concrete. When Julia constructs the
function, the IR method uses the declared type of this field. This
gives the function the same concrete type for either value of the
field. The value itself can change from one step to the next. This
also applies to a local function called within a threaded loop.

In [neos_model.jl](neos_model.jl) and [neos_latency.jl](neos_latency.jl)
we use two declarations for the model `nongravs!`.

```julia
TaylorizeIR.@order_zero NEOs._evaluate_ephemeris_component!
TaylorizeIR.@order_zero NEOs.t2c_earth! 1
```

The first function returns `nothing` and the second returns the matrix
passed as its first argument. The original functions compute all the
coefficients at order zero. Neither requires temporary Taylor expansions
or arrays from `Jet`. These declarations are used only in the benchmarks.

The IR method checks for a single such call in a threaded loop over an
integer range. Its arguments may include an entry of a vector of indices,
as in `active[i]`. Calls with other operations or changes in the control
flow are evaluated at each order. In the threaded `nongravs!` example
this leaves three loops over the ephemerides at order zero and three
loops for the accelerations at each order. At order 15 there are 48
calls to the threaded loops instead of 90.

[threaded.jl](threaded.jl) checks the coefficients of 16 and 2,048
independent equations against the default method. It compares the two
macros on the same threaded loop and also measures the serial IR method
at order 16. Append `--orders` to compare orders 4, 16 and 32. The
timings exclude compilation.

```sh
julia --project=benchmark/taylorize_ir -t 2 benchmark/taylorize_ir/threaded.jl
julia --project=benchmark/taylorize_ir -t 2 benchmark/taylorize_ir/threaded.jl --reverse
```

To include the previous IR method, instantiate the benchmark environment
at `9cd61fda` in another checkout. Run the same script with
`--project` pointing to that environment. The output includes the path
of TaylorIntegration.jl, the size of the default thread pool and the
pool of the calling task.

### Functions evaluated at order zero

We compared the declarations above with the methods at `66c22b99` on
Julia 1.13.2 with two threads in the default pool. We alternated the
three methods after compilation. The entries give the range of the
median ratios of the new time to the time of each of the other methods.
We took the ratio for each repetition, since the timings of successive
calls could vary considerably.

| Equations | Relative to the exported macro or the NEOs method | Relative to IR at `66c22b99` |
|:--|--:|--:|
| 16 independent equations | 0.217–0.229 | 0.934–0.949 |
| 2,048 independent equations | 0.792–0.812 | 1.001–1.003 |
| `nongravs!`, `Float64` | 0.911–0.916 | 0.992–0.994 |
| `nongravs!`, `TaylorN` | 0.988–0.998 | 0.997–1.004 |

For [threaded.jl](threaded.jl) we measured `jetcoeffs!` at order 16
in two runs. For [neos_latency.jl](neos_latency.jl) we measured five
integration steps at order 15 in three runs with NEOs 0.46.3. Both IR
methods made 10 allocations (704 bytes) per call to `jetcoeffs!` for
either type of initial conditions. The method in NEOs made 190
allocations (17,296 bytes). All coefficients, step times and states
agreed with those obtained with `parse_eqs = false`.

In separate Julia processes we also timed cache initialization and
the first integration, including compilation. The following are single
measurements in seconds. The bytes allocated during cache initialization
increased by about 250 MB for either type of initial conditions with
respect to `66c22b99`.

| Initial conditions | NEOs | IR at `66c22b99` | IR with `@order_zero` |
|:--|--:|--:|--:|
| `Float64` | 24.71 | 10.64 | 10.53 |
| `TaylorN` | 39.74 | 18.67 | 18.15 |

### Optional parameters and threaded loops at order zero

We used Julia 1.13.2 with two threads in the default pool and the
calling task in the interactive pool. We loaded the previous IR method
from `fd2b3329` in a separate module. After compilation we alternated
the three methods, changing their order at each repetition. Each entry
gives the range of the two median times. Other processes were using
the same machine.

For the independent equations in [threaded.jl](threaded.jl) we measured
calls to `jetcoeffs!` at order 16. Both IR methods made 10 allocations
per call. The exported macro made 208.

| Equations | Exported `@taylorize` (μs) | IR at `fd2b3329` (μs) | IR (μs) |
|:--|--:|--:|--:|
| 16 | 134.5–136.3 | 34.2–34.3 | 30.6–31.3 |
| 2,048 | 1,200–1,234 | 915–948 | 918–949 |

For `nongravs!` we used the five steps in [neos_latency.jl](neos_latency.jl)
with NEOs 0.46.3 and Taylor order 15. The first column of times uses
the specialized method distributed with NEOs. We checked the coefficients,
step times and states against the serial equations with `parse_eqs = false`.
All agreed exactly.

| Initial conditions | NEOs (ms) | IR at `fd2b3329` (ms) | IR (ms) |
|:--|--:|--:|--:|
| `Float64` | 0.673–0.703 | 0.827–1.006 | 0.640–0.831 |
| `TaylorN` | 20.42–21.06 | 20.63–21.04 | 20.45–20.78 |

For each repetition we also took the ratio of the integration time
to that at `fd2b3329`. In both runs the median ratio was 0.77 for
`Float64` and 0.99 for `TaylorN`. A separate check counted 151 calls
to the method of `Jet` for the active ephemeris components at order zero
and none at subsequent orders.

For both types of initial conditions the number of allocations per
call to `jetcoeffs!` decreased from 175 (19,904 bytes) to 10 (704 bytes).
Of the 165 allocations, 60 corresponded to the field `acceph`, 60 to
`poteph` and 45 to `UJ_interaction`. The method in NEOs made 190
allocations. These measurements exclude cache initialization and the
first integration.

### Reuse of tasks in `fd2b3329`

With Julia 1.13.2 and two threads in the default pool, the calling task
belonged to the interactive pool. At orders 4, 16 and 32 the exported
macro and the IR method at `9cd61fda` made 52, 208 and 416 allocations
per call to `jetcoeffs!`, respectively. Reusing the tasks gave 10
allocations (704 bytes) at all three orders. With four threads at order
16 the count decreased from 368 to 20.

The table gives the median times in μs per call to `jetcoeffs!` at
order 16 with two threads. We ran the methods in both orders, one Julia
process at a time. The exported macro and the serial method were run
in both checkouts. We give the range of the medians in each case.

| Equations | Exported `@taylorize`, threaded | IR at `9cd61fda`, threaded | IR reusing tasks | IR, serial |
|:--|--:|--:|--:|--:|
| 16 | 85.25–85.29 | 85.29 | 19.92 | 4.46–4.50 |
| 2,048 | 952.58–973.29 | 805.33–829.04 | 689.33–716.00 | 934.17–938.33 |

For 16 equations the serial method was still faster. In a separate
run of [benchmarks.jl](benchmarks.jl) with one thread, all 18 problems
gave the same times and states with zero allocations per preallocated
integration for both IR methods. The median ratio of solve times to
those at `9cd61fda` was 1.016. This run overlapped with the tests.

We also ran [neos_latency.jl](neos_latency.jl) with two threads and
NEOs 0.46.3. The method in NEOs already reuses tasks. Each entry gives
the elapsed time in seconds for cache initialization and the first
solve in a fresh Julia process, followed by the median time in
milliseconds for subsequent integrations of five steps.

| Initial conditions | NEOs (s, ms) | IR at `9cd61fda` (s, ms) | IR reusing tasks (s, ms) |
|:--|--:|--:|--:|
| `Float64` | 24.71, 0.686 | 8.84, 3.201 | 10.30, 0.786 |
| `TaylorN` | 36.73, 20.58 | 17.91, 23.81 | 17.97, 19.34 |

For both types of initial conditions the coefficients, step times and
states agreed exactly with the serial reference. A call to `jetcoeffs!`
made 190 allocations with the method in NEOs, 1,560 with the previous
IR method and 175 when reusing tasks. There is still a cost to waiting
for each group of iterations, particularly for real initial conditions.
The timings depend on the other tasks running at the same time. For
instance, when running the tests concurrently, the last column gave
1.080 ms and 20.31 ms for the two integrations after compilation.

### Compilation of large systems at `9cd61fda`

We used Julia 1.13.2 on one thread, TaylorSeries 0.23.6, IRTools 0.4.27,
NEOs 0.46.3 and PlanetaryEphemeris 0.15.1. The first column of measurements
uses the methods of `jetcoeffs!` shipped with the respective packages.
The previous IR method is the one at `9937e2d3`. For DE430 that revision
used a rule in the benchmark to execute each threaded loop on one thread.

Each entry gives the compilation time in seconds and the median time in
milliseconds for subsequent integrations with the same cache. For NEOs
we include compilation during cache initialization and the first solve.
For DE430 we measure compilation during initialization of the outer system
only. Each first call used a fresh Julia process. Some runs overlapped
with tests. The two measurements for the IR method with `TaylorN` give
an indication of the variation in the timings.

| Problem | Package (s, ms) | IR at `9937e2d3` (s, ms) | IR (s, ms) |
|:--|--:|--:|--:|
| NEOs `nongravs!`, real initial conditions | 19.59, 0.553 | 16.60, 0.519 | 14.68, 0.530 |
| NEOs `nongravs!`, `TaylorN` | 40.93, 35.37 | 73.15, 34.26 | 41.10–44.56, 33.16–37.08 |
| DE430, 11 bodies | 236.95, 1.338 | 70.51, 1.105 | 50.96, 1.136 |

The IR method gave the same coefficients as the default method for all
three problems. For NEOs the step times and states agreed exactly. Neither
IR method allocated in `jetcoeffs!` for NEOs. With `TaylorN` coefficients
we let Julia decide whether to inline the operations on polynomials. For
real coefficients we retain the inlining of the arithmetic. Allocating a
new temporary array also takes place outside the inlined part of the code.

All 18 problems in `benchmarks.jl` gave the same times and states in
both revisions of the IR macro, with zero allocations per preallocated
integration. The median of the ratios of solve times to those at
`9937e2d3` was 1.014.

With two threads the IR method for the 11-body DE430 problem took 48.41 s
to initialize and 1.397 ms per subsequent step. The largest absolute
difference in the coefficients was zero. These timings do not include
the construction of `DE430Params` and do not measure the 354-body problem.

For `nongravs!` we repeated the comparisons with two threads, one
process at a time. The first two columns give elapsed times for cache
initialization and the first solve together. We use elapsed time here
since compilation on different threads can overlap. The last two columns
give median times for subsequent integrations of five steps.

| Initial conditions | First, NEOs (s) | First, IR (s) | Solve, NEOs (ms) | Solve, IR (ms) |
|:--|--:|--:|--:|--:|
| `Float64` | 22.95 | 9.29 | 0.665 | 3.146 |
| `TaylorN` | 34.68 | 16.75 | 19.19 | 22.08 |

The coefficients, step times and states agreed exactly with the serial
reference in all four cases. A call to `jetcoeffs!` made 190 allocations
with the NEOs method and 1,560 with the IR method for either coefficient
type. The latter count was 30,631 before keeping the type of the offset
known to Julia. At this revision each order still started tasks for the
six threaded loops.
For the real initial conditions the serial method was faster with both
macros. For jet transport the work per iteration was larger and both
methods benefited from threading.

## Measurements with the macro in TaylorIntegration.jl

We used Julia 1.13.2 with one thread, TaylorSeries 0.23.6 and IRTools
0.4.27. Each entry below is the median time in seconds for three fresh
processes running [latency.jl](latency.jl). The total includes defining
the equations for three pendula, initializing the cache and integrating
for the first time. It excludes loading and precompiling the package.
For the last two rows we used the same code with and without the small
example in `@compile_workload`.

| Method | Definition | Cache | First solve | Total |
|:--|--:|--:|--:|--:|
| Exported `@taylorize` | 3.14 | 0.23 | 0.04 | 3.42 |
| Prototype at `51c0a906` | 0.07 | 1.63 | 0.03 | 1.73 |
| IR without the example | 0.10 | 3.26 | 0.11 | 3.47 |
| IR with the example | 0.04 | 0.59 | 0.03 | 0.67 |

The first two rows also use the precompiled package. In particular,
both versions of the IR macro use IRTools. To measure the effect of
the example, compare the last two rows.

After compilation we ran [benchmarks.jl](benchmarks.jl) in both orders.
All 18 problems gave identical times and states with zero allocations
per preallocated solve for both versions of the IR macro. The median
ratio of solve times to those of the prototype was 1.00 in both runs.
For the 12 problems where the exported macro produced a specialized
method, the median increase over that method was 0.5–0.7%. Individual
results varied. The loop over 16 pendula took 7–10% longer, while the
restricted three-body problem took 18–24% less time. The time delays
took 17.5–17.7 μs compared with 67–68 μs for the exported macro.

For the one-year propagation of asteroid 2023 DW, we also ran
[neos.jl](neos.jl) in both orders. The table gives the range of median
times after compilation. All three methods gave the same times and
states as the default method in both directions.

| Method | Forwards (μs) | Backwards (μs) | Allocations forwards | Allocations backwards |
|:--|--:|--:|--:|--:|
| NEOs 0.46.3 | 457–496 | 537–538 | 36 | 43 |
| Prototype at `51c0a906` | 416–444 | 489–502 | 0 | 1 |
| IR in TaylorIntegration.jl | 411–424 | 484–516 | 0 | 1 |

Compilation of large equations still takes considerable time. For the
11-body problem at order 4, computing and comparing the coefficients
of the inner and outer systems took about 66 and 92 seconds, respectively.
More than 99% of both times was spent compiling. The 354-body problem
uses the same argument types and requires 8,259,916 temporary expansions
for the outer system.

In the PlanetaryEphemeris tests at order 15, both systems used the IR
methods on Julia 1.13.2. The propagation over 100 steps took 164 seconds
after compilation. On Julia 1.10.12 we stopped the test after 15 minutes
while LLVM was still compiling the outer system. With `julia -O1` the
first step, including compilation of the outer system, took 35 seconds
and all 1,042 tests passed. The subsequent 100 steps took approximately
525 seconds, including one call to the profiler.

## Local results before moving the macro into the package

### Restricted three-body problem and time delays

The following measurements compare the current macro, the prototype
with reuse of temporary expansions described below and the same prototype
after inlining the arithmetic and changing the evaluation at a shifted
time. We ran `benchmarks.jl` twice on Julia 1.13.2 with one thread,
reversing the order of the methods in the second run. The entries give
the two median times per solve in μs at order 28 after compilation.

| Problem | Current `@taylorize` | With reuse | With these changes |
|:--|--:|--:|--:|
| Restricted three-body problem | 287.96, 293.33 | 316.54, 325.08 | 211.08, 220.42 |
| Time delays | 67.50, 66.12 | 74.42, 74.21 | 17.33, 17.54 |

In the restricted three-body problem, the loop over the orders called
`sqr!` three times, `pow!` twice and `div!` four times at each order.
Inlining `pow!` alone brought the solve time close to that of the current
macro. Inlining the squares and divisions as well gave the times above.
The recursions and the order of the arithmetic operations are unchanged.

In the example with time delays both arguments of `evaluate` are of the
form `u - τ`. Each evaluation now uses the two terms of the product
described above. Sharing the auxiliary expansion with `pow!` reduced
the number of temporary expansions from 19 to 17.

All 18 examples gave identical times and states for the three methods.
Both prototypes used zero allocations per solve. For the 12 examples
where the current macro produced a specialized method, the median
increase in solve time over that method was 0.9% and 0.1%. The loop
over three pendula still took 9–12% longer.

We also measured the time to define the equations, initialize the cache
and complete the first solve in two fresh Julia processes per method.
For the restricted three-body problem this took 3.25–3.28 s for the
current macro, 3.26–3.38 s for the prototype with reuse and 3.48–3.49 s
after inlining. For the time delays the corresponding times were
0.42–0.45 s, 3.54–3.56 s and 3.39–3.85 s. These measurements exclude
package loading. For the time delays we had already used the current
macro to define and compile the inner oscillator in all three cases.

For asteroid 2023 DW the solve time decreased from 470 to 411 μs
forwards and from 551 to 480 μs backwards. The method supplied by
NEOs 0.46.3 took 458 and 533 μs, respectively. For DE430 with 354
bodies, four medians of seven samples each gave 296–310 ms per step
before these changes and 279–285 ms afterwards. In both versions
the state and derivative coefficients agreed exactly with generic
integration. Both used 7,190 allocations per step.

### Reuse of temporary expansions and compilation time

The previous prototype in this comparison is `1ae35c13`. The measurements
used one thread, Julia 1.13.2, TaylorIntegration 0.18.21, TaylorSeries
0.23.6 and IRTools 0.4.27. Each entry in the last two columns gives
the number of temporary expansions in `j.tmp`.

| Problem | Previous prototype | With reuse |
|:--|--:|--:|
| Restricted three-body problem | 27 | 21 |
| Coupled harmonic oscillators | 176 | 120 |
| Kuramoto model | 174 | 146 |
| Newtonian problem with eight bodies | 780 | 584 |
| Asteroid 2023 DW | 171 | 151 |
| DE430 with 354 bodies | 11,513,562 | 8,259,920 |

For DE430 the table below gives the range of median times per step.
Each median used seven samples after compilation. We collected four
medians for the method supplied by PlanetaryEphemeris 0.15.1, two for
the previous prototype and six for the prototype with reuse.

| Method | Time per step (ms) | Bytes per step | Allocations per step |
|:--|--:|--:|--:|
| Current `@taylorize` | 441–460 | 258,272 | 3,442 |
| Previous prototype | 494–496 | 500,416 | 7,190 |
| With reuse | 278–318 | 500,416 | 7,190 |

The largest change in time came from the check on captured arrays.
During development we compared two versions with reuse in the same
Julia process. Checking at every assignment took 451 ms per step.
Checking once per call took 305–306 ms per step. The final prototype
gave the same state and derivative coefficients as generic integration.
The times and states also agreed exactly for three consecutive steps
with the same cache.

After compiling the inner system, we first called the outer method on
the 11-body problem with the same argument types as for 354 bodies.
The first call, including the coefficient checks and timing code, took
148 s for the previous prototype and 57 s with reuse in fresh Julia
processes. More than 99% of each time was spent compiling. This
comparison excludes the initialization of the parameters, including
the inner system, which took another 108 s in the last run.

For the three pendula in `latency.jl`, the current macro spent most of
the time defining the equations. Both prototypes did most of the work
on the first call to `init_cache`. Each column gives a median in seconds
over four fresh processes, excluding package loading. The last column
includes compilation during all three calls.

| Method | Definition | Cache | First solve | Total | Time compiling |
|:--|--:|--:|--:|--:|--:|
| Current `@taylorize` | 2.73 | 0.24 | 0.10 | 3.07 | 2.97 |
| Previous prototype | 0.12 | 3.08 | 0.11 | 3.31 | 3.30 |
| With reuse | 0.12 | 3.02 | 0.10 | 3.25 | 3.24 |

All 18 examples in `benchmarks.jl` gave identical times and states,
with no allocations per solve for either prototype. In two runs in
opposite orders the median increase in solve time over the previous
prototype was 1.5% and 0.7%. For the 12 examples where the exported
macro produced a specialized method, the median increase over that
method was 5.5% and 2.7%. The restricted three-body problem and the
example with time delays each took 13–17% longer. In the six cases
where the exported macro used generic integration, the prototype
took 6–10% of the time of generic integration.

To check the two largest differences we timed the restricted three-body
problem and the time delays separately. In three runs the prototype
took 307–308 μs and 70–71 μs, respectively. Without reuse in sums and
differences the times were 315–317 μs and 70–73 μs. Omitting the Taylor
order checks alone also failed to close the gap. The prototype retains
these checks.

For asteroid 2023 DW, the prototype took 474 μs forwards and 550 μs
backwards, 1.7% and 1.3% longer than the method supplied by NEOs 0.46.3.
The number of allocations per solve decreased from 36 to zero forwards
and from 43 to one backwards. The times and states agreed exactly with
generic integration in both directions.

## Earlier measurements

### Type inference in DE430

One of the loops in `DE430!` captures 36 variables. Julia constructs the
type of the corresponding closure with `Core.apply_type`. The previous
prototype passed the arguments through `apply`, which splats them in
the call to the rule. Julia inferred `Any` for the constructed type and
subsequently for the offset of the temporary expansions.

With Julia 1.13.2, `code_typed` with `optimize = false` showed 4,123
calls with return type `Any` in the transformed equations, including
the calls to `getfield`. Leaving type construction to Julia reduced
this count to zero. The return type of the equations with the offset
changed from `Tuple{Nothing, Any}` to `Tuple{Nothing, Int64}`.
The example with 36 type parameters in [runtests.jl](runtests.jl)
allocated 13,440 bytes at order 8 before this change and zero afterwards.

The DE430 comparison used one Julia thread and order 4. Each time is
the median of six runs of five samples after warmup, alternating the
order of the three methods. The previous prototype already supported
the time delays and used its own method of `jetcoeffs!`.

| Method | Time per step (ms) | Bytes per step | Allocations per step |
|:--|--:|--:|--:|
| Current `@taylorize` | 451.0 | 258,272 | 3,442 |
| Previous prototype | 524.0 | 6,044,160 | 223,894 |
| New prototype | 509.2 | 500,416 | 7,190 |

The new prototype took less time than the previous one in each of the
six runs. The median time decreased by 2.8% and the number of allocations
by 96.8%. In a separate run with `Profile.Allocs`, the pairs containing
the expansion and the offset no longer appeared. Most of the remaining
allocations were for coefficient storage, including 3,645 copies of
fixed-size arrays.

Both prototypes gave the same state and derivative coefficients as
generic integration. The new prototype also gave identical states and
times when reusing the cache for three consecutive steps. Both prototypes
still used 11,513,562 temporary expansions and 159 temporary arrays.

The first cache initialization with the inner method already compiled
took about 62 seconds for the previous prototype and 149 seconds for the
new one. Most of this time was spent compiling the outer method. With
the loop bodies inlined the new prototype took about five minutes.

The three methods gave identical times and states on the 18 examples in
`benchmarks.jl` and on both one-year integrations of asteroid 2023 DW.
The two prototypes made no allocations per solve on the 18 examples.
For 2023 DW they made zero allocations forwards and one backwards.

### Time delays and DE430

The comparison used Julia 1.13.2 on one thread, TaylorIntegration 0.18.21,
TaylorSeries 0.23.6 and IRTools 0.4.27. The previous prototype included
direct assignments to temporary arrays. It fell back to generic integration
for both problems below. Each entry gives the median time after warmup
in two runs with the methods in opposite orders.

| Problem | Steps | Current `@taylorize` | Previous prototype (generic) | New prototype |
|:--|--:|--:|--:|--:|
| Time delays (μs) | 6 | 68.33, 67.71 | 1,890.60, 1,898.56 | 73.08, 73.62 |
| DE430 (ms) | 1 | 477.0, 430.6 | 1,614.5, 1,424.2 | 524.8, 523.3 |

For DE430 the reference method is the one shipped with PlanetaryEphemeris
0.15.1. Applying the exported macro to the same equations gave the same
methods of `jetcoeffs!` and `_allocate_jetcoeffs!` up to source locations
and names of temporary variables. The largest absolute difference from
generic integration in the state and derivative coefficients was 1.70e-20
for the reference method and zero for the new prototype. Reusing the
prototype cache for three consecutive steps of 0.001 days gave the same
times and states as generic integration.

The prototype used 11,513,562 temporary expansions and 159 temporary
arrays for DE430. After initialization it allocated 6,044,160 bytes in
223,894 allocations per step, compared with 258,272 bytes in 3,442
allocations for the reference method. In one step, 960 of 1,142 samples
from `Profile.Allocs` were `Int64`, `Taylor1{Float64}` or pairs of the
form `(expansion, offset)`. For the time delays example the prototype
made no allocations per solve and the exported macro made 150.

All 18 examples in `benchmarks.jl` gave identical times and states with
the three methods. The new prototype made no allocations per solve.
The largest increase in time over the previous prototype on the other
17 problems was for Kuramoto (3.4% and 5.6%). For asteroid 2023 DW with
NEOs.jl 0.46.3 the times and states also agreed exactly. The solve times
were within 1% of the previous prototype in both directions.

### Direct assignments to temporary arrays

The comparison used Julia 1.13.2 on one thread, TaylorIntegration 0.18.21,
TaylorSeries 0.23.6 and IRTools 0.4.27. The previous prototype already
skipped the search for the destination in the cache. It still assigned
the result of each subtraction, product or power at every order.

For asteroid 2023 DW, all nine temporary vectors in `NEOs.newtonian!`
qualified for direct assignments. Each step binds the expansions at
order zero. Over 36 forward steps, this saves 9 × 10 × 14 × 36 = 45,360
assignments. The prototype still uses 171 temporary expansions. Recording
the indices increased the memory allocated at initialization from 109,168
to 109,360 bytes.

The table gives the median solve times in μs over six runs with NEOs.jl
0.46.3 at `593ec6bd`. Each of three separately compiled pairs of prototypes
ran in both orders. The generated method and both prototypes gave the
same times and states as generic integration.

| Direction | Steps | NEOs.jl | Previous prototype | Direct assignments |
|:--|--:|--:|--:|--:|
| Forward | 36 | 463.2 | 480.3 | 467.6 |
| Backward | 42 | 538.9 | 562.6 | 541.9 |

Direct assignments reduced the median times by 2.6% forwards and 3.7%
backwards. Both prototypes used zero allocations forwards and one
backwards, compared with 36 and 43 for the generated method. The initial
Taylor coefficients agreed exactly through order 15 for the state and
order 14 for the derivatives.

On the 17 problems in `benchmarks.jl`, the three methods gave identical
times and states. Both prototypes allocated zero times per solve. The two
runs used fresh Julia processes with the methods in opposite orders.
The oscillator times were 66.00 and 61.21 μs with direct assignments,
compared with 66.92 and 59.92 μs for the previous prototype.

In the loop with 16 pendula, the new prototype took 2.1% and 7.3% longer
than the previous one. This example has no temporary arrays. The optimized
Julia code agreed after accounting for module names. In six further runs
of three separately compiled copies of each prototype, the median times
ranged from 1,421 to 1,432 μs for the previous prototype and from 1,435
to 1,446 μs for the new one. The difference ranged from 0.4% to 1.4%
for each pair.

### Checking the destination of array assignments

Julia 1.13.2 on one thread, TaylorIntegration 0.18.21, TaylorSeries 0.23.6
and IRTools 0.4.27. Both prototypes support arrays. The previous prototype
checked the destination of every indexed assignment. The new one skips the
search for arrays obtained directly from the cache.

#### Asteroid 2023 DW

With NEOs.jl 0.46.3 at `593ec6bd`, the generated method binds `X` to a
preallocated vector before the loop over orders. Inside the loop it calls
`TaylorSeries.subst!(X[i], sseph_t[3i-2], q[1], ord)`. The prototype
applies the same recurrence to a temporary expansion and assigns that
expansion to `X[i]`. The assignment shares the coefficient storage.

Before this change, assigning to each of the nine temporary vectors
required searching the cache. The forward solve performed
9 × 10 × 15 × 36 = 48,600 searches. In the LLVM code for `coefficients!`
these searches are gone. The prototype still looks up the temporary
arrays and checks their dimensions at each order.

Each entry is the median of six runs in μs, alternating the order of the
three methods. Each run reports the median time for a preallocated solve
after warmup.

| Direction | Steps | NEOs.jl | Previous prototype | New prototype |
|:--|--:|--:|--:|--:|
| Forward | 36 | 477.8 | 537.3 | 489.0 |
| Backward | 42 | 556.5 | 623.9 | 574.5 |

The change reduced solve times by 9.0% forwards and 7.9% backwards.
The prototype took 2.3% and 3.2% longer than the generated NEOs.jl method.
Both prototypes used nine temporary vectors and 171 Taylor expansions.
They allocated zero times forwards and once backwards, compared with
36 and 43 allocations for the generated method. The time and state arrays
agreed exactly with generic integration in both directions. The initial
Taylor coefficients also agreed exactly through order 15 for the state
and order 14 for the derivatives.

#### Other equations of motion

Each pair gives the median solve times in μs for two fresh Julia processes.
The first ran the methods in the order shown and the second in reverse order.

| Problem | Steps | Exported `@taylorize` | Previous prototype | New prototype |
|:--|--:|--:|--:|--:|
| Riccati | 14 | 6.04 / 5.96 | 6.25 / 6.00 | 5.96 / 5.96 |
| Pendulum | 105 | 59.62 / 59.67 | 62.00 / 60.33 | 60.42 / 60.38 |
| Lorenz | 35 | 22.79 / 23.38 | 23.96 / 23.29 | 23.17 / 23.29 |
| Kepler | 37 | 43.62 / 44.33 | 46.46 / 45.50 | 45.00 / 45.12 |
| Kepler loops | 37 | 51.96 / 51.25 | 51.00 / 52.04 | 51.00 / 51.92 |
| Driven | 59 | 57.96 / 56.33 | 60.38 / 59.79 | 59.42 / 60.00 |
| PCR3BP | 141 | 289.88 / 289.12 | 317.67 / 317.79 | 314.54 / 317.42 |
| Oscillators | 9 | 56.12 / 56.17 | 72.25 / 73.12 | 59.67 / 64.17 |
| Kuramoto | 11 | 2570.67 / 2736.79 † | 154.62 / 153.58 | 153.92 / 162.29 |
| N-body × 3 | 14 | 1616.85 / 1600.83 † | 108.75 / 109.17 | 109.17 / 109.04 |
| N-body × 8 | 15 | 17191.40 / 16547.69 † | 1071.50 / 1053.65 | 1089.77 / 1081.04 |
| Loop × 1 | 64 | 35.75 / 35.21 | 36.46 / 36.50 | 36.42 / 35.88 |
| Nested × 1 | 64 | 379.17 / 379.79 † | 37.08 / 36.46 | 37.21 / 36.42 |
| Loop × 3 | 93 | 114.42 / 109.79 | 115.17 / 115.00 | 117.12 / 116.50 |
| Nested × 3 | 93 | 1698.46 / 1676.29 † | 122.00 / 114.79 | 122.67 / 116.54 |
| Loop × 16 | 222 | 1439.17 / 1351.88 | 1444.38 / 1430.83 | 1436.54 / 1424.10 |
| Nested × 16 | 222 | 25710.33 / 23356.10 † | 1479.69 / 1415.67 | 1453.29 / 1412.88 |

† The method fell back to generic integration.

Time and state arrays agreed exactly for all 17 problems. Both prototypes
used zero allocations per solve. The coupled oscillators took 12% to 17%
less time than with the previous prototype and 6% to 14% more time than
with the exported macro.

The Kuramoto model uses broadcasting. Its solve times varied across runs.
In a separate check with two copies of each prototype, the median times
for the previous prototype were 153.1 and 153.2 μs. For the new prototype
they were 153.4 and 161.7 μs. The optimized Julia code for `coefficients!`
agreed after accounting for the module names. The difference in timing
did not repeat consistently across the two copies.

### First integration of asteroid 2023 DW

NEOs.jl 0.46.3 at `593ec6bd`, Julia 1.13.2, one thread. Running the
NEOs.jl generator with this TaylorIntegration checkout in a separate
directory reproduced its `jetcoeffs.jl` byte for byte. The previous
prototype is the local version immediately before adding array support.
Each pair gives the median solve time in μs with the methods run in
the order shown and in reverse order.

| Direction | Steps | NEOs.jl | Previous prototype | With array support |
|:--|--:|--:|--:|--:|
| Forward | 36 | 464.46 / 477.67 | 6574.38 / 6867.58 † | 545.31 / 548.75 |
| Backward | 42 | 570.12 / 572.92 | 8409.08 / 8442.23 † | 666.67 / 679.21 |

† The previous prototype fell back to generic integration.

All time and state arrays agreed exactly. The new prototype reused
nine temporary vectors and 171 temporary Taylor expansions. It took
15% to 19% longer than the generated NEOs.jl method. In the forward
direction it used zero allocations per solve compared with 36 for
NEOs.jl. In the backward direction the counts were 1 and 43. The extra
allocation in the backward solve occurred in `issorted` when constructing
the solution.

### First measurements with temporary arrays

The two runs of `benchmarks.jl` used the same versions and one thread,
with each run in a fresh Julia process. The columns give median solve
times in μs in the order shown and in reverse order.

| Problem | Steps | Exported `@taylorize` | Previous prototype | With array support |
|:--|--:|--:|--:|--:|
| Riccati | 14 | 5.96 / 6.25 | 6.04 / 6.04 | 6.00 / 6.08 |
| Pendulum | 105 | 60.58 / 59.75 | 60.25 / 60.38 | 60.50 / 60.58 |
| Lorenz | 35 | 23.33 / 24.67 | 23.17 / 23.62 | 22.75 / 23.08 |
| Kepler | 37 | 44.08 / 43.50 | 44.42 / 44.12 | 45.83 / 45.58 |
| Kepler loops | 37 | 51.67 / 50.54 | 51.50 / 50.71 | 51.21 / 51.04 |
| Driven | 59 | 57.88 / 57.46 | 61.46 / 60.08 | 61.21 / 59.83 |
| PCR3BP | 141 | 285.17 / 291.29 | 322.62 / 317.38 | 316.58 / 320.04 |
| Oscillators | 9 | 56.04 / 55.54 | 724.17 / 732.75 † | 74.50 / 71.04 |
| Kuramoto | 11 | 2633.21 / 2507.88 † | 2627.71 / 2542.35 † | 154.00 / 154.17 |
| N-body × 3 | 14 | 1592.42 / 1585.40 † | 109.42 / 109.96 | 110.21 / 109.25 |
| N-body × 8 | 15 | 17198.08 / 17526.50 † | 1070.00 / 1080.17 | 1048.42 / 1052.92 |
| Loop × 1 | 64 | 35.17 / 35.75 | 36.46 / 36.33 | 36.54 / 36.46 |
| Nested × 1 | 64 | 397.00 / 385.00 † | 36.92 / 37.00 | 37.12 / 37.21 |
| Loop × 3 | 93 | 112.08 / 109.62 | 114.83 / 117.62 | 116.12 / 117.33 |
| Nested × 3 | 93 | 1690.92 / 1707.33 † | 116.50 / 121.29 | 115.54 / 118.67 |
| Loop × 16 | 222 | 1407.88 / 1378.58 | 1437.75 / 1431.92 | 1452.21 / 1504.75 |
| Nested × 16 | 222 | 24866.88 / 24324.42 † | 1500.85 / 1493.00 | 1460.85 / 1428.29 |

† The method fell back to generic integration.

The three methods gave identical time and state arrays on all 17 problems.
The prototype with array support used zero allocations per solve. For the
coupled oscillators it took 28% to 33% longer than the exported macro and
about a tenth of the time of the previous prototype. For the Kuramoto
model it was 16 to 17 times faster than generic integration. On the
existing problems, the largest increase relative to the previous
prototype was for the loop with 16 pendula, 1.0% and 5.1% in the two runs.

### Additional operations and equations of motion

The previous prototype in this table is the version with local offsets
saved immediately before adding the operations above. Each pair gives
the median solve time in μs with the methods run in the order shown and
in reverse order. Both runs used Julia 1.13.2 on one thread on Apple
Silicon, TaylorIntegration 0.18.21, TaylorSeries 0.23.6 and IRTools 0.4.27.
All three methods gave identical time and state arrays for each problem.

| Problem | Steps | Exported `@taylorize` | Previous prototype | With additional operations |
|:--|--:|--:|--:|--:|
| Riccati | 14 | 7.29 / 7.00 | 6.79 / 6.00 | 5.96 / 6.04 |
| Pendulum | 105 | 63.96 / 63.79 | 63.04 / 64.54 | 64.08 / 61.46 |
| Lorenz | 35 | 23.33 / 25.21 | 23.79 / 24.42 | 24.08 / 25.17 |
| Kepler | 37 | 45.04 / 43.83 | 47.12 / 47.08 | 46.46 / 43.00 |
| Kepler loops | 37 | 50.92 / 54.58 | 49.33 / 53.67 | 53.21 / 53.50 |
| Driven | 59 | 60.54 / 61.71 | 1777.04 / 1788.42 † | 62.96 / 64.29 |
| PCR3BP | 141 | 299.58 / 305.46 | 7585.17 / 7962.88 † | 329.88 / 338.71 |
| N-body × 3 | 14 | 1637.83 / 1628.92 † | 1643.29 / 1703.96 † | 116.92 / 117.54 |
| N-body × 8 | 15 | 16884.88 / 16989.27 † | 16975.08 / 17567.58 † | 1140.02 / 1119.88 |
| Loop × 1 | 64 | 38.21 / 38.25 | 38.92 / 39.21 | 38.92 / 38.54 |
| Nested × 1 | 64 | 409.88 / 394.79 † | 38.96 / 39.00 | 38.88 / 38.96 |
| Loop × 3 | 93 | 115.79 / 115.46 | 121.21 / 119.38 | 120.33 / 120.83 |
| Nested × 3 | 93 | 1778.69 / 1713.71 † | 122.25 / 120.88 | 120.17 / 122.08 |
| Loop × 16 | 222 | 1418.04 / 1423.00 | 1494.69 / 1476.71 | 1472.98 / 1473.54 |
| Nested × 16 | 222 | 24623.56 / 24314.17 † | 1466.04 / 1469.25 | 1478.02 / 1499.23 |

† The method fell back to generic integration for these equations.

The expanded prototype used zero allocations per solve. For eight bodies
it took about 1.1 ms, compared with about 17 ms and 535920 allocations
for generic integration. Initializing the cache allocated 673840 bytes,
compared with 447392 bytes for the exported macro. For the restricted
three-body problem, both the exported macro and the expanded prototype
used specialized methods. The prototype took 10% to 11% longer.

For a separate comparison with specialized methods in both prototypes,
we changed only `inverse_cube` in the previous prototype to use operations
it already supported.

```julia
function inverse_cube(x, y, z)
    r2 = (x^2 + y^2) + z^2
    return 1.0 / (r2 * sqrt(r2))
end
```

For eight bodies this took 1128 / 1109 μs. The new version with `abs2`,
three-term addition and `inv` took 1142 / 1118 μs in the same runs. Both
used 780 temporary Taylor expansions, allocated nothing during integration
and gave identical time and state arrays.

### First prototype and local offsets

Julia 1.13.2, one thread, Apple Silicon, TaylorIntegration 0.18.21,
TaylorSeries 0.23.6 and IRTools 0.4.27. Each pair gives the median solve
time in μs in two fresh processes, first in the order of the columns and
then in reverse order. All three methods gave identical time and state
arrays for each problem.

| Problem | Steps | Exported `@taylorize` | IR at `2a81a258` | IR with local offsets |
|:--|--:|--:|--:|--:|
| Riccati | 14 | 7.33 / 7.25 | 5.92 / 6.58 | 6.67 / 6.00 |
| Pendulum | 105 | 63.79 / 64.25 | 66.08 / 66.04 | 64.42 / 66.96 |
| Lorenz | 35 | 26.08 / 24.79 | 25.96 / 27.33 | 25.08 / 24.83 |
| Kepler | 37 | 46.04 / 45.67 | 67.58 / 55.12 | 46.50 / 45.12 |
| Kepler loops | 37 | 54.62 / 53.50 | 62.29 / 60.92 | 54.92 / 54.08 |
| Loop × 1 | 64 | 38.42 / 37.88 | 39.79 / 37.75 | 39.04 / 36.38 |
| Nested × 1 | 64 | 419.54 / 395.46 | 42.42 / 41.62 | 39.04 / 36.38 |
| Loop × 3 | 93 | 118.54 / 116.21 | 139.88 / 141.62 | 120.12 / 120.50 |
| Nested × 3 | 93 | 1718.38 / 1727.25 | 162.17 / 160.25 | 122.17 / 120.71 |
| Loop × 16 | 222 | 1427.35 / 1416.04 | 1657.46 / 1710.29 | 1480.15 / 1458.75 |
| Nested × 16 | 222 | 24457.17 / 24131.92 | 2010.94 / 1980.75 | 1492.08 / 1472.56 |

The loop and nested equations describe the same pendula. The loop has the
force written out explicitly. The nested equations call two helpers, for
which the exported macro falls back to generic integration. With 16 pendula
the new prototype takes about 26% less time than the previous prototype
for the nested equations and comes within 5% of the exported macro on the
hand-inlined loop in both runs.

Both prototypes used zero allocations per solve. The exported macro also
used zero allocations except for the nested equations, with 8960, 39060
and 497280 allocations for 1, 3 and 16 pendula, respectively. Initializing
a cache took 48 more bytes with local offsets than at `2a81a258` in all
cases.

For the first solve of the hand-inlined loop with three pendula, the
following times are in seconds, after loading dependencies. Each row is
a single run in a fresh Julia process. Compilation during the first solve
is included in the cache and solve time.

| Method | Define equations | Cache and first solve | Total |
|:--|--:|--:|--:|
| Exported `@taylorize` | 2.729 | 0.368 | 3.097 |
| IR at `2a81a258` | 0.122 | 2.493 | 2.616 |
| IR with local offsets | 0.122 | 2.958 | 3.080 |

The extra 0.46 s relative to the previous prototype was spent compiling
the first solve. The exported macro spends most of its time defining the
equations.

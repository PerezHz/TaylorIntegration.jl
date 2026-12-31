# Benchmarks for `TaylorizeIR.@taylorize`

These examples compare the `@taylorize` exported by TaylorIntegration.jl
with the experimental macro in [TaylorizeIR](../../src/taylorize).
The latter uses Julia's intermediate representation (IR) of the equations
of motion. See [the documentation](../../docs/src/taylorize.md) for an
example with several pendula.

Run the commands from the root of TaylorIntegration.jl with Julia 1.11
or later. The [benchmark project](Project.toml) uses the local checkout.

```sh
bench=benchmark/taylorize_ir
julia --project="$bench" -e 'using Pkg; Pkg.instantiate()'
julia --project="$bench" -t 1 "$bench/runtests.jl"
julia --project="$bench" -t 1 "$bench/benchmarks.jl"
julia --project="$bench" -t 1 "$bench/benchmarks.jl" --reverse
```

## Integration after compilation

[problems.jl](problems.jl) defines the same equations in separate modules
for the two macros. The examples include the restricted three-body
problem, the Newtonian N-body problem, coupled oscillators and a nested
call to `jetcoeffs!` for the evaluation of time delays.

[benchmarks.jl](benchmarks.jl) uses order 28 and absolute tolerance 1e-18.
BenchmarkTools measures cache initialization and integration separately
after compilation. Each call to `taylorinteg!` reuses the cache, with
dense output disabled and `copy_solution = Val(false)`.

- `current` denotes the exported macro and `ir` the experimental macro.
  An asterisk indicates that the default method of `jetcoeffs!` was used.
- The times are medians in μs. The ratio is the integration time divided
  by that of `current`. The option `--reverse` reverses the order of the
  measurements.
- `tmp` counts temporary Taylor expansions, including expansions of
  the time when these are stored separately.

The driver compares the time and state arrays and checks that `ir` uses
a `TaylorizeIR.Jet`.

The first command below varies each initial coordinate independently
up to order two using `TaylorN`. The second command uses a complex initial
condition for the Riccati equation and `Taylor1` initial conditions of order
four for the pendulum. Both runs also compare the solutions with
`parse_eqs = false`.

```sh
julia --project="$bench" -t 1 "$bench/benchmarks.jl" --jet-transport
julia --project="$bench" -t 1 "$bench/benchmarks.jl" --coefficients
```

## First integration and comparison with an earlier revision

[latency.jl](latency.jl) measures the time spent defining the equations
of three pendula, initializing the cache and integrating for the first
time. Each command starts a fresh Julia process. The times in seconds
include compilation and exclude loading TaylorIntegration.jl.

```sh
julia --project="$bench" -t 1 "$bench/latency.jl" current
julia --project="$bench" -t 1 "$bench/latency.jl" ir
```

To include a third method, `previous`, extract the IR source files from
a revision of this branch. The following example uses `ee3cd8d8`.
The package project on the load path provides PrecompileTools for the
earlier module. The commands in parentheses leave the load path and
the choice of methods unchanged for subsequent runs.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
(
    baseline="$(mktemp -d)"
    git archive ee3cd8d8 src/taylorize | tar -x -C "$baseline"
    export TAYLORIZE_IR_BASELINE="$baseline/src/taylorize/TaylorizeIR.jl"
    export JULIA_LOAD_PATH="@:$PWD:@stdlib"
    julia --project="$bench" -t 1 "$bench/benchmarks.jl"
    julia --project="$bench" -t 1 "$bench/latency.jl" previous
)
```

This comparison uses the same integrator for all three methods.
To compare changes to the integrator or the effect of precompilation, run
the benchmarks in separate checkouts.

## Threaded loops

[threaded.jl](threaded.jl) compares the two macros on the same
`Threads.@threads` loop and also times the serial IR method. It checks
the Taylor coefficients of the solution and its derivatives against
the default method for systems of 16 and 2,048 equations.

```sh
julia --project="$bench" -t 2 "$bench/threaded.jl" --orders
julia --project="$bench" -t 2 "$bench/threaded.jl" --orders --reverse
```

The default order is 16. The option `--orders` selects orders 4, 16 and
32. Record the size of the default thread pool and the pool of the
calling task when comparing results.

## NEOs.jl and PlanetaryEphemeris.jl

These optional examples use functions internal to both packages.
Set `models` to the absolute path of an instantiated Julia environment
containing NEOs.jl and PlanetaryEphemeris.jl. The benchmark project
comes first on the load path so that it supplies TaylorIntegration.jl.

```sh
models=/path/to/environment
(
    export JULIA_LOAD_PATH="@:$models:@stdlib"
    julia --project="$bench" -t 1 "$bench/neos.jl"
    julia --project="$bench" -t 2 "$bench/neos_latency.jl" current
    julia --project="$bench" -t 2 "$bench/neos_latency.jl" ir
    julia --project="$bench" -t 1 "$bench/de430.jl" --small
    julia --project="$bench" -t 1 "$bench/orientation.jl"
)
```

- [neos.jl](neos.jl) propagates asteroid 2023 DW one year forwards and
  backwards using `newtonian!`. Append `--jet-transport` to use `TaylorN`
  and `NEOs.Taylor1S` initial conditions.
- [neos_latency.jl](neos_latency.jl) measures the first and subsequent
  integrations with `nongravs!` over 36.525 days. Use `-t 1` for the serial
  equations. Append `--jet-transport` for `TaylorN`, `--taylor1s` for
  `Taylor1S`, or `--direct` to let NEOs select the serial or threaded method.
- [de430.jl](de430.jl) checks the coefficients and a step of 0.001 days
  from J2000 at order four. The option `--small` selects 11 bodies.
  Omit it for the full 354-body problem, which can require several GiB
  of memory and several minutes of compilation. Use `--current` and
  `--ir` in separate processes to compare the first calls to `init_cache`.
  The inner integration uses the method supplied by PlanetaryEphemeris.jl.
- [orientation.jl](orientation.jl) compares the coefficients of the Earth
  orientation matrix with `c2t_jpl_de430` at order 15.

The scripts use `@order_zero` for functions that compute all their Taylor
coefficients in a single call. They leave the package sources unchanged.
When substituting the macro in a package, check both
`cache.parse_eqs === Val(true)` and
`cache.rv isa TaylorIntegration.TaylorizeIR.Jet`. The first check also
succeeds for methods generated by the exported macro.

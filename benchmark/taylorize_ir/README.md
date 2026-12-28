# Experimental `@taylorize` using Julia IR

This directory has its own Julia environment. The package and its exported
`@taylorize` are unchanged. Run from the root of TaylorIntegration.jl with
Julia 1.11 or later.

```sh
julia --project=benchmark/taylorize_ir -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/runtests.jl
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/benchmarks.jl
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/benchmarks.jl --reverse
```

To try the macro in a fresh session with this environment, import it explicitly.

```julia
using TaylorIntegration: taylorinteg, Taylor1
include("benchmark/taylorize_ir/TaylorizeIR.jl")
using .TaylorizeIR: @taylorize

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
  `recurse!` redirects calls to the same `Jet` object. Julia dispatch selects
  a TaylorSeries recurrence for a supported operation or applies the
  transformation to the next helper. Indexing and iteration use Julia's
  ordinary methods.
* `_allocate_jetcoeffs!` evaluates the equations at order zero. Each execution
  of a primitive gets its own temporary Taylor expansion, including distinct
  evaluations of the same line in a loop. For example, `-sin(q)` uses three
  expansions per pendulum for the sine, cosine and negation.
* `jetcoeffs!` resets the index of the next temporary at each order. It calls
  the transformed equations, copies the new coefficients of the derivatives
  into `dx` and updates the solution with `solcoeff!`. This keeps `dx` and
  `x` separate even for assignments such as `dx[1] = x[2]`. All temporary
  storage belongs to the integration cache.

## Scope

This is an experiment for real scalar and vector equations with the same
floating-point type for time and state. Tests and measurements use Float64.
The prototype covers basic arithmetic, powers, square roots, `sin`, `cos`,
`sincos`, `exp`, `log`, `zero` and `one`. The equations must assign every
derivative and leave the state and parameters unchanged.

Within a step the same operations on the same operands must run at every
order. Conditions may depend on parameters or on `constant_term`. The
prototype checks the number of temporaries and rejects direct coefficient
access. It cannot detect every change of operands or arbitrary side effect.
A longer path at the start of another step can allocate additional storage.
A new cache is required for a change of dimension or Taylor order.

Use `parse_eqs = false` to check a new example. An unsupported rule during
cache initialization can trigger TaylorIntegration's usual warning and
fallback. An error after initialization propagates to the caller.

## Benchmarks

`problems.jl` includes the same equations in two modules, each importing a
different macro. For the pendula, compare the nested and hand-inlined
forms at the same dimension. The current macro falls back to the generic
method for the nested form. The driver checks the selected method and
the time and state arrays before reporting each pair.

BenchmarkTools measures cache initialization separately from repeated
`taylorinteg!` calls after warmup. Each solve uses order 28, absolute
tolerance 1e-18, a reusable cache, no dense output and
`copy_solution = Val(false)`. The ratio is the prototype time divided by
the current time. The `--reverse` option changes the measurement order.

For the cost of defining the equations and compiling the first solve, use
two fresh processes.

```sh
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/latency.jl current
julia --project=benchmark/taylorize_ir -t 1 benchmark/taylorize_ir/latency.jl ir
```

## Local results

Julia 1.13.2, TaylorIntegration 0.18.21 at `c2f0269d`, TaylorSeries 0.23.6
and IRTools 0.4.27, one thread. Each entry gives the median time per solve
in μs in the two runs, first measuring the current macro first and then
reversing the order.

| Equations | Steps | Current | Prototype |
|:--|--:|--:|--:|
| Riccati | 14 | 6.04 / 6.33 | 6.62 / 6.00 |
| Pendulum | 105 | 63.79 / 63.58 | 65.58 / 65.75 |
| Lorenz | 35 | 24.67 / 25.17 | 27.00 / 27.00 |
| Kepler | 37 | 46.04 / 46.33 | 56.38 / 56.04 |
| Kepler with loops | 37 | 53.58 / 53.29 | 58.46 / 61.29 |
| 1 pendulum, loop | 64 | 35.75 / 38.29 | 37.54 / 40.00 |
| 1 pendulum, nested | 64 | 388.17 / 425.12 | 42.12 / 42.29 |
| 3 pendula, loop | 93 | 110.21 / 116.54 | 133.21 / 138.79 |
| 3 pendula, nested | 93 | 1680.50 / 1874.40 | 148.62 / 162.25 |
| 16 pendula, loop | 222 | 1404.02 / 1417.00 | 1646.79 / 1673.10 |
| 16 pendula, nested | 222 | 23859.54 / 25144.17 | 1915.46 / 2014.21 |

The prototype allocated no memory during any of the timed solves. The
current macro also gave zero allocations for all but the nested cases,
where the fallback allocated 8960, 39060 and 497280 times, respectively.

In a separate first-use measurement, including `pendula.jl` took 2.66 s
with the current macro and 0.12 s with the prototype. Initializing the
cache and solving the three-pendulum loop for the first time took 0.36 s
and 2.43 s, respectively. Almost all this time was spent compiling.
These are single observations after loading the dependencies.

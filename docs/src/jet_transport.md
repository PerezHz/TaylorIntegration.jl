# [Jet transport](@id jettransport)

In this section we describe the jet transport capabilities included in `TaylorIntegration.jl`.
*Jet transport* is a tool that allows the propagation under the flow of a small
neighborhood in phase space around a given initial condition, instead of
propagating a single initial condition only.

To compute the propagation of ``\mathbf{x}_0 + \delta \mathbf{x}``, where
``\delta \mathbf{x}`` are independent small perturbations in phase space around
the initial condition ``\mathbf{x}_0``, one has
to solve high-order variational equations. The idea is to treat
``\mathbf{x}_0 + \delta \mathbf{x}`` as a truncated polynomial in the
``\delta \mathbf{x}`` variables. The maximum order of this polynomial
has to be fixed in advance.

Jet transport works in general with *any* ordinary ODE solver, provided the
chosen solver supports computations using *multi-variate polynomial algebra*.


## A simple example

Following D. Pérez-Palau et al [[1]](@ref refsJT),
let us consider the differential equations for the harmonic oscillator:
```math
\begin{aligned}
\dot{x} & = y, \\
\dot{y} & = -x,
\end{aligned}
```
with the initial condition ``\mathbf{x}_0=[x_0, y_0]^T``.
We illustrate jet transport techniques using Euler's method
```math
\mathbf{x}_{n+1} = \mathbf{x}_n + h \mathbf{f}(\mathbf{x}_n).
```

Instead of considering the initial conditions ``\mathbf{x}_0``, we consider
the time evolution of the polynomial
```math
P_{0,\mathbf{x}_0}(\delta\mathbf{x}) = [x_0+\delta x, y_0 + \delta y]^T,
```
where ``\delta x`` and ``\delta y`` are small perturbations. Below we
concentrate in polynomials of order 1 in ``\delta x`` and ``\delta y``; since
the equations of motion of the harmonic oscillator are linear, there are
no higher order terms.

Using Euler's method we obtain
```math
\begin{aligned}
  \mathbf{x}_1 & =
  \left(
    \begin{array}{c}
    x_0 + h y_0 \\
    y_0 - h x_0
    \end{array}
  \right)
  + \left(
      \begin{array}{cc}
         1 & h \\
        -h & 1
      \end{array}
    \right)
    \left(
      \begin{array}{c}
        \delta x\\
        \delta y
      \end{array}
    \right). \\
  \mathbf{x}_2 & =
  \left(
    \begin{array}{c}
    1-h^2 x_0 + 2 h y_0 \\
    1-h^2 y_0 - 2 h x_0
    \end{array}
  \right)
  + \left(
    \begin{array}{cc}
      1-h^2 & 2 h \\
      -2 h & 1-h^2
    \end{array}
    \right)
    \left(
      \begin{array}{c}
        \delta x\\
        \delta y
      \end{array}
    \right).
\end{aligned}
```

The first terms in the expressions for ``\mathbf{x}_1`` and ``\mathbf{x}_2``
above
correspond to the result of an Euler integration step using the initial conditions
only. The other terms are the (linear) corrections which involve the small
perturbations ``\delta x`` and ``\delta y``.

In general, for differential equations involving non-linear terms, the resulting
expansions in ``\delta x`` and ``\delta y`` will reflect aspects of the
non-linearities of the ODEs. Clearly, jet transport techniques allow to address
stability properties beyond the linear case, though memory constraints may
play a role. See [this example](@ref pendulum) illustrating the
implementation for the simple pendulum, and [this one](@ref jettransport2)
illustrating the construction of a Poincaré map with Jet transport techniques.


## Explicit dependence on time

Consider the equation ``\dot{x} = \sin(t) x`` with initial condition
``x(0) = 1 + \xi``. If we use a `Taylor1` polynomial for the initial perturbation
`ξ`, the coefficients of the Taylor expansion of `x` in time are themselves
`Taylor1` polynomials in `ξ`.

To distinguish time from the initial perturbation, TaylorIntegration uses
the same representation for `t` and `x`. Each coefficient of `t` is a
constant polynomial in `ξ`. Thus, in the product `sin(t) * x`, both
factors are expanded in time.

```@example nested_time
using TaylorIntegration

f(x, p, t) = sin(t) * x
ξ = Taylor1(2)
x0 = 1 + ξ
sol = taylorinteg(f, x0, 0.0, 1.0, 16, 1e-14)
@assert last(sol.x) ≈ x0 * exp(1 - cos(1.0))
last(sol.x)
```

Here `x` and `t` in the equations of motion have type
`Taylor1{Taylor1{Float64}}`. A polynomial parameter `p` in a product
such as `p * x` remains independent of time. For a system of ODEs,
`taylorinteg` extends the initial polynomials of lower order with zeros
to the largest order. Use the same order for polynomial parameters.
For example, use `[1 + ξ, zero(ξ)]` for an initial perturbation in the first
component only.

This applies to both the default and the parsed methods of
[`TaylorIntegration.jetcoeffs!`](@ref). In the equations of motion and
the functions they call, use `t::Taylor1` or omit the type declaration.
For compatibility, the default method still passes a time with real
coefficients to equations that require `t::Taylor1{<:Real}` and issues
a warning. In this case a product such as `sin(t) * x` may give
incorrect results.

In the example above, `constant_term(t)` is a polynomial in
`ξ` and `constant_term(constant_term(t))` gives the time at the beginning
of the step. The times in `sol.t` remain real.

### [References](@id refsJT)

[1] D. Pérez-Palau, Josep J. Masdemont, Gerard Gómez, 2015, Celest. Mech. Dyn. Astron.
123, 239.

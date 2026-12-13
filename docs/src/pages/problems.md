# Choosing a Problem

Consider a heated bar with fixed temperatures at both ends. Even with
both temperatures prescribed, you need an initial value problem to find
how the bar warms up. To find its final temperature profile directly,
solve a boundary value problem.

## Problem Types

Choose a question to jump to the worked example, or open the problem
guide for more detail.

| Question | Problem guide | Solver |
|:---|:---|:---|
| [How does a known state evolve?](#Heat-Equation) | [Initial value problem (IVP)](../problems/initial_value.md) | `InitialValueSolver` |
| [What steady state solves a linear equation?](#Poisson-Equation-(BVP)) | [Linear boundary value problem (LBVP)](../problems/linear_boundary_value.md) | `BoundaryValueSolver` |
| [What if the steady equation is nonlinear?](#Nonlinear-Steady-State) | [Nonlinear boundary value problem (NLBVP)](../problems/nonlinear_boundary_value.md) | `BoundaryValueSolver` with Newton iteration |
| [Which modes grow or decay, and how fast?](#Decay-Rates-and-Modes) | [Eigenvalue problem (EVP)](../problems/eigenvalue.md) | `EigenvalueSolver` |

For a **boundary value problem (BVP)**, check how the unknown enters the
equation. If ``T`` is the unknown and ``a(z)`` is prescribed, ``a(z)T`` is linear.
A term such as ``T^2`` makes the equation nonlinear. Newton iteration starts
from an **initial guess** and repeatedly solves a linear problem to correct
it. An IVP starts from the physical **initial state** at a particular time.

For a **stability calculation**, first find the base state, then linearize
about it and solve an EVP. To follow a disturbance as it grows and interacts
with other modes, use an IVP.

The [two-dimensional flow example](#Incompressible-Navier-Stokes) shows
how to combine velocity, pressure and two different wall conditions.

## Building a Problem

1. **Define the domain.** Choose coordinates, a distributor and a basis for
   each direction. The examples use Chebyshev polynomials on a bounded
   interval and Fourier modes in a periodic direction.
2. **List the unknowns.** Create the fields and pass them to the problem
   constructor. Include the extra unknowns needed for wall conditions and
   gauges. For example, `InitialValueProblem([T, tau1, tau2])` solves for
   one temperature field and two boundary corrections.
3. **Register known quantities.** Use `add_parameters!` for coefficients,
   prescribed fields and named expressions. For the bar, a prescribed heat
   source field is a parameter and the temperature is an unknown.
4. **Write the equations and constraints.** Use `add_equation!` for each
   bulk equation and `add_bc!` for each independent wall or gauge condition.
5. **Initialize, solve and check.** Supply an initial state or guess where
   needed. Use `run!` or `step!` to advance an IVP and `solve!` for a BVP or
   EVP. Compare the solution with a known result or check its residual
   and boundary values.

## Adding Equations

### Equation Syntax

Each call to `add_equation!` adds one equation of the form `"LHS = RHS"`.
The left-hand side (LHS) and right-hand side (RHS) serve different roles
in each problem.

| Problem | Left-hand side | Right-hand side |
|:---|:---|:---|
| IVP with implicit–explicit (IMEX) stepping | Time derivatives and linear terms to treat implicitly | Explicit terms, including nonlinear advection and forcing |
| Linear BVP | All terms containing unknowns | Prescribed data independent of the unknowns |
| Nonlinear BVP | Linear operator on the unknowns | Forcing and nonlinear terms. Newton iteration linearizes the full residual. |
| EVP for growth rates | Linearized equation with `dt(v)` marking the mass term | Zero |

For example, `"∂t(s) - nu*Δ(s) = -u⋅∇(s)"` treats diffusion implicitly
and advection explicitly. To treat an additional unit-speed drift in ``x``
implicitly, change the left side to `∂t(s) - nu*Δ(s) + ∂x(s)`.

Suppose `Ra` and `Pr` are constants and `w` is an unknown. Writing
`= Ra*Pr*w` treats that linear term explicitly. The warning from
`add_equation!` is advisory. Explicit treatment may require a smaller
timestep. For implicit treatment, move the term to the left as `-Ra*Pr*w`.

### Parameters and Operations

The problem registers its unknowns by name. Equation strings resolve
additional names through `problem.namespace`, so call
`add_parameters!(problem; nu=0.01)` before referring to `nu`. A Julia
variable outside the problem is invisible to the equation parser until
you register it or interpolate its value into the string.

- `∂t` and `dt` denote a time derivative. Use `∂x`, `∂y` and `∂z` for
  coordinate derivatives, `Δ` or `lap` for the Laplacian and `Δ⁴` for
  four applications of the Laplacian.
- `∇` or `grad`, `div`, `curl`, `trace` and `skew` act on fields.
  The shorthand `u⋅∇(s)` applies advection component by component.
- `lift` inserts a boundary correction and `integ` forms an integral.
  Arithmetic and functions such as `sin`, `cos`, `exp` and `sqrt` are
  available in expressions. See [operators](operators.md) for more.

### Equation Sizing

Tarang determines the row count from the expression on the left, so
equations can be added in any order. If a scalar field has ``D`` coefficients,
its bulk equation contributes ``D`` rows. A two-component vector equation
on that domain contributes ``2D`` rows. A prescribed value at one endpoint
of a one-dimensional interval contributes one row.

## Boundary Conditions

For the second-order equations on the bar, the two endpoint values add
two equations. The [tau method](tau_method.md) supplies two extra unknowns
to keep the system square. Each `lift` gives a correction a polynomial
shape in the bounded direction. The solver determines both amplitudes
together.

An endpoint has no coordinates along it, so the scalar taus on the bar
use the empty tuple `()`. In a layer periodic in ``x`` and bounded in ``z``,
each wall spans ``x``. The wall taus then keep the Fourier basis `(xb,)`.

### Scalar Walls

Choose **one** of these alternatives for the lower end of the bar.
Pass the chosen string to `add_bc!` and prescribe a second condition at
the other end.

| Condition | Equation string |
|:---|:---|
| Dirichlet, prescribed temperature | `"T(z=0) = 1"` |
| Neumann, zero temperature gradient | `"∂z(T)(z=0) = 0"` |
| Robin, ``T+\partial_n T=2`` | `"T(z=0) - ∂z(T)(z=0) = 2"` |

Tarang differentiates in the direction of increasing ``z``.
The outward normal points toward decreasing ``z`` at the lower end, so
``\partial_n T=-\partial_z T`` there. At the upper end,
``\partial_n T=\partial_z T``.

The Robin row can also be written
`add_bc!(problem, robin_bc("T", "z", 0.0, 1.0, -1.0, 2.0))`.
Use either form once. For ``T''=0`` with ``T(1)=0``, either gives ``T=1-z``.
The helpers `fixed_value!` and `insulating!` cover fixed values and
zero gradients.

For an upper bound stored in Julia as `Lz`, write `"T(z=$Lz) = 0"` or
register `Lz` before using `"T(z=Lz) = 0"`. An unknown position can cause
an error during solver construction. An unknown value on the right can
trigger a warning and leave the wall at zero. For a moving wall, compare
the measured value to its target at the current
[simulation time](tau_method.md#Inspecting-BC-Satisfaction).

### No-Slip and Stress-Free Walls

In a two-dimensional layer let ``u_x`` be the tangential velocity and ``u_z``
the normal velocity. At a flat, stationary wall, choose a condition for
each component.

- **No slip** fixes ``u_x=u_z=0``. Use `no_slip!` or a zero vector value.
- **An impermeable, stress-free wall** requires ``u_z=0`` and ``\partial_z u_x=0``.
  Use `stress_free_bc` with the coordinates in the order of the vector
  components, as in the [flow example](#Incompressible-Navier-Stokes).

The helper `free_slip!` and the string `"∂z(u)(z=1) = 0"` set the derivative
of every velocity component to zero. They leave the normal velocity free.

### First-Order Formulation and Gauges

The bar examples add two lifts directly to a second-order equation, using
`derivative_basis(zb, 2)`. The indices `-1` and `-2` select the last two
coefficient rows. The flow example uses
`derivative_basis(zb, 1)` and places the first lift in the velocity
gradient. Taking the divergence differentiates that lift, so the second
lift in the momentum equation can also use index `-1`.

Only the pressure gradient appears in the momentum equation. A **gauge**
fixes the arbitrary pressure offset. For a layer with periodic sides and
impermeable walls, add `integ(p) = 0` and a spatially constant scalar
`tau_p` in the continuity equation. This pair acts on the horizontal mean.

## Problem Validation

Build the solver after registering the equations and constraints. The
constructor merges the conditions from `add_bc!` into the equation list
before calling `validate_problem`. Calling it yourself too early on the
heat example gives one equation for three variables. After the merge,
there are three equations and three variables.

For IVPs and EVPs, when the counts of equations and variables differ,
Tarang also checks whether vector or tensor components balance the system.
The flow example has six equation strings for five fields because a single
stress-free wall expands into two scalar conditions. For BVPs the count
check is a lower bound. These checks cannot establish that the equations
are independent or that the solution is accurate.

| Symptom | What to check |
|:---|:---|
| Equation count mismatch | Look for a missing tau, a missing wall, or the same condition registered twice. |
| Singular solve | Check for a free constant and for identical lift columns. A Poisson equation with only derivative data needs a reference value or mean and compatible forcing. |
| Unexpected wall values | Check the sign of the normal derivative, parameter names, and the initial state. |
| Correct walls but inaccurate interior | Check the equation residual, increase resolution and, for an IVP, reduce the timestep. |

## Common Problem Patterns

The next four examples use the same bar, ``0\le z\le 1``, with temperatures
``T(0)=1`` and ``T(1)=0``. Time is measured in diffusion units. Each Julia
block on this page is a complete serial CPU example. Run any one in a
fresh session with [Tarang installed](../getting_started/installation.md).

### Heat Equation

**How does the temperature change with time?** Use `InitialValueProblem`.
With uniform heating, the equation and initial temperature are

```math
\begin{gathered}
\partial_t T - \partial_z^2 T = 2,\\
T(z,0)=1-z^2-0.1\sin(\pi z).
\end{gathered}
```

The sine term vanishes at both ends, so the initial state already satisfies
the walls. The quadratic part balances the heater. Since the second
derivative of the sine is ``-\pi^2\sin(\pi z)``, its amplitude decays as
``0.1\,e^{-\pi^2t}``.

```julia
using Tarang

coords = CartesianCoordinates("z")
dist = Distributor(coords; dtype=Float64, device=CPU())
zb = ChebyshevT(coords["z"]; size=24, bounds=(0.0, 1.0))
domain = Domain(dist, (zb,))
T = ScalarField(domain, "T")
tau1 = ScalarField(dist, "tau1", (), Float64)
tau2 = ScalarField(dist, "tau2", (), Float64)
lb = derivative_basis(zb, 2)

problem = InitialValueProblem([T, tau1, tau2])
add_parameters!(problem; l1=lift(tau1, lb, -1), l2=lift(tau2, lb, -2))
add_equation!(problem, "∂t(T) - Δ(T) + l1 + l2 = 2")
add_bc!(problem, "T(z=0) = 1")
add_bc!(problem, "T(z=1) = 0")

z, = local_grids(dist, zb)
grid_data!(T) .= 1 .- z.^2 .- 0.1 .* sinpi.(z)
solver = InitialValueSolver(problem, RK222(); dt=1e-3)
run!(solver; stop_iteration=10, progress=false)

amplitude = 0.1 * exp(-π^2 * solver.sim_time)
expected = 1 .- z.^2 .- amplitude .* sinpi.(z)
values_T = grid_data!(T)
solution_error = maximum(abs.(values_T .- expected))
wall_error = max(abs(first(values_T) - 1), abs(last(values_T)))
@show solver.sim_time amplitude solution_error wall_error
@assert solution_error < 1e-7
@assert wall_error < 1e-12
close(dist)
```

`local_grids` gives the grid coordinates. Use `grid_data!(T) .= ...` to
fill the field at those points and `grid_data!(T)` to read it after the run.
At ``t=0.01`` the amplitude should have fallen from `0.1` to about `0.090602`.
The first assertion checks every grid point. The second checks the ends
separately because the [Chebyshev grid](bases.md) includes both walls.

### Poisson Equation (BVP)

**What temperature does the bar settle to?** Set the time derivative to
zero to obtain ``-T''=2``. Integrating twice and enforcing the two wall
values gives ``T=1-z^2``. Use `LinearBoundaryValueProblem` to find that
profile directly. This solve needs neither an initial temperature nor a
timestep.

```julia
using Tarang

coords = CartesianCoordinates("z")
dist = Distributor(coords; dtype=Float64, device=CPU())
zb = ChebyshevT(coords["z"]; size=24, bounds=(0.0, 1.0))
domain = Domain(dist, (zb,))
T = ScalarField(domain, "T")
tau1 = ScalarField(dist, "tau1", (), Float64)
tau2 = ScalarField(dist, "tau2", (), Float64)
lb = derivative_basis(zb, 2)

problem = LinearBoundaryValueProblem([T, tau1, tau2])
add_parameters!(problem; l1=lift(tau1, lb, -1), l2=lift(tau2, lb, -2))
add_equation!(problem, "-Δ(T) + l1 + l2 = 2")
add_bc!(problem, "T(z=0) = 1")
add_bc!(problem, "T(z=1) = 0")
solve!(BoundaryValueSolver(problem))

z, = local_grids(dist, zb)
expected = 1 .- z.^2
values_T = grid_data!(T)
solution_error = maximum(abs.(values_T .- expected))
wall_error = max(abs(first(values_T) - 1), abs(last(values_T)))
@show solution_error wall_error
@assert solution_error < 1e-12
@assert wall_error < 1e-12
close(dist)
```

The exact profile is a quadratic, so both errors should be near machine
precision. For a periodic direction along the wall, see the
[two-dimensional Poisson example](tau_method.md#From-an-interval-to-a-Fourier–Chebyshev-strip).

### Nonlinear Steady State

**What if the heat loss depends on the temperature?** Add a loss ``T^2``.
To check the calculation, choose a prescribed source ``q(z)`` that keeps
the same exact solution.

```math
\begin{gathered}
-T''=q(z)-T^2,\\
q(z)=2+(1-z^2)^2.
\end{gathered}
```

Substituting ``T=1-z^2`` makes the right side equal to two.
`NonlinearBoundaryValueProblem` treats `source` as known and updates
`T` by Newton iteration. Start from the straight line joining the wall
temperatures. It differs from the exact solution throughout the interior.

```julia
using Tarang

coords = CartesianCoordinates("z")
dist = Distributor(coords; dtype=Float64, device=CPU())
zb = ChebyshevT(coords["z"]; size=24, bounds=(0.0, 1.0))
domain = Domain(dist, (zb,))
T = ScalarField(domain, "T")
tau1 = ScalarField(dist, "tau1", (), Float64)
tau2 = ScalarField(dist, "tau2", (), Float64)
lb = derivative_basis(zb, 2)
source = ScalarField(domain, "source")
z, = local_grids(dist, zb)
expected = 1 .- z.^2
grid_data!(source) .= 2 .+ expected.^2
grid_data!(T) .= 1 .- z

problem = NonlinearBoundaryValueProblem([T, tau1, tau2])
add_parameters!(problem; source, l1=lift(tau1, lb, -1), l2=lift(tau2, lb, -2))
add_equation!(problem, "-Δ(T) + l1 + l2 = source - T*T")
add_bc!(problem, "T(z=0) = 1")
add_bc!(problem, "T(z=1) = 0")
solver = BoundaryValueSolver(problem; tolerance=1e-10, max_iterations=20)
solve!(solver)

values_T = grid_data!(T)
solution_error = maximum(abs.(values_T .- expected))
wall_error = max(abs(first(values_T) - 1), abs(last(values_T)))
@show solution_error wall_error
@assert solution_error < 1e-8
@assert wall_error < 1e-10
close(dist)
```

The initial guess misses the midpoint temperature by ``1/4``. After Newton
iteration the largest error on the grid should be below `1e-8`. In a
problem with multiple solutions, changing the guess can select a different
branch.

### Decay Rates and Modes

**How quickly do disturbances fade?** Return to the original, linear heat
equation and write ``T=1-z^2+v``. The steady profile accounts for both the
source and the prescribed wall values. The disturbance ``v`` therefore
satisfies ``\partial_t v-\partial_z^2v=0`` and **zero values at both ends**.

For ``v(z,t)=\phi(z)e^{\sigma t}`` the equation becomes
``\sigma\phi-\phi''=0``. In `EigenvalueProblem`, keep `dt(v)` to identify
the term that the solver multiplies by the eigenvalue ``\sigma``.
Request the three eigenvalues of smallest magnitude with `which=:SM`.

```julia
using Tarang

coords = CartesianCoordinates("z")
dist = Distributor(coords; dtype=Float64, device=CPU())
zb = ChebyshevT(coords["z"]; size=24, bounds=(0.0, 1.0))
domain = Domain(dist, (zb,))
v = ScalarField(domain, "v")
tau1 = ScalarField(dist, "tau1", (), Float64)
tau2 = ScalarField(dist, "tau2", (), Float64)
lb = derivative_basis(zb, 2)

problem = EigenvalueProblem([v, tau1, tau2]; eigenvalue=:σ)
add_parameters!(problem; l1=lift(tau1, lb, -1), l2=lift(tau2, lb, -2))
add_equation!(problem, "dt(v) - Δ(v) + l1 + l2 = 0")
add_bc!(problem, "v(z=0) = 0")
add_bc!(problem, "v(z=1) = 0")
solver = EigenvalueSolver(problem; nev=3, which=:SM)
eigenvalues, eigenvectors = solve!(solver)

rates = sort(real.(eigenvalues); rev=true)
@show rates
@assert length(rates) == 3
@assert maximum(abs, imag.(eigenvalues)) < 1e-8
@assert isapprox(rates, -(π .* (1:3)).^2; rtol=1e-6)
close(dist)
```

The modes are ``\sin(n\pi z)`` with rates ``-(n\pi)^2``. Expect approximately
`[-9.87, -39.48, -88.83]`. The first rate, ``-\pi^2``, explains the
exponential decay in the
[heat example](#Heat-Equation). For this single interval, the columns of
`eigenvectors` contain the corresponding coefficient vectors in the
original solver order. The sort above only changes the displayed rates.

### Incompressible Navier-Stokes

A time-dependent flow is an IVP even though pressure has no time derivative.
Consider a layer periodic in ``x`` with a no-slip bottom and an impermeable,
stress-free top. Start with the horizontal velocity ``\sin(\pi z/2)`` and
zero vertical velocity. The horizontal velocity vanishes at the bottom
and its derivative vanishes at the top.

This flow has no horizontal variation, so advection vanishes. With viscosity
``\nu``, the exact velocity is

```math
\begin{gathered}
u_x(z,t)=e^{-\nu(\pi/2)^2 t}\sin(\pi z/2),\\
u_z(z,t)=0.
\end{gathered}
```

```julia
using Tarang

coords = CartesianCoordinates("x", "z")
dist = Distributor(coords; dtype=Float64, device=CPU())
xb = RealFourier(coords["x"]; size=9, bounds=(0.0, 4.0), dealias=3/2)
zb = ChebyshevT(coords["z"]; size=16, bounds=(0.0, 1.0), dealias=3/2)
domain = Domain(dist, (xb, zb))
p = ScalarField(domain, "p")
u = VectorField(domain, "u")
tau_p = ScalarField(dist, "tau_p", (), Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (xb,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (xb,), Float64)

nu = 0.1
_, ez = unit_vector_fields(coords, dist)
lb = derivative_basis(zb, 1)
wall_lift = A -> lift(A, lb, -1)
grad_u = grad(u) + ez * wall_lift(tau_u1)
problem = InitialValueProblem([p, u, tau_p, tau_u1, tau_u2])
add_parameters!(problem; nu, grad_u, wall_lift)
add_equation!(problem, "trace(grad_u) + tau_p = 0")
add_equation!(problem,
    "∂t(u) - nu*div(grad_u) + ∇(p) + wall_lift(tau_u2) = -u⋅∇(u)")
no_slip!(problem, "u", "z", 0.0)
add_bc!(problem, stress_free_bc("u", "z", 1.0;
                               component_coordinates=["x", "z"]))
add_bc!(problem, "integ(p) = 0")

x, z = local_grids(dist, xb, zb)
profile = sinpi.(z' ./ 2)
grid_data!(u.components[1]) .= profile
grid_data!(u.components[2]) .= 0
solver = InitialValueSolver(problem, RK222(); dt=1e-3)
run!(solver; stop_iteration=10, progress=false)

expected = exp(-nu * (π/2)^2 * solver.sim_time) .* profile
horizontal_error = maximum(abs.(grid_data!(u.components[1]) .- expected))
vertical_speed = maximum(abs, grid_data!(u.components[2]))
@show horizontal_error vertical_speed
@assert horizontal_error < 1e-8
@assert vertical_speed < 1e-10
close(dist)
```

The two velocity components are stored in coordinate order. The first
array index runs along ``x``. The row vector `z'` lets Julia broadcast the
same velocity profile across all horizontal positions. The assertions
check the decay of the horizontal flow and the absence of flow through
the walls.

### Rayleigh-Bénard Convection

To simulate convection, couple the velocity to a temperature field. The
[worked convection example](tau_method.md#Worked-Example:-2D-Rayleigh–Bénard-Convection)
uses no-slip conditions at both plates, adds two scalar wall taus for
temperature and couples temperature to momentum through buoyancy. A small
horizontal temperature perturbation vanishes at both plates and starts
the motion.

Choose the [convection IVP](../tutorials/ivp_2d_rbc.md) to follow the
flow in time. To find the growth rates of infinitesimal perturbations,
linearize about the conductive state and follow the
[stability analysis guide](../tutorials/eigenvalue_problems.md).

!!! note "Distributed channels"
    For a distributed two-dimensional channel, put the Chebyshev axis
    first. The default MPI right-hand-side compiler rejects explicit
    wall-normal derivatives. Check [MPI layout restrictions](parallelism.md#Restrictions-under-MPI)
    and [supported evaluations](@ref rhs-compilation) before adapting
    the serial examples.

## See Also

- [Problem API](../api/problems.md) covers constructors, parameters and constraints.
- [Boundary conditions](../tutorials/boundary_conditions.md) includes mixed walls, moving data and fluxes.
- [Solvers](solvers.md) and [timesteppers](timesteppers.md#Where-each-scheme-runs) cover solver options and backend support.

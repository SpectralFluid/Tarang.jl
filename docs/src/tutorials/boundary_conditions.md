# Tutorial: Boundary Conditions

Choose the boundary condition from the quantity prescribed at the wall.

- **Dirichlet**: Specify field value at boundary
- **Neumann**: Specify derivative at boundary
- **Robin**: Linear combination of value and derivative
- **Periodic**: Automatic for Fourier bases

## The Tau Method Approach

For bounded directions, include the wall constraints and their tau unknowns
when assembling the problem.

1. Add one scalar tau degree of freedom per scalar constraint. A vector wall condition contributes one row per component.
2. Include the taus in the problem's field list and lift the boundary taus into the implicit equations.
3. Register the constraints with `add_bc!`. The solver determines all tau values jointly.

Validation counts both bulk equations and constraints.

| problem | check | message |
|---|---|---|
| `LinearBoundaryValueProblem` / `NonlinearBoundaryValueProblem` | `n_equations >= n_variables` | `Number of equations (2) is less than number of variables (3)` |
| `InitialValueProblem` / `EigenvalueProblem` | `n_equations == n_variables` | `Number of equations (7) does not match number of variables (5)` |

## Complete Example: Poisson Equation

Solve ``\nabla^2u=-2`` with `u=0` at both walls. The two direct lifts use the
second-derivative basis and coefficient indices `-1` and `-2`. The exact
solution is `u = z(Lz - z)`.

```julia
using Tarang

# Create coordinates, distributor, and bases
coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
x_basis = RealFourier(coords["x"]; size=4,  bounds=(0.0, 2π))   # periodic (separable)
z_basis = ChebyshevT(coords["z"];  size=16, bounds=(0.0, 1.0))  # bounded  (coupled)
dom = Domain(dist, (x_basis, z_basis))

# Field to solve for
u = ScalarField(dom, "u")

# Step 1: Create tau fields (one per BC)
# These live on the x-basis only (boundary is a line in 2D)
tau1 = ScalarField(dist, "tau1", (x_basis,), Float64)  # For BC at z=0
tau2 = ScalarField(dist, "tau2", (x_basis,), Float64)  # For BC at z=1

# Step 2: Add ALL fields to problem (including tau fields)
problem = LinearBoundaryValueProblem([u, tau1, tau2])

# Step 3: Register the lifted tau terms as parameters
#         (use the 2nd-derivative basis for a 2nd-order problem)
lb2 = derivative_basis(z_basis, 2)
add_parameters!(problem; l1=lift(tau1, lb2, -1), l2=lift(tau2, lb2, -2))

# Step 4: Add equation referencing the lifted tau parameters
add_equation!(problem, "Δ(u) + l1 + l2 = -2")

# Step 5: Add boundary conditions
add_bc!(problem, "u(z=0)   = 0")
add_bc!(problem, "u(z=1.0) = 0")

# Solve
solver = BoundaryValueSolver(problem)
solve!(solver)
ensure_layout!(u, :g)   # solve! writes coefficients; switch to grid space to read u
```

The solution matches `z(1 - z)` at every grid point to `1.4e-16`, and both walls
come out at exactly `0.0`.

For a single Chebyshev axis, drop the Fourier direction and define both taus
on `()`. The solve then has one coupled subproblem.

## Dirichlet Boundary Conditions

Fix the value of a field at the boundary.

### Basic Setup

Continuing with the `dist`, `x_basis`, `z_basis` and `dom` from above:

```julia
T = ScalarField(dom, "T")

# Create tau fields for each Dirichlet BC
tau_T1 = ScalarField(dist, "tau_T1", (x_basis,), Float64)
tau_T2 = ScalarField(dist, "tau_T2", (x_basis,), Float64)

# Add to problem
problem = LinearBoundaryValueProblem([T, tau_T1, tau_T2])

# Register the lifted tau terms (2nd-order problem -> 2nd-derivative basis)
lb2 = derivative_basis(z_basis, 2)
add_parameters!(problem; l1=lift(tau_T1, lb2, -1), l2=lift(tau_T2, lb2, -2), source=0.0)

# Add equation referencing the lifted tau parameters
add_equation!(problem, "Δ(T) + l1 + l2 = source")

# Boundary conditions
add_bc!(problem, "T(z=0) = 1")   # hot wall
add_bc!(problem, "T(z=1) = 0")   # cold wall

solver = BoundaryValueSolver(problem)
solve!(solver)
ensure_layout!(T, :g)
```

The temperature agrees with `T = 1 - z` to `2.5e-16`.

### No-Slip Velocity (Vector Fields)

For no slip, use two vector taus. Lift the first into the velocity gradient
and the second into momentum using `derivative_basis(z_basis, 1)`. Pair the
scalar continuity tau, `tau_p`, with the pressure gauge `integ(p) = 0`.

```julia
using Tarang

coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
x_basis = RealFourier(coords["x"]; size=8,  bounds=(0.0, 2π))
z_basis = ChebyshevT(coords["z"];  size=16, bounds=(0.0, 1.0))
dom = Domain(dist, (x_basis, z_basis))

p = ScalarField(dom, "p")
u = VectorField(dom, "u")

# Tau fields: scalar gauge for the pressure, one vector tau per lift site
tau_p  = ScalarField(dist, "tau_p", (), Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (x_basis,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (x_basis,), Float64)

# First-order reduction: grad_u = ∇u + ẑ·lift(tau_u1)
ex, ez     = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(z_basis, 1)
τ_lift(A)  = lift(A, lift_basis, -1)
grad_u     = grad(u) + ez * τ_lift(tau_u1)

problem = InitialValueProblem([p, u, tau_p, tau_u1, tau_u2])
add_parameters!(problem, nu=0.01, ez=ez, grad_u=grad_u, τ_lift=τ_lift)

# Continuity with tau_p (removes the pressure degeneracy)
add_equation!(problem, "trace(grad_u) + tau_p = 0")

# Momentum (single vector equation)
add_equation!(problem, "∂t(u) - nu*div(grad_u) + ∇(p) + τ_lift(tau_u2) = -u⋅∇(u)")

# No-slip boundary conditions (vector notation — all components at once)
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=1) = 0")
add_bc!(problem, "integ(p) = 0")   # pressure gauge, pays for tau_p

solver = InitialValueSolver(problem, RK222(); dt=1e-3)

# Start from a decaying shear layer
ux = u.components[1]
x, z = local_grids(dist, x_basis, z_basis)
ensure_layout!(ux, :g)
get_grid_data(ux) .= sin.(π .* z')
ensure_layout!(ux, :c)

run!(solver; stop_iteration=20, progress=false)
```

After 20 steps the no-slip walls hold to `1.1e-16` and the interior shear layer
has decayed slightly (`max|u_x| = 0.985`, from 1.0).

## Neumann Boundary Conditions

Neumann and Robin conditions use the positive coordinate derivative at both
walls. For an outward-normal flux on the lower `z` wall, use `∂T/∂n = -∂T/∂z`.

### Basic Setup

```julia
T = ScalarField(dom, "T")
tau_T1 = ScalarField(dist, "tau_T1", (x_basis,), Float64)
tau_T2 = ScalarField(dist, "tau_T2", (x_basis,), Float64)

problem = LinearBoundaryValueProblem([T, tau_T1, tau_T2])

# Register the lifted tau terms (2nd-order problem -> 2nd-derivative basis)
lb2 = derivative_basis(z_basis, 2)
add_parameters!(problem; l1=lift(tau_T1, lb2, -1), l2=lift(tau_T2, lb2, -2), source=0.0)

add_equation!(problem, "Δ(T) + l1 + l2 = source")

# Neumann: prescribed flux at z=0, Dirichlet at z=1
add_bc!(problem, "∂z(T)(z=0) = 1")
add_bc!(problem, "T(z=1) = 0")

solver = BoundaryValueSolver(problem)
solve!(solver)
ensure_layout!(T, :g)
```

The exact solution is `T = z - 1`, and the solve returns it to `2.5e-16`.

Two Neumann conditions on a Laplacian leave an arbitrary additive constant.
Fix the level with a Dirichlet condition or a mean-value constraint.

### Per-Component Conditions (Stress-Free Walls)

`add_bc!(problem, "u(z=0) = 0")` constrains every component of the `VectorField`
`u`. For a stress-free wall, use the structured helper to impose zero normal
velocity and zero normal derivative of each tangential component:

```julia
add_bc!(problem, stress_free_bc("u", "z", 0.0;
                               component_coordinates=["x", "z"]))
add_bc!(problem, stress_free_bc("u", "z", 1.0;
                               component_coordinates=["x", "z"]))
```

The coordinate list must match the vector component order. In three dimensions,
use `["x", "y", "z"]` for a vector in that order. Each generated condition
contributes one scalar row and works with a whole-vector bulk equation and
vector tau fields.

The `free_slip!` convenience helper instead applies zero coordinate derivative
to the named field, including every component of a vector. Use `stress_free_bc`
for an impermeable wall: it also fixes the normal velocity to zero.

Alternatively, declare the components as separate `ScalarField`s, each with
its own tau pair. The following example uses no slip at the bottom and a
stress-free wall at the top:

```julia
ux = ScalarField(dom, "ux")
uz = ScalarField(dom, "uz")

tx1 = ScalarField(dist, "tx1", (x_basis,), Float64)
tx2 = ScalarField(dist, "tx2", (x_basis,), Float64)
tz1 = ScalarField(dist, "tz1", (x_basis,), Float64)
tz2 = ScalarField(dist, "tz2", (x_basis,), Float64)

problem = LinearBoundaryValueProblem([ux, uz, tx1, tx2, tz1, tz2])
lb2 = derivative_basis(z_basis, 2)
add_parameters!(problem; lx1=lift(tx1, lb2, -1), lx2=lift(tx2, lb2, -2),
                         lz1=lift(tz1, lb2, -1), lz2=lift(tz2, lb2, -2))

add_equation!(problem, "Δ(ux) + lx1 + lx2 = -2")
add_equation!(problem, "Δ(uz) + lz1 + lz2 = 0")

add_bc!(problem, "ux(z=0) = 0")       # no-slip at the bottom
add_bc!(problem, "∂z(ux)(z=1) = 0")   # stress-free at the top
add_bc!(problem, "uz(z=0) = 0")
add_bc!(problem, "uz(z=1) = 0")

solver = BoundaryValueSolver(problem)
solve!(solver)
ensure_layout!(ux, :g)
```

The exact solution is `ux = 2z - z²` (zero value at the bottom, zero slope at the
top), recovered to `1.7e-16`.

## Robin Boundary Conditions

Linear combination on a `z` wall:
$\alpha u + \beta \frac{\partial u}{\partial z} = \gamma$.
To prescribe $\alpha u + \beta_n \partial u/\partial n = \gamma$ at the
lower wall, pass `beta = -beta_n`; at the upper wall, pass `beta = beta_n`.

Parameters registered with `add_parameters!` may be used as constant
coefficients on the left-hand side and in constant or spatial/time-dependent
right-hand sides. Raw Robin strings and `robin_bc(...)` both refresh moving
RHS values. Time-dependent coefficients that change the boundary matrix remain
unsupported.

```julia
T = ScalarField(dom, "T")
tau_T1 = ScalarField(dist, "tau_T1", (x_basis,), Float64)
tau_T2 = ScalarField(dist, "tau_T2", (x_basis,), Float64)

problem = LinearBoundaryValueProblem([T, tau_T1, tau_T2])

# Register the lifted tau terms and the scalar parameters
lb2 = derivative_basis(z_basis, 2)
add_parameters!(problem; l1=lift(tau_T1, lb2, -1), l2=lift(tau_T2, lb2, -2),
                         h=10.0, k=1.0, T_amb=25.0, source=0.0)

add_equation!(problem, "Δ(T) + l1 + l2 = source")

# Convective heat transfer at top: h*T + k*dT/dz = h*T_ambient
add_bc!(problem, "h*T(z=1) + k*∂z(T)(z=1) = h*T_amb")

# Dirichlet at bottom
add_bc!(problem, "T(z=0) = 100")

solver = BoundaryValueSolver(problem)
solve!(solver)
ensure_layout!(T, :g)
```

The solve returns `T = 100 - 68.18 z`, and the Robin residual
`h·T(1) + k·T'(1)` comes out at exactly `250.0 = h·T_amb`.

!!! warning "Register boundary parameters"
    Register `Tbot` with `add_parameters!` before naming it in a boundary
    string, or interpolate its value. An unknown RHS can be enforced as zero.
    [Constants and parameters in BC expressions](#Constants-and-parameters-in-BC-expressions)

## Periodic Boundary Conditions

Fourier bases enforce periodicity without tau fields.

```julia
# Fourier basis implies periodicity
periodic_x = RealFourier(coords["x"]; size=128, bounds=(0.0, 2π))

# No boundary conditions or tau fields needed for x-direction
# The Fourier representation automatically enforces u(x=0) = u(x=2π)
```

`periodic_bc("u", "x")` records periodicity in the boundary manager. It adds
no equation and requires an already periodic basis.

## The lift() Operator

`lift(tau, derivative_basis(basis, order), -k)` inserts a tau correction at a
bounded-axis coefficient. Register the expression once to use it by name.

```julia
u    = ScalarField(dom, "u")
tau1 = ScalarField(dist, "tau1", (x_basis,), Float64)
tau2 = ScalarField(dist, "tau2", (x_basis,), Float64)
problem = LinearBoundaryValueProblem([u, tau1, tau2])

lb2 = derivative_basis(z_basis, 2)   # direct 2nd-order equation -> 2nd-derivative basis
add_parameters!(problem; l1=lift(tau1, lb2, -1), l2=lift(tau2, lb2, -2))
add_equation!(problem, "Δ(u) + l1 + l2 = -2")
```

The order index `-1` lifts into the last coefficient row, `-2` the
second-to-last, and so on. The number of taus (and lift terms) must match the
operator order in the bounded direction.

### Which derivative_basis order?

The lift basis order follows the order of the operator you are lifting **into**, and
that depends on which formulation you wrote:

| Formulation | Lift basis | Tau layout |
|---|---|---|
| Direct 2nd-order equation, e.g. `Δ(u) + l1 + l2 = f` | `derivative_basis(z_basis, 2)` | two taus, lifted at `-1` and `-2` |
| First-order reduction, `grad_u = grad(u) + ez*lift(tau_u1, …, -1)` then `div(grad_u)` | `derivative_basis(z_basis, 1)` | two taus, each lifted at `-1` — one into the gradient, one into the equation |
| Direct 4th-order equation (∇⁴) | `derivative_basis(z_basis, 4)` | four taus, lifted at `-1 … -4` |

!!! note "Lift matrix"
    At a fixed mode, the subproblem lift column depends on the coupled axis size.
    Standalone evaluation also uses the supplied basis. [Tau method](../pages/tau_method.md)

### Mode Selection Guidelines

| Operator Order | Number of BCs | Number of lift() terms | derivative_basis order | Lift indices  |
|----------------|---------------|------------------------|------------------------|---------------|
| 1st (∂/∂z)     | 1             | 1                      | 1                      | -1            |
| 2nd (∂²/∂z²)   | 2             | 2                      | 2                      | -1, -2        |
| 4th (∇⁴)       | 4             | 4                      | 4                      | -1, -2, -3, -4|

### Example: Fourth-Order Problem

For a biharmonic equation (∇⁴u = f) with 4 boundary conditions:

```julia
u = ScalarField(dom, "u")

# Four tau fields needed
tau_u1 = ScalarField(dist, "tau_u1", (x_basis,), Float64)
tau_u2 = ScalarField(dist, "tau_u2", (x_basis,), Float64)
tau_u3 = ScalarField(dist, "tau_u3", (x_basis,), Float64)
tau_u4 = ScalarField(dist, "tau_u4", (x_basis,), Float64)

problem = LinearBoundaryValueProblem([u, tau_u1, tau_u2, tau_u3, tau_u4])

# Register the lifted tau terms (4th-order problem -> 4th-derivative basis)
lb4 = derivative_basis(z_basis, 4)
add_parameters!(problem; l1=lift(tau_u1, lb4, -1), l2=lift(tau_u2, lb4, -2),
                         l3=lift(tau_u3, lb4, -3), l4=lift(tau_u4, lb4, -4), f=1.0)

# Biharmonic equation with all four lifted tau terms
add_equation!(problem, "Δ(Δ(u)) + l1 + l2 + l3 + l4 = f")

# Clamped beam: u = 0 and du/dz = 0 at both ends
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "∂z(u)(z=0) = 0")
add_bc!(problem, "u(z=1) = 0")
add_bc!(problem, "∂z(u)(z=1) = 0")

solver = BoundaryValueSolver(problem)
solve!(solver)
ensure_layout!(u, :g)
```

The clamped beam with a unit load has the exact solution `u = z²(1-z)²/24`, which
the solve reproduces to `1.4e-18`.

## Complete Examples

### Channel Flow (Poiseuille Flow)

A constant pressure gradient drives the channel through the body force `-dpdx*ex`.

```julia
using Tarang

Lx, Lz = 2π, 1.0
Nx, Nz = 16, 16
nu   = 0.01
dpdx = -1.0

coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
x_basis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, Lx))
z_basis = ChebyshevT(coords["z"];  size=Nz, bounds=(0.0, Lz))
dom = Domain(dist, (x_basis, z_basis))

p = ScalarField(dom, "p")
u = VectorField(dom, "u")

# First-order tau fields
tau_p  = ScalarField(dist, "tau_p", (), Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (x_basis,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (x_basis,), Float64)

# First-order viscous operator
ex, ez     = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(z_basis, 1)
τ_lift(A)  = lift(A, lift_basis, -1)
grad_u     = grad(u) + ez * τ_lift(tau_u1)

problem = InitialValueProblem([u, p, tau_u1, tau_u2, tau_p])
add_parameters!(problem, nu=nu, dpdx=dpdx, ex=ex, grad_u=grad_u, τ_lift=τ_lift)

# Continuity with tau_p (removes degeneracy)
add_equation!(problem, "trace(grad_u) + tau_p = 0")

# Momentum (vector form) — dpdx is the driving pressure gradient
add_equation!(problem, "∂t(u) - nu*div(grad_u) + ∇(p) + τ_lift(tau_u2) = -u⋅∇(u) - dpdx*ex")

# No-slip at both walls (vector notation)
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=1) = 0")
add_bc!(problem, "integ(p) = 0")   # pressure gauge

solver = InitialValueSolver(problem, RK222(); dt=1e-3)
run!(solver; stop_iteration=50, progress=false)
```

Starting from rest, the flow is still in its linear start-up phase after 50 steps
(`t = 0.05`): the measured peak is `max u_x = 0.0500`, matching `|dpdx|·t = 0.05`, and
no-slip holds at both walls to `7e-18`. The steady Poiseuille profile it is heading for
is `u_x = |dpdx|·z(Lz - z) / (2ν)`, which takes `t ≫ Lz²/ν` to establish.

!!! note "Two things to know about this forcing"
    * A **non-uniform** body force cannot be written as `parameter * unit_vector`. Build a
      real `VectorField` on the domain, fill its components in grid space, and register it
      with `add_parameters!(problem, F=F)`; then write `… = -u⋅∇(u) + F`.
    * Naming the parameter `dpdx` trips a false-positive parser warning —
      `Linear term on RHS: 'p' appears linearly on RHS` — because the name *contains* the
      variable name `p`. It is harmless (the run above is correct); rename the parameter
      (e.g. `fx`) if you want a clean log.

### Rayleigh-Bénard Convection

The full convection problem: momentum, continuity and temperature, with a
first-order reduction on both `u` and `T`.

```julia
using Tarang

Lx, Lz = 4.0, 1.0
Nx, Nz = 32, 16
Ra, Pr = 2e4, 1.0

coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
x_basis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, Lx), dealias=3/2)
z_basis = ChebyshevT(coords["z"];  size=Nz, bounds=(0.0, Lz), dealias=3/2)
dom = Domain(dist, (x_basis, z_basis))

p = ScalarField(dom, "p")
T = ScalarField(dom, "T")
u = VectorField(dom, "u")

tau_p  = ScalarField(dist, "tau_p",  (), Float64)
tau_T1 = ScalarField(dist, "tau_T1", (x_basis,), Float64)
tau_T2 = ScalarField(dist, "tau_T2", (x_basis,), Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (x_basis,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (x_basis,), Float64)

# First-order substitutions (lift basis order 1)
ex, ez     = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(z_basis, 1)
τ_lift(A)  = lift(A, lift_basis, -1)
grad_u = grad(u) + ez * τ_lift(tau_u1)
grad_T = grad(T) + ez * τ_lift(tau_T1)

problem = InitialValueProblem([p, T, u, tau_p, tau_T1, tau_T2, tau_u1, tau_u2])
add_parameters!(problem, nu=Pr, buoy=Ra*Pr, ez=ez,
                grad_u=grad_u, grad_T=grad_T, τ_lift=τ_lift)

add_equation!(problem, "trace(grad_u) + tau_p = 0")
add_equation!(problem, "∂t(T) - div(grad_T) + τ_lift(tau_T2) = -u⋅∇(T)")
add_equation!(problem, "∂t(u) - nu*div(grad_u) + ∇(p) - buoy*T*ez + τ_lift(tau_u2) = -u⋅∇(u)")

# Boundary conditions (vector notation for velocity)
add_bc!(problem, "u(z=0) = 0")   # No-slip bottom
add_bc!(problem, "u(z=1) = 0")   # No-slip top
add_bc!(problem, "T(z=0) = 1")   # Hot bottom
add_bc!(problem, "T(z=1) = 0")   # Cold top
add_bc!(problem, "integ(p) = 0") # Pressure gauge

solver = InitialValueSolver(problem, RK222(); dt=1e-4)

# Conduction profile + damped noise
x, z = local_grids(dist, x_basis, z_basis)
fill_random!(T, "g"; seed=42, distribution="normal", scale=1e-3)
get_grid_data(T) .*= z' .* (Lz .- z')
get_grid_data(T) .+= 1.0 .- z' ./ Lz
ensure_layout!(T, :c)

run!(solver; stop_iteration=20, progress=false)
```

After 20 steps the buoyancy is driving a weak vertical flow
(`max|u_z| = 7.6e-3`), and the wall temperatures hold to machine precision:
`max|T(z=0) - 1| = 0.0`, `max|T(z=Lz)| = 1.6e-17`.

!!! note "Serial layout"
    This example places Chebyshev last. A multi-rank CPU grid splits the trailing
    axis, but the Chebyshev transform requires it to stay local. See
    [Running with MPI](../getting_started/running_with_mpi.md) for a compatible layout.

## Time- and Space-Dependent Boundary Conditions

Steady linear and nonlinear BVPs evaluate wall data at construction, using
`t = 0`. IVPs also refresh moving values during stepping. Coordinate labels
and `t` are available in boundary strings.

The normal coordinate is evaluated at the wall: `T(z=3) = z*sin(x)` means
`3*sin(x)` on that boundary. Tangential coordinates retain their grid values.

### Time-dependent BC (scalar)

```julia
add_bc!(problem, "T(z=0) = 1.0 + 0.1 * cos(2*pi*t)")
```

RK stages evaluate moving data at `t + c[i]·dt`. Check temporal convergence
for your PDE, including the interior solution.

Measured on a 2D diffusion problem after 100 steps to `t = 0.1`, the enforced
wall value tracks `1 + 0.1·cos(2πt)` to `2.2e-16`.

### Space-dependent BC (1D variation in 2D problem)

```julia
add_bc!(problem, "T(z=0) = 1.0 + 0.1 * sin(2*pi*x/4.0)")
add_bc!(problem, "T(z=1) = 0")
```

At setup, the solver transforms the global `x` profile and stores the
coefficient for each Fourier subproblem. The wall error here is `3.3e-15`.

### Space + time dependent BC

```julia
add_bc!(problem, "T(z=0) = 1.0 + 0.1 * sin(2*pi*x/4.0) * cos(2*pi*t)")
```

The solver projects the wall profile at each stage time. At `t = 0.1` the
maximum wall error in this example is `2.0e-15`.

### 3D problems: both periodic axes

A wall profile may depend on either or both periodic coordinates. A function
of `x` alone is uniform in `y`.

```julia
# 3D problem; this is constant in y by design
add_bc!(problem, "T(z=0) = sin(2*pi*x/4.0)")
```

Only the zero `y` mode contributes for an `x`-only profile. For a two-axis
profile, each `(kx, ky)` subproblem takes its coefficient from the transformed
`(Nx, Ny)` array. Choose one condition per wall.

```julia
# varies along y only
add_bc!(problem, "T(z=0) = cos(2*pi*y/2.0)")

# varies along both axes (use ONE of these, not both)
# add_bc!(problem, "T(z=0) = sin(2*pi*x/4.0) * cos(2*pi*y/2.0)")
```

Box lengths can also be registered parameters. For example,
`add_parameters!(problem, Ly=2.0)` makes `"T(z=0) = cos(2*pi*y/Ly)"`
available to the boundary evaluator.

### Constants and parameters in BC expressions

Both constant and space/time-dependent BC expressions can use names registered
with `add_parameters!`. The current time and boundary coordinates take precedence
over parameter names that collide with them. Julia variables outside the problem
namespace must be registered or interpolated into the string.

| right-hand side | how it is read | works? |
|---|---|---|
| `"T(z=0) = 1"` | bare literal | ✅ |
| `"T(z=0) = Tbot"`, with `add_parameters!(problem, Tbot=3.0)` | bare parameter name | ✅ |
| `"T(z=0) = 10*25"`, `"= h*T_amb"`, `"= 1/Re"` | compound constant, folded | ✅ |
| `"T(z=0) = Tbot"`, with `Tbot` an unregistered Julia global | unknown name | ❌ warns, enforced as **zero** |
| `"T(z=0) = 1.0 + 0.1*sin(2*pi*x/4.0)"` | coordinate/time expression, numeric literals | ✅ |
| `"T(z=0) = 1.0 + amplitude*sin(2*pi*x/Lx)"`, with registered `amplitude` and `Lx` | coordinate expression naming parameters | ✅ |

Constant Robin coefficients and RHS values may use parameters:

```julia
add_parameters!(problem, h=10.0, k=1.0, T_amb=25.0)
add_bc!(problem, "h*T(z=1) + k*∂z(T)(z=1) = h*T_amb")
```

Spatial and moving boundary values use the same registered parameters:

```julia
add_parameters!(problem, Lx=4.0, amplitude=0.1, omega=2.0)
add_bc!(problem, "T(z=0) = 1.0 + amplitude*sin(2*pi*x/Lx)*cos(omega*t)")
```

Treat an unsupported-RHS warning as a failed boundary specification. The
solver substitutes zero for the requested value.

### Common pitfalls

- Match coordinate names to the basis labels and use `t` for time.
- Supported functions include `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `abs`, `sign`, `floor`, `ceil`, `round`, `rem`, `min`, `max`, and hyperbolic functions. Compute other values in Julia and register them as parameters.
- Use `add_bc!` so the boundary manager refreshes spatial and moving data.

## Validation

### Checking BC Satisfaction

```julia
# After solving, verify BCs are satisfied
function check_dirichlet_bc(field, coord, location, expected_value; tol=1e-10)
    ensure_layout!(field, :g)
    data = get_grid_data(field)

    # Get boundary values
    if coord == "z" && location == :left
        bc_values = data[:, 1]
    elseif coord == "z" && location == :right
        bc_values = data[:, end]
    end

    error = maximum(abs.(bc_values .- expected_value))
    @assert error < tol "BC error: $error"

    return error
end

# Usage
check_dirichlet_bc(T, "z", :left, 1.0)
check_dirichlet_bc(T, "z", :right, 0.0)
```

Run against the Rayleigh-Bénard solver above, this returns `0.0` at the hot wall
and `1.6e-17` at the cold wall.

## Troubleshooting

### Missing or Unused Tau Fields

A missing or unused tau can produce a count or shape error.

| mistake | what you actually see (in the `LinearBoundaryValueProblem`s above) |
|---|---|
| BCs but no tau fields and no lift terms | `DimensionMismatch` during matrix construction (the BC rows have no tau columns to land in, so the system is not square) |
| a tau field declared but never lifted | `ArgumentError: Problem validation failed: Number of equations (3) is less than number of variables (4)` |
| a BC forgotten | `ArgumentError: Problem validation failed: Number of equations (2) is less than number of variables (3)` |

In an IVP the count error reads `Number of equations (n) does not match number of variables (m)`.

Include every tau in the state and give it an independent column. Boundary
taus enter through lifts and the pressure-gauge tau enters continuity directly.

```julia
# Wrong: no tau fields, no lift terms — the BCs have nothing to act through
#     problem = LinearBoundaryValueProblem([u])
#     add_equation!(problem, "Δ(u) = -2")
#     add_bc!(problem, "u(z=0) = 0")

# Correct: create tau fields, register lifted tau parameters, add them to the equation
u = ScalarField(dom, "u")
tau_u1 = ScalarField(dist, "tau_u1", (x_basis,), Float64)
tau_u2 = ScalarField(dist, "tau_u2", (x_basis,), Float64)

problem = LinearBoundaryValueProblem([u, tau_u1, tau_u2])
lb2 = derivative_basis(z_basis, 2)
add_parameters!(problem; l1=lift(tau_u1, lb2, -1), l2=lift(tau_u2, lb2, -2))
add_equation!(problem, "Δ(u) + l1 + l2 = -2")
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=1) = 0")

solver = BoundaryValueSolver(problem)
solve!(solver)
```

### Over-Specified System

Match the number of independent wall constraints to the differential order.

### Under-Specified System

**Error** (in an `LinearBoundaryValueProblem`): `ArgumentError: Problem validation failed: Number of equations (4) is less than number of variables (5)`

Count bulk equations and wall constraints. Check for missing constraints and
unused tau columns.

### Tau Field Dimension Mismatch

Keep only the tangential bases on a boundary tau.

```julia
# For a 2D problem with x-basis (periodic) and z-basis (non-periodic):
# Boundaries are at constant z, so tau fields live on x-basis only
tau_u = ScalarField(dist, "tau_u", (x_basis,), Float64)  # Correct: 1D on x

# NOT:
tau_u = ScalarField(dist, "tau_u", (x_basis, z_basis), Float64)  # Wrong: 2D
```

## See Also

- [Tau Method (Advanced)](../pages/tau_method.md): Mathematical details
- [Problems API](../api/problems.md): Problem definition
- [Bases API](../api/bases.md): Spectral basis selection
- [2D Rayleigh-Bénard Tutorial](ivp_2d_rbc.md): Complete example with BCs

# Problems

Choose a problem from the solution you need, then register its equations and constraints.

## Problem Types

| Result | Problem guide | Solver |
|:---|:---|:---|
| Time evolution | [`InitialValueProblem`](../problems/initial_value.md) | `InitialValueSolver` with a timestepper |
| Steady linear solution | [`LinearBoundaryValueProblem`](../problems/linear_boundary_value.md) | `BoundaryValueSolver` |
| Nonlinear steady state from an initial guess | [`NonlinearBoundaryValueProblem`](../problems/nonlinear_boundary_value.md) | `BoundaryValueSolver` with Newton iteration |
| Growth rates and modes | [`EigenvalueProblem`](../problems/eigenvalue.md) | `EigenvalueSolver` |

Each guide lists backend support and checks the result against a known solution.

## Adding Equations

### Equation Syntax

Write equations as `"LHS = RHS"`. For an IMEX IVP, place implicit linear terms
on the left and explicit terms on the right. A nonlinear BVP linearizes the
residual during Newton iteration.

```julia
# scalar advection-diffusion: diffusion implicit, advection explicit
add_equation!(problem, "∂t(s) - nu*Δ(s) = -u⋅∇(s)")

# any number of linear terms may share the LHS
add_equation!(problem, "∂t(s) - nu*Δ(s) + ∂x(s) = -u⋅∇(s)")
```

### Equation Sizing

The expression's output type determines the number of matrix rows. Equations
can appear in any order.

```julia
# q, ψ: ScalarFields;  u: VectorField;  tau_ψ = ScalarField(dist, "tau_ψ", (), Float64)
problem = InitialValueProblem([q, ψ, u, tau_ψ])
add_parameters!(problem, nu=1e-6)

# Any order is fine:
add_equation!(problem, "Δ(ψ) + tau_ψ - q = 0")           # scalar → D rows
add_equation!(problem, "u - skew(grad(ψ)) = 0")           # vector → 2D rows
add_equation!(problem, "∂t(q) + nu*Δ⁴(q) = -u⋅∇(q)")     # scalar → D rows
add_bc!(problem, "integ(ψ) = 0")                           # constraint → 1 row
```

### Supported Operations

- Derivatives: `∂x`, `∂y`, `∂z`, `∂t` (or `dt`), `Δ` (or `lap`), `∇`, `div`, `curl`,
  `Δ⁴` (hyperdiffusion), and the advection shorthand `u⋅∇(f)`
- Tensor/algebraic: `trace`, `skew`, `grad`, `lift`, `integ`
- Arithmetic: `+`, `-`, `*`, `/`, `^`
- Functions: `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `abs`, `tanh`
- Parameters: any name registered with `add_parameters!` (i.e. present in
  `problem.namespace`) — a bare Julia global is *not* visible to an equation string

### Parameters

Register constants, fields, and substitutions with `add_parameters!` before
using them in an equation string. Names resolve against `problem.namespace`.

```julia
add_parameters!(problem; nu=0.01, Ra=1e6, Pr=1.0)   # preferred
problem.namespace["nu"] = 0.01                       # equivalent, direct dict access

add_equation!(problem, "∂t(u) - nu*Δ(u) = 0")
```

Keep parameter-times-field terms on the LHS: a linear term on the RHS (`= Ra*Pr*w`)
breaks the IMEX splitting, and `add_equation!` warns about it.

## First-Order Formulation

For problems involving Chebyshev bases, Tarang supports a first-order reduction (tau method) that replaces `Δ(f)` with `div(grad_f)` where `grad_f` includes a tau-lifting term. This ensures correct boundary condition enforcement.

```julia
# Derivative basis and lift closure
ex, ez     = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(zbasis, 1)
τ_lift(A)  = lift(A, lift_basis, -1)

# First-order gradient substitutions
grad_u = grad(u) + ez * τ_lift(tau_u1)
grad_b = grad(b) + ez * τ_lift(tau_b1)

# The substitutions are Julia objects, so they must be registered before the equation
# strings can name them
add_parameters!(problem, kappa=0.1, grad_u=grad_u, grad_b=grad_b, τ_lift=τ_lift)

# Equations use div(grad_f) instead of Δ(f)
add_equation!(problem, "trace(grad_u) + tau_p = 0")
add_equation!(problem, "∂t(b) - kappa*div(grad_b) + τ_lift(tau_b2) = -u⋅∇(b)")
```

Count scalar tau unknowns and independent constraints, including vector
components and gauges. The solve determines all tau values jointly.

The parser expands `u⋅∇(f)` componentwise for scalar or vector `f`.

## Boundary Conditions

Use `add_bc!` to register each constraint and refresh moving or spatial wall
data. The parser recognizes `field(coord=value)`. Supply boundary values as
literals, interpolated values, or registered parameters. An unknown value
can be enforced as zero after a warning. [Tau method](tau_method.md)

### Dirichlet (Value)

```julia
# field = value at location
add_bc!(problem, "T(z=0) = 1")   # T = 1 at z = 0
add_bc!(problem, "T(z=1) = 0")   # T = 0 at z = 1
```

### Neumann (Derivative)

```julia
# ∂field/∂z = value at location
add_bc!(problem, "∂z(T)(z=0) = 1")   # ∂T/∂z = 1 at z = 0
```

### Robin (Mixed)

```julia
# α*T + β*∂T/∂n = γ
add_bc!(problem, "1.0*T(z=0) + 1.0*∂z(T)(z=0) = 0")

# The same condition as a structured object: robin_bc(field, coord, position, α, β, γ)
add_bc!(problem, robin_bc("T", "z", 0.0, 1.0, 1.0, 0.0))
```

### No-Slip and Stress-Free Walls

```julia
add_bc!(problem, "u(z=0) = 0")       # no-slip:     u = 0 at a solid wall
add_bc!(problem, "∂z(u)(z=1) = 0")   # stress-free: ∂u/∂z = 0 at a free surface
```

### Named Helpers

The common physical conditions have wrappers that build the same BCs:

```julia
no_slip!(problem, "u", "z", 0.0)            # u = 0        at z = 0
free_slip!(problem, "u", "z", 1.0)          # ∂u/∂z = 0    at z = 1
fixed_value!(problem, "T", "z", 0.0, 1.0)   # T = 1        at z = 0
insulating!(problem, "T", "z", 1.0)         # ∂T/∂z = 0    at z = 1
```

### Gauge Constraints

Fix the constant in pressure with a gauge condition and a matching tau unknown.

```julia
add_bc!(problem, "integ(p) = 0")
```

## Problem Validation

Solver construction calls `validate_problem`. It returns `true` on success
and raises `ArgumentError` with the detected issues otherwise.

```julia
validate_problem(problem)   # true, or throws ArgumentError
```

Counting bulk equations and BCs, IVPs and EVPs require exactly as many
equations as variables. BVP validation checks a lower bound.

## Common Problem Patterns

The wall-bounded examples use Fourier in `x` and Chebyshev in `z`.

### Heat Equation

Two Dirichlet walls, so two tau variables lifted into the diffusion term. Lifting into a
second-order operator (`Δ`) uses `derivative_basis(zb, 2)` at lift orders `-1` and `-2`.

```julia
coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xb = RealFourier(coords["x"]; size=8,  bounds=(0.0, 2π))
zb = ChebyshevT(coords["z"];  size=16, bounds=(0.0, 1.0))
dom = Domain(dist, (xb, zb))

T    = ScalarField(dom, "T")
tau1 = ScalarField(dist, "tau1", (xb,), Float64)   # one tau per BC
tau2 = ScalarField(dist, "tau2", (xb,), Float64)
lb2  = derivative_basis(zb, 2)

problem = InitialValueProblem([T, tau1, tau2])
add_parameters!(problem; kappa=0.01, l1=lift(tau1, lb2, -1), l2=lift(tau2, lb2, -2))
add_equation!(problem, "∂t(T) - kappa*Δ(T) + l1 + l2 = 0")
add_bc!(problem, "T(z=0) = 1")   # hot bottom
add_bc!(problem, "T(z=1) = 0")   # cold top

solver = InitialValueSolver(problem, RK222(); dt=1e-3)
set!(T, 0.0)
run!(solver; stop_iteration=10, progress=false)
```

### Incompressible Navier-Stokes

Lift `tau_u1` into the velocity gradient and `tau_u2` into momentum.
`tau_p` pairs with the pressure gauge `integ(p) = 0`.

```julia
coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xb = RealFourier(coords["x"]; size=16, bounds=(0.0, 4.0), dealias=3/2)
zb = ChebyshevT(coords["z"];  size=12, bounds=(0.0, 1.0), dealias=3/2)
dom = Domain(dist, (xb, zb))

p = ScalarField(dom, "p")
u = VectorField(dom, "u")
tau_p  = ScalarField(dist, "tau_p", (), Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (xb,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (xb,), Float64)

ex, ez     = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(zb, 1)
τ_lift(A)  = lift(A, lift_basis, -1)
grad_u     = grad(u) + ez * τ_lift(tau_u1)

problem = InitialValueProblem([p, u, tau_p, tau_u1, tau_u2])
add_parameters!(problem, nu=0.01, grad_u=grad_u, τ_lift=τ_lift)
add_equation!(problem, "trace(grad_u) + tau_p = 0")                                 # continuity
add_equation!(problem, "∂t(u) - nu*div(grad_u) + ∇(p) + τ_lift(tau_u2) = -u⋅∇(u)")  # momentum
add_bc!(problem, "u(z=0) = 0")     # no-slip walls
add_bc!(problem, "u(z=1) = 0")
add_bc!(problem, "integ(p) = 0")   # pressure gauge

solver = InitialValueSolver(problem, RK222(); dt=1e-4)
```

### Rayleigh-Bénard

Navier-Stokes plus a buoyant temperature field: two more tau variables (`tau_T1`,
`tau_T2`) for the two temperature walls.

```julia
Rayleigh, Prandtl = 2e4, 1.0

# coords / dist / xb / zb / dom / p / u / tau_p / tau_u1 / tau_u2 / ez / τ_lift / grad_u
# exactly as in the Navier-Stokes pattern above
T      = ScalarField(dom, "T")
tau_T1 = ScalarField(dist, "tau_T1", (xb,), Float64)
tau_T2 = ScalarField(dist, "tau_T2", (xb,), Float64)
grad_T = grad(T) + ez * τ_lift(tau_T1)

problem = InitialValueProblem([p, T, u, tau_p, tau_T1, tau_T2, tau_u1, tau_u2])
add_parameters!(problem, nu=Prandtl, buoy=Rayleigh*Prandtl, ez=ez,
                grad_u=grad_u, grad_T=grad_T, τ_lift=τ_lift)
add_equation!(problem, "trace(grad_u) + tau_p = 0")
add_equation!(problem, "∂t(T) - div(grad_T) + τ_lift(tau_T2) = -u⋅∇(T)")
add_equation!(problem, "∂t(u) - nu*div(grad_u) + ∇(p) - buoy*T*ez + τ_lift(tau_u2) = -u⋅∇(u)")
add_bc!(problem, "T(z=0) = 1")   # hot bottom
add_bc!(problem, "T(z=1) = 0")   # cold top
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=1) = 0")
add_bc!(problem, "integ(p) = 0")

solver = InitialValueSolver(problem, RK222(); dt=1e-4)
```

!!! note "Distributed channels"
    The two examples above use a serial grid. A distributed 2-D channel requires
    the Chebyshev axis first. The default MPI RHS compiler rejects explicit
    wall-normal derivatives at solver construction. See [compiled RHS](@ref rhs-compilation)
    for supported CPU/MPI evaluations and [Parallelism](parallelism.md) for grid layouts.

### Poisson Equation (BVP)

For a 1D Chebyshev Poisson solve, drop the Fourier axis and use `()` for both tau fields.

```julia
coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xb = RealFourier(coords["x"]; size=4,  bounds=(0.0, 2π))
zb = ChebyshevT(coords["z"];  size=16, bounds=(0.0, 1.0))
dom = Domain(dist, (xb, zb))

u    = ScalarField(dom, "u")
tau1 = ScalarField(dist, "tau1", (xb,), Float64)
tau2 = ScalarField(dist, "tau2", (xb,), Float64)
lb2  = derivative_basis(zb, 2)

problem = LinearBoundaryValueProblem([u, tau1, tau2])
add_parameters!(problem; l1=lift(tau1, lb2, -1), l2=lift(tau2, lb2, -2))
add_equation!(problem, "Δ(u) + l1 + l2 = -2")
add_bc!(problem, "u(z=0)   = 0")
add_bc!(problem, "u(z=1.0) = 0")

solver = BoundaryValueSolver(problem); solve!(solver); ensure_layout!(u, :g)
```

## See Also

- [Solvers](solvers.md): Solving problems
- [Boundary Conditions Tutorial](../tutorials/boundary_conditions.md): Detailed BC guide
- [API: Problems](../api/problems.md): Complete reference

# Solvers

[Choose a problem](problems.md#Problem-Types) first, then configure its solver.

## InitialValueSolver

Advance an `InitialValueProblem` with a timestepper.

```julia
using Tarang

coords = CartesianCoordinates("x", "y")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=16, bounds=(0.0, 2π))
ybasis = RealFourier(coords["y"]; size=16, bounds=(0.0, 2π))
domain = Domain(dist, (xbasis, ybasis))

u = ScalarField(domain, "u")
problem = InitialValueProblem([u])
add_parameters!(problem, nu=0.1)
add_equation!(problem, "∂t(u) - nu*lap(u) = 0")
set!(u, (x, y) -> sin(x) * cos(y))

# Create solver
solver = InitialValueSolver(problem, RK222(); dt=0.001)

# Time stepping
t_end = 0.01
while solver.sim_time < t_end
    step!(solver)
end
```

### Properties

```julia
solver.problem         # InitialValueProblem
solver.timestepper     # Time integration scheme
solver.dt              # Current timestep
solver.sim_time        # Current simulation time
solver.iteration       # Iteration count
solver.state           # Current solution as scalar components
solver.execution_plan  # Architecture, distribution, bases, and assembly decisions
solver.rhs_plan        # Lazy RHS plan, or nothing when unavailable
```

### Methods

```julia
# Advance one step
step!(solver)           # Use solver.dt
step!(solver, 5e-4)     # Step with the given dt, and adopt it as solver.dt

# Check stopping conditions
proceed(solver)         # Returns true if should continue

# Run the whole loop (handles stopping, CFL, outputs, callbacks)
run!(solver; stop_iteration=100, progress=false)

# Print a tree-style summary of the solver configuration
diagnose(solver)
```

The initial and subsequent timesteps must be finite and positive. `step!` also
requires `sim_time + dt` to be finite and strictly later than `sim_time` in
Float64. It checks this before updating boundary conditions, forcing, or history.

### Solver setup and time stepping

`InitialValueSolver` parses the equations, prepares the linear solves
required by the backend, and initializes boundary data at `t = 0`.
Inspect `solver.execution_plan` to see which matrices were assembled.
See [Compiled RHS](@ref rhs-compilation) for explicit terms and fallback settings.

Each step refreshes time-dependent boundary data. After a successful step,
the solver updates the solution fields, clock, and temporal filters.
`step!` then checks scheduled checkpoints. With `run!`, output handlers
and callbacks run before that check.

## BoundaryValueSolver

`BoundaryValueSolver` solves linear systems directly and nonlinear systems by Newton iteration.

### Linear (LinearBoundaryValueProblem)

Manufactured Poisson problem `Δu = -2` on `z ∈ [0, 1]` with `u(0) = u(1) = 0`,
whose exact solution is `u(z) = z(1-z)`:

```julia
using Tarang

coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=4,  bounds=(0.0, 2π))
zbasis = ChebyshevT(coords["z"];  size=16, bounds=(0.0, 1.0))
domain = Domain(dist, (xbasis, zbasis))

u    = ScalarField(domain, "u")
tau1 = ScalarField(dist, "tau1", (xbasis,), Float64)
tau2 = ScalarField(dist, "tau2", (xbasis,), Float64)
lb   = derivative_basis(zbasis, 2)

problem = LinearBoundaryValueProblem([u, tau1, tau2])
add_parameters!(problem; Lz=1.0, l1=lift(tau1, lb, -1), l2=lift(tau2, lb, -2))
add_equation!(problem, "Δ(u) + l1 + l2 = -2")
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=Lz) = 0")

# Create solver and solve
solver = BoundaryValueSolver(problem)
solve!(solver)

# Solution is in the field variables
ensure_layout!(u, :g)
get_grid_data(u)          # matches z(1-z) to 1.4e-16
```

### Nonlinear (NonlinearBoundaryValueProblem)

Place nonlinear terms on the right. The per-mode Newton solve rebuilds the
Fréchet Jacobian at the current state.

```julia
# Δu + lift(τ) = u² + g   with   g = -2 - (z(1-z))²
# chosen so the equation reduces to Δu = -2 and the exact solution is again z(1-z).
g = ScalarField(domain, "g")
ensure_layout!(g, :g)
zg = Tarang.create_meshgrid(domain; on_device=false)["z"]
get_grid_data(g) .= -2 .- (zg .* (1 .- zg)) .^ 2

problem = NonlinearBoundaryValueProblem([u, tau1, tau2])
add_parameters!(problem; Lz=1.0, l1=lift(tau1, lb, -1), l2=lift(tau2, lb, -2), g=g)
add_equation!(problem, "Δ(u) + l1 + l2 = u*u + g")
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=Lz) = 0")

ensure_layout!(u, :g)
get_grid_data(u) .= 0.0   # Newton initial guess

solver = BoundaryValueSolver(problem; tolerance=1e-10, max_iterations=50)
solve!(solver)            # Newton; returns the solver, warns if it does not converge
```

Set `tolerance` (default `1e-10`) and `max_iterations` (default `100`) at
construction or on the solver. `solve!` updates the fields and returns the
solver. The per-mode Newton path warns with the final residual if it reaches
the iteration limit.

```
┌ Warning: NonlinearBoundaryValueProblem per-mode Newton did not reach tolerance 1.0e-10 in 100 iters (final |F|=…)
```

## EigenvalueSolver

Keep `dt(u)` in the linearized equation. It supplies the mass matrix for the
growth rate `σ` in `σ M u + L u = 0`.

```julia
using Tarang

coords = CartesianCoordinates("z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
zbasis = ChebyshevT(coords["z"]; size=24, bounds=(0.0, 1.0))
domain = Domain(dist, (zbasis,))

u    = ScalarField(domain, "u")
tau1 = ScalarField(dist, "tau1", (), Float64)
tau2 = ScalarField(dist, "tau2", (), Float64)
lb   = derivative_basis(zbasis, 2)

problem = EigenvalueProblem([u, tau1, tau2]; eigenvalue=:σ)
add_parameters!(problem; Lz=1.0, l1=lift(tau1, lb, -1), l2=lift(tau2, lb, -2))
add_equation!(problem, "dt(u) - Δ(u) - l1 - l2 = 0")
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=Lz) = 0")

# Create solver
solver = EigenvalueSolver(problem;
    nev=4,        # Number of eigenvalues
    which="SM"    # Smallest magnitude
)

# Solve
eigenvalues, eigenvectors = solve!(solver)
# eigenvalues ≈ [-9.8696, -39.4784, -88.8264, -157.9137] = -(nπ)², the Dirichlet Laplacian
```

`nev`, `which` and `target` may be given to the constructor or overridden at solve time
(`solve!(solver; nev=8, which="LR")`); the values used are stored back on the solver.
Passing `target=0.0+0.0im` selects the `nev` eigenvalues closest to the target instead of
using `which`.

Eigenvectors come back only when the problem has exactly one active subproblem — as above,
where there is no separable Fourier axis. A Fourier axis makes every mode its own
subproblem, and `solve!` then returns the eigenvalues pooled over all modes together with
an empty `0×0` eigenvector matrix.

### Which Eigenvalues

- `"LM"`: Largest magnitude (default)
- `"SM"`: Smallest magnitude
- `"LR"`: Largest real part (most unstable)
- `"SR"`: Smallest real part
- `"LI"`: Largest imaginary part
- `"SI"`: Smallest imaginary part

## Time Steppers

### IMEX Runge-Kutta

```julia
RK111()  # 1st order, explicit first stage and 1 implicit solve
RK222()  # 2nd order, 3 stages: explicit first stage + 2 implicit stages (recommended)
RK443()  # 3rd order, explicit first stage and 4 implicit solves
RKSMR()  # SMR: explicit 3rd order, implicit 2nd order
```

### IMEX Multistep Methods

For problems with stiff linear terms:

```julia
CNAB1()  # Crank-Nicolson Adams-Bashforth, 1st order
CNAB2()  # Crank-Nicolson Adams-Bashforth, 2nd order

SBDF1()  # Semi-implicit BDF, 1st order
SBDF2()  # Semi-implicit BDF, 2nd order
SBDF3()  # Semi-implicit BDF, 3rd order
SBDF4()  # Semi-implicit BDF, 4th order
```

Exponential methods are also public:

```julia
ETD_RK222()
ETD_CNAB2()
ETD_SBDF2()
```

`RK222()`, `RK443()`, `SBDF2()`, `RK111()`, `RKSMR()`, and `RKGFY()` choose their
internal diagonal implementation on GPU Fourier problems; no device-specific
timestepper name is needed.

Serial CPU ETD uses global matrix φ-functions. On a distributed CPU Fourier grid,
`ETD_RK222` applies its two-stage update per mode. `ETD_CNAB2` and `ETD_SBDF2`
use that update for startup and then use variable-step exponential Adams–Bashforth. An attached
`SpectralLinearOperator` (`set_spectral_linear_operator!`) is applied only by
those six diagonal-capable schemes on all-Fourier problems; every other scheme
refuses it with an `ArgumentError` rather than ignoring it.

### Choosing a Timestepper

| Problem Type | Recommended |
|--------------|-------------|
| General purpose | RK222, RK443 |
| Classic incompressible DNS | RKSMR |
| Stiff linear term | CNAB2, SBDF2 |
| Smooth high-order integration | RK443, SBDF3, SBDF4 |
| Affordable global matrix exponential | ETD_RK222, ETD_CNAB2, ETD_SBDF2 |
| Pure-Fourier diagonal linear term | RK222, RK443, SBDF2 |

## Adaptive Time Stepping

### CFL Condition

Construct `CFL` from the solver and register an advecting `VectorField`.

```julia
using Tarang

coords = CartesianCoordinates("x", "y")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=16, bounds=(0.0, 2π), dealias=3/2)
ybasis = RealFourier(coords["y"]; size=16, bounds=(0.0, 2π), dealias=3/2)
domain = Domain(dist, (xbasis, ybasis))

s = ScalarField(domain, "s")
u = VectorField(domain, "u")

problem = InitialValueProblem([s, u])
add_parameters!(problem, nu=0.05)
add_equation!(problem, "∂t(s) - nu*lap(s) = -u⋅∇(s)")
add_equation!(problem, "∂t(u) - nu*lap(u) = 0")
set!(s, (x, y) -> sin(x) * cos(y))
set!(u.components[1], (x, y) -> 0.5)

solver = InitialValueSolver(problem, RK222(); dt=1e-3)

# Create CFL controller from the SOLVER
cfl = CFL(solver;
    initial_dt=1e-3,  # Starting timestep
    cadence=5,        # Recompute dt every 5 iterations
    safety=0.4,       # Safety factor
    threshold=0.1,    # Only commit a dt change larger than 10% (avoids LU rebuilds)
    max_change=1.5,   # Max dt increase per update
    min_change=0.5,   # Max dt decrease per update
    max_dt=0.01       # Upper limit on dt
)

# Register velocity field (VectorField only)
add_velocity!(cfl, u)

# run! drives the controller
run!(solver; stop_iteration=10, cfl=cfl, progress=false)
solver.dt          # 0.01 — updated by the controller
```

In a custom loop, pass the computed step to `step!` or update `solver.dt`.

```julia
solver.stop_iteration = 20
while proceed(solver)
    solver.dt = compute_timestep(cfl)
    step!(solver)
end
```

### CFL Parameters

CFL keywords also become mutable controller fields.

| Parameter | Default | Typical Value | Description |
|-----------|---------|---------------|-------------|
| initial_dt | 0.01 | your starting dt | dt used before the first recomputation |
| cadence | 1 | 1-10 | Recompute dt every N iterations |
| safety | 0.4 | 0.3-0.5 | Lower = more stable |
| threshold | 0.1 | 0.0-0.2 | Relative change below which dt is kept (0 = commit every change) |
| max_change | 2.0 | 1.2-2.0 | Smooth dt increases |
| min_change | 0.5 | 0.5 | Prevent sudden drops |
| max_dt | Inf | your output cadence | Hard ceiling on dt |

`min_change` limits the ratio between successive steps. There is no absolute
minimum `dt`. The [first CFL calculation after a grid change](../api/analysis.md#compute_timestep)
uses the new grid spacing immediately and still respects `max_dt`.

### Diffusive Limit for Explicit Diffusion

!!! warning
    With only `add_velocity!` registered, `compute_timestep` returns an
    **advection-only** step, `dt = safety / max(Σᵢ |uᵢ|/Δxᵢ)`. Diffusion that the
    timestepper integrates *explicitly* is not accounted for at all.

The usual offender is an LES eddy viscosity νₑ. A spatially varying coefficient cannot go
down the implicit path, so it is stepped explicitly and carries its own parabolic limit.
Register it with `add_diffusivity!`:

```julia
cfl = CFL(solver; safety=0.4)
add_velocity!(cfl, u)

add_diffusivity!(cfl, nu)                             # constant, explicitly-treated ν
add_diffusivity!(cfl, get_eddy_viscosity(les_model))  # LES νₑ, refreshed in place
add_diffusivity!(cfl, nu_field)                       # a ScalarField
add_diffusivity!(cfl, nu_array; domain=other.domain)  # explicit grid for a bare array
```

| Argument | Meaning |
|----------|---------|
| `Real` | Constant diffusivity |
| `AbstractArray` | Per-point diffusivity; under MPI this rank's slab, reduced for you |
| `ScalarField` | Transformed to grid space on each evaluation |
| `domain=` | Domain supplying the bases and spacings (defaults to the field's, else the first velocity's, else the problem's) |

Each entry contributes the frequency

```
f_diff = (ν_max / 2) Σᵢ ρᵢ        ⟹        dt ≤ 1 / f_diff
```

where a Fourier axis uses `ρᵢ = max(abs2, wavenumbers(basisᵢ))` from the global
basis, including the Nyquist mode. The spectral Laplacian has extreme eigenvalue
`-ν Σᵢ ρᵢ`, so forward Euler requires `dt ≤ 2/(ν Σᵢ ρᵢ)`. On an even-sized isotropic
`d`-dimensional Fourier grid this is `dt ≤ 2 Δx²/(d ν π²)`; odd-sized grids use their
actual largest represented mode. Non-Fourier axes retain the conservative spacing
estimate `ρᵢ = 4/Δxᵢ²`, using the minimum near-wall spacing on Chebyshev axes.

The **sum** over axes handles anisotropic and mixed Fourier/Chebyshev domains.
The advective and diffusive limits are combined by taking the smaller step
(the larger frequency), and `safety` applies to both.

* **Opt-in.** A `CFL` with no registered diffusivity behaves exactly as before.
* **Register once.** Arrays and fields are held by reference, so a model that overwrites νₑ
  in place every step is picked up automatically.
* **One collective.** Diffusivities share the single batched `Allreduce(MAX)` with the
  velocities, so `ν_max` is the *global* maximum without adding communication.
* **Implicit diffusion needs no registration** — only what the timestepper treats explicitly.
* **Chebyshev axes matter most.** `grid_spacing` reports the *minimum* near-wall spacing,
  `Δz = L(1 − cos(π/(N−1)))/2`, which is far below `L/N`; the `Δz⁻²` there routinely
  dominates the step.

## Stopping Conditions

```julia
# Set stop conditions
solver.stop_sim_time = 10.0      # Stop at t=10
solver.stop_wall_time = 3600.0   # Stop after 1 hour
solver.stop_iteration = 10000    # Stop after 10000 steps

# Use proceed() to check
while proceed(solver)
    step!(solver)
end
```

`run!` sets the same three fields from its `stop_time`, `stop_wall_time` and
`stop_iteration` keywords, so `run!(solver; stop_time=10.0)` is equivalent to the loop
above.

## Complete Example

```julia
using Tarang

# Domain
coords = CartesianCoordinates("x", "y")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=32, bounds=(0.0, 2π), dealias=3/2)
ybasis = RealFourier(coords["y"]; size=32, bounds=(0.0, 2π), dealias=3/2)
domain = Domain(dist, (xbasis, ybasis))

# Fields and problem: a scalar advected by a fixed velocity, with diffusion
s = ScalarField(domain, "s")
u = VectorField(domain, "u")

problem = InitialValueProblem([s, u])
add_parameters!(problem, nu=0.01)
add_equation!(problem, "∂t(s) - nu*lap(s) = -u⋅∇(s)")
add_equation!(problem, "∂t(u) - nu*lap(u) = 0")

set!(s, (x, y) -> sin(x) * cos(y))
set!(u.components[1], (x, y) -> 1.0)

# Solver
solver = InitialValueSolver(problem, RK222(); dt=1e-3)

# CFL
cfl = CFL(solver; initial_dt=1e-3, cadence=10, safety=0.5, max_dt=0.01)
add_velocity!(cfl, u)

# Run: stopping, adaptive dt and logging in one call
run!(solver; stop_time=0.2, cfl=cfl,
     callbacks=[(20, sol -> println("t = $(sol.sim_time), dt = $(sol.dt)"))],
     progress=false)
```

The same script runs under MPI without modification — launch it with `mpiexecjl` and see
[Parallelism](parallelism.md).

## See Also

- [Problems](problems.md): Problem definition
- [Timesteppers](timesteppers.md): Time integration details
- [API: Solvers](../api/solvers.md): Complete reference

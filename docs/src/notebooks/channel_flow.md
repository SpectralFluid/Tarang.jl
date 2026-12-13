# Notebook: Channel Flow

Compute the velocity profile between two no-slip plates driven by a constant
pressure gradient. Compare the result with the parabolic Poiseuille solution.

The streamwise direction uses a Fourier basis and the wall-normal direction
uses a Chebyshev basis. Run this example in serial. Its Fourier-first grid
would split the Chebyshev axis across ranks under CPU MPI.
[Running with MPI](../getting_started/running_with_mpi.md)

## Setup

```julia
using Tarang
using Statistics   # for mean()
```

## Parameters

```julia
Re   = 100.0            # Reynolds number (centreline velocity, half-height)
Lx   = 4π               # Streamwise period
Lz   = 2.0              # Channel height
nu   = 1.0 / Re         # Kinematic viscosity
dpdx = -8 * nu / Lz^2   # Driving pressure gradient (chosen so that u_max = 1)
```

## Domain

```julia
Nx, Nz = 32, 24

coords  = CartesianCoordinates("x", "z")
dist    = Distributor(coords; dtype=Float64, device=CPU())
x_basis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, Lx), dealias=3/2)
z_basis = ChebyshevT(coords["z"]; size=Nz, bounds=(0.0, Lz), dealias=3/2)
domain  = Domain(dist, (x_basis, z_basis))
```

## Fields

The velocity is a `VectorField`; the pressure is a `ScalarField`. The tau fields carry
the boundary-condition unknowns: one tau per streamwise mode (hence the `(x_basis,)`
basis tuple), plus a scalar gauge unknown `tau_p` for the pressure.

```julia
p = ScalarField(domain, "p")
u = VectorField(domain, "u")

tau_p  = ScalarField(dist, "tau_p", (), Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (x_basis,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (x_basis,), Float64)
```

## Problem Definition

Lift the first velocity tau into the wall-normal gradient.

```julia
ex, ez     = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(z_basis, 1)
τ_lift(A)  = lift(A, lift_basis, -1)
grad_u     = grad(u) + ez * τ_lift(tau_u1)

problem = InitialValueProblem([p, u, tau_p, tau_u1, tau_u2])
add_parameters!(problem, nu=nu, dpdx=dpdx, ex=ex, ez=ez,
                grad_u=grad_u, τ_lift=τ_lift)

# Continuity (with pressure gauge)
add_equation!(problem, "trace(grad_u) + tau_p = 0")

# Momentum, driven by the imposed pressure gradient
add_equation!(problem,
    "∂t(u) - nu*div(grad_u) + ∇(p) + τ_lift(tau_u2) = -u⋅∇(u) - dpdx*ex")
```

Register coefficients and substitutions with `add_parameters!` before using
them in an equation string.

## Boundary Conditions

Use `add_bc!` for both no-slip walls and the pressure gauge. Interpolating
`$Lz` supplies the numeric upper-wall position.

```julia
# No-slip at both walls
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=$Lz) = 0")

# Pressure gauge (the pressure is only defined up to a constant)
add_bc!(problem, "integ(p) = 0")
```

## Analytical Solution

For laminar flow, the exact solution is parabolic:

```julia
poiseuille(z) = -dpdx / (2 * nu) * z * (Lz - z)

u_max = -dpdx * Lz^2 / (8 * nu)
println("Expected u_max = $u_max")     # 1.0
```

## Initial Conditions

`local_grids` returns this rank's coordinate vectors.

```julia
xg, zg = local_grids(dist, x_basis, z_basis)
ux = u.components[1]

fill_random!(ux, "g"; seed=42, distribution="normal", scale=1e-3)
get_grid_data(ux) .*= zg' .* (Lz .- zg')   # damp the perturbation at the walls
get_grid_data(ux) .+= poiseuille.(zg')     # laminar base flow
ensure_layout!(u, :c)
```

## Solver

Pass the solver to `CFL`, register velocity, and give the controller to `run!`.

```julia
solver = InitialValueSolver(problem, RK222(); dt=1e-3)

cfl = CFL(solver; initial_dt=1e-3, cadence=10, safety=0.4, max_dt=0.01)
add_velocity!(cfl, u)
```

## Simulation

Callbacks are `(interval, function)` tuples; the function receives the solver.

```julia
report = s -> begin
    ensure_layout!(u, :g)
    uc = mean(get_grid_data(ux)[:, Nz ÷ 2])
    println("t = $(round(s.sim_time, digits=4)), u_center = $(round(uc, digits=6))")
end

run!(solver; stop_iteration=50, cfl=cfl, callbacks=[(25, report)], progress=false)
```

Output of the run above:

```
t = 0.169, u_center = 0.995211
t = 0.419, u_center = 0.995268
```

## Results

### Velocity Profile

```julia
ensure_layout!(u, :g)

# Average over x
u_profile    = mean(get_grid_data(ux), dims=1)[:]
u_analytical = poiseuille.(zg)
```

### Error Analysis

```julia
error = maximum(abs.(u_profile .- u_analytical))
println("Maximum error: $error")     # 0.000124…
```

The residual is the wall-damped perturbation decaying back to the laminar state. Starting
from the exact Poiseuille profile with no perturbation, the same run reproduces it to
`5.6e-16`, and the no-slip conditions hold to `1e-16` — the discrete steady state is the
analytical one.

## Turbulent Channel (Higher Re)

At `Re = 5000`, use a finer grid (e.g. `256 × 128`) and a longer run. Average
statistics over the homogeneous `x` direction and time.

## Exercises

1. **Vary Reynolds number**: Compare Re = 100, 500, 1000
2. **Convergence study**: How does error scale with Nz?
3. **Add turbulence**: Re = 5000 with statistics
4. **Couette flow**: Moving top wall instead of pressure gradient

## References

- Pope, S.B. (2000). Turbulent Flows
- Kim, J., Moin, P., Moser, R. (1987). Turbulence statistics in channel flow

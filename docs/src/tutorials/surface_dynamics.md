# Surface and Boundary Dynamics

Use `BoundaryAdvectionDiffusion` for surface quasi-geostrophic (SQG) dynamics
or a tracer carried by a prescribed flow. For a worked turbulence simulation,
see [Decaying SQG turbulence](sqg_turbulence.md).

The dedicated `QGSystem` also couples surface buoyancy to interior potential
vorticity on a single CPU rank or GPU.

## The Advection-Diffusion Equation

The general equation solved on each boundary is:

```
∂c/∂t + u·∇c = D(c) + S
```

where:
- `c` is the scalar field (buoyancy, concentration, temperature)
- `u` is the advection velocity
- `D(c)` is the diffusion operator
- `S` is an optional source term

`bad_step!` advances every term explicitly.

## Velocity Sources

### Self-Derived Velocity (SQG-like)

Velocity computed from the boundary field itself through an inversion:

```
ψ = (-Δ)^α c      (fractional Laplacian inversion)
u = ∇⊥ψ           (perpendicular gradient for incompressibility)
```

For SQG, `α = -1/2`, giving `ψ = (-Δ)^(-1/2) θ`.

```julia
using Tarang

# SQG setup: velocity from buoyancy inversion
bad = boundary_advection_diffusion_setup(
    Lx=2π, Ly=2π,
    Nx=64, Ny=64,
    boundaries=[BoundarySpec("theta", :z, 0.0)],
    velocity_source=SelfDerivedVelocity(
        inversion_exponent=-0.5,  # SQG: ψ = (-Δ)^(-1/2) θ
        use_perp_grad=true        # u = ∇⊥ψ (incompressible)
    ),
    diffusion=DiffusionSpec(
        type=:fractional,
        coefficient=1e-4,
        exponent=0.5              # Physical SQG dissipation
    )
)
```

### Interior-Derived Velocity

`InteriorDerivedVelocity` with `interior_coupling` requires an interior
boundary-value solve. The generic setup omits its boundary conditions and
fails validation. Use `QGSystem` for coupled surface and interior dynamics.

### Prescribed Velocity (Passive Tracer)

Velocity set externally by the user each timestep:

```julia
# Passive tracer in prescribed flow
tracer = boundary_advection_diffusion_setup(
    Lx=2π, Ly=2π,
    Nx=64, Ny=64,
    boundaries=[BoundarySpec("concentration", :z, 0.0)],
    velocity_source=PrescribedVelocity(),
    diffusion=DiffusionSpec(type=:laplacian, coefficient=0.01)
)

# Set the velocity before each step. `local_grids` returns this rank's slice of each
# axis, so the same code is correct in serial and under MPI.
function set_velocity!(bad, t)
    x, y = local_grids(bad.dist, bad.bases...)
    u = bad.velocities["concentration"]
    ensure_layout!(u.components[1], :g)
    ensure_layout!(u.components[2], :g)
    get_grid_data(u.components[1]) .= -sin.(y') .* ones(length(x))
    get_grid_data(u.components[2]) .=  sin.(x)  .* ones(length(y))'
end

c = tracer.fields["concentration"]
ensure_layout!(c, :g)
x, y = local_grids(tracer.dist, tracer.bases...)
get_grid_data(c) .= exp.(-((x .- π).^2 .+ (y' .- π).^2))

for step in 1:10
    set_velocity!(tracer, tracer.time)
    bad_step!(tracer, 0.005)
end
```

After 10 steps this gives `bad_energy(tracer) = 0.0397`, `bad_max_velocity(tracer) = √2`
(the rotating flow above has `|u| ≤ √2`).

## Field access

A `BoundaryAdvectionDiffusion` exposes its state through plain dictionaries:

| accessor | contents |
|---|---|
| `bad.fields[name]` | the `ScalarField` `c` on boundary `name` |
| `bad.velocities[name]` | the `VectorField` `u` on boundary `name` |
| `bad.dist`, `bad.bases`, `bad.coords` | distributor, `(x_basis, y_basis)`, coordinates |
| `bad.params` | `"Lx"`, `"Ly"`, `"κ"`, `"α"` |
| `bad.time`, `bad.iteration` | simulation time and step count |

Broadcast over the per-rank coordinate vectors from `local_grids(bad.dist, bad.bases...)`.

## Diffusion Types

### Standard Laplacian

```julia
DiffusionSpec(type=:laplacian, coefficient=0.01)
# Gives: κΔc
```

### Fractional Laplacian

```julia
DiffusionSpec(type=:fractional, coefficient=1e-4, exponent=0.5)
# Gives: -κ(-Δ)^α c
```

Common exponents:
- `α = 0.5`: Physical SQG dissipation
- `α = 1.0`: Standard Laplacian (equivalent to `:laplacian`)
- `α = 2.0`: Biharmonic (hyperviscosity)

### Hyperdiffusion

```julia
DiffusionSpec(type=:hyperdiffusion, coefficient=1e-8, exponent=2.0)
# Gives: -κ(-Δ)^n c (typically n=2 for biharmonic)
```

`:hyperdiffusion` and `:fractional` share the same implementation; the two names exist
only to document intent.

### No Diffusion

```julia
DiffusionSpec(type=:none)
# Inviscid dynamics
```

!!! note "`implicit=true` is applied explicitly"
    `DiffusionSpec` accepts an `implicit` flag, but this module has only explicit
    timesteppers. Setting `implicit=true` emits a warning and integrates the diffusion
    term explicitly anyway. Choose `dt` accordingly, or use the main solver framework
    (`InitialValueProblem` + `InitialValueSolver`) if you need a true implicit diffusion solve.

## Complete SQG Example

```julia
using Tarang

# Domain and resolution
Lx, Ly = 2π, 2π
Nx, Ny = 64, 64

# Create SQG system
sqg = boundary_advection_diffusion_setup(
    Lx=Lx, Ly=Ly,
    Nx=Nx, Ny=Ny,
    boundaries=[BoundarySpec("theta", :z, 0.0)],
    velocity_source=SelfDerivedVelocity(inversion_exponent=-0.5),
    diffusion=DiffusionSpec(type=:fractional, coefficient=1e-4, exponent=0.5)
)

# Initial condition: an elliptical vortex
θ = sqg.fields["theta"]
ensure_layout!(θ, :g)
x, y = local_grids(sqg.dist, sqg.bases...)
get_grid_data(θ) .= exp.(-((x .- π).^2 ./ 0.5 .+ (y' .- π).^2 ./ 0.3))

# Time stepping
dt = 0.001
nsteps = 200
output_interval = 100

for step in 1:nsteps
    bad_step!(sqg, dt; timestepper=:RK4)

    if step % output_interval == 0
        energy = bad_energy(sqg)
        max_vel = bad_max_velocity(sqg)
        println("Step $step: E = $energy, max|u| = $max_vel")
    end
end
```

Output:

```
Step 100: E = 0.015409487302486865, max|u| = 0.47549001329457397
Step 200: E = 0.015408863536076695, max|u| = 0.4755762567027247
```

## Multiple Boundaries

`bad_step!` advances one advection–diffusion equation per boundary.

```julia
two = boundary_advection_diffusion_setup(
    Lx=2π, Ly=2π,
    Nx=32, Ny=32,
    boundaries=[
        BoundarySpec("theta_bot", :z, 0.0),
        BoundarySpec("theta_top", :z, 1.0)
    ],
    velocity_source=SelfDerivedVelocity(inversion_exponent=-0.5),
    diffusion=DiffusionSpec(type=:fractional, coefficient=1e-4, exponent=0.5)
)

# Different initial condition on each surface
x, y = local_grids(two.dist, two.bases...)
for (name, amp) in (("theta_bot", 1.0), ("theta_top", 0.5))
    f = two.fields[name]
    ensure_layout!(f, :g)
    get_grid_data(f) .= amp .* exp.(-((x .- π).^2 .+ (y' .- π).^2) ./ 0.3)
end

for step in 1:50
    bad_step!(two, 0.001)
end

bad_energy(two)                      # 0.00746 — pooled over both surfaces
bad_enstrophy(two, "theta_bot")      # 0.0796 — one named surface at a time
bad_enstrophy(two, "theta_top")      # 0.0199
```

With `SelfDerivedVelocity` each surface inverts its own field and evolves
independently on the shared timestep.

`BoundarySpec` also takes a `field_name` keyword, which renames the underlying field
without changing the dictionary key: `BoundarySpec("theta_bot", :z, 0.0;
field_name="θ_bottom")` is still reached as `bad.fields["theta_bot"]`.

## Adding Source Terms

A source function receives the system and the boundary name, and returns an array shaped
like that rank's grid slab:

```julia
# Gaussian forcing centered at (π, π)
function my_forcing(bad, boundary_name)
    x, y = local_grids(bad.dist, bad.bases...)
    return 0.1 .* exp.(-((x .- π).^2 .+ (y' .- π).^2) ./ 0.5)
end

bad_add_source!(sqg, "theta", my_forcing)
```

The source is evaluated at each timestepper stage. Inside the callback,
`bad.time` gives the stage time and `bad.fields` holds all boundary fields at
that same stage. A source can therefore read a second surface to couple the two.
For a step of length `dt` starting at `t`, classical RK4 evaluates the source at
`t`, `t + dt/2`, `t + dt/2`, and `t + dt`.

## Available Timesteppers

| Method | Order | Description |
|--------|-------|-------------|
| `:Euler` | 1 | Forward Euler |
| `:RK2` | 2 | Midpoint method |
| `:RK4` | 4 | Classical Runge-Kutta |
| `:SSPRK3` | 3 | Strong Stability Preserving RK3 |

```julia
bad_step!(sqg, dt; timestepper=:SSPRK3)
```

`:RK4` is the default. Anything else throws `ArgumentError: Unknown timestepper`.

## Diagnostics

Call each diagnostic on every rank. The functions perform their own MPI
reductions and return global values.

```julia
rank = MPI.Comm_rank(MPI.COMM_WORLD)

# WRONG — rank 0 enters the Allreduce alone. The ranks desynchronize: the job either
# hangs forever, or aborts once another rank reaches a different collective
#   (Fatal error in internal_Allreduce: Message truncated).
if rank == 0
    println("E = ", bad_energy(sqg))
end

# RIGHT — all ranks compute, one rank prints
E = bad_energy(sqg)
rank == 0 && println("E = ", E)
```

### Energy

```julia
E = bad_energy(sqg)  # mean square of the boundary fields, averaged over all boundaries
```

### Enstrophy

```julia
Z = bad_enstrophy(sqg, "theta")  # mean squared gradient of one named field
```

### Maximum Velocity

```julia
umax = bad_max_velocity(sqg)
```

### CFL Timestep

```julia
dt_cfl = bad_cfl_dt(sqg; safety=0.5)   # safety * min(dx, dy) / max|u|
```

`bad_cfl_dt` returns `Inf` when the velocity is identically zero, so cap it before use.

## Adaptive Timestepping

```julia
dt_max = 0.01

for step in 1:nsteps
    # CFL-limited timestep, capped from above
    dt_next = min(bad_cfl_dt(sqg; safety=0.4), dt_max)

    bad_step!(sqg, dt_next)
end

sqg.time        # current simulation time
sqg.iteration   # number of completed steps
```

## MPI Parallelism

The SQG and prescribed-velocity paths use a 2D CPU slab decomposition under
MPI. The unit-factor mesh `(nprocs, 1)` normalizes to `(nprocs,)`. On four
ranks, `(2, 2)` would split both axes, so domain construction rejects it.

```julia
using Tarang
using MPI
MPI.Initialized() || MPI.Init()
np = MPI.Comm_size(MPI.COMM_WORLD)

sqg = boundary_advection_diffusion_setup(
    Lx=2π, Ly=2π,
    Nx=64, Ny=64,
    boundaries=[BoundarySpec("theta", :z, 0.0)],
    velocity_source=SelfDerivedVelocity(inversion_exponent=-0.5),
    diffusion=DiffusionSpec(type=:fractional, coefficient=1e-4, exponent=0.5),
    mesh=(np, 1)          # slab decomposition over `np` processes
)

θ = sqg.fields["theta"]
ensure_layout!(θ, :g)
x, y = local_grids(sqg.dist, sqg.bases...)   # this rank's slice of each axis
get_grid_data(θ) .= exp.(-((x .- π).^2 ./ 0.5 .+ (y' .- π).^2 ./ 0.3))

for step in 1:100
    bad_step!(sqg, 0.001; timestepper=:RK4)
end

# bad_energy / bad_max_velocity do the MPI reduction internally
println("E = ", bad_energy(sqg), "  max|u| = ", bad_max_velocity(sqg))
```

Run with:
```bash
mpiexecjl --project=. -n 4 julia my_sqg_simulation.jl
```

The energy is bit-identical at 1, 2 and 4 processes
(`E = 0.015409487302486865`), matching the serial run above.

## The dedicated `QGSystem`

`qg_invert!` solves the interior PV problem. Two horizontal tau fields impose
the surface Neumann rows, and `integ(ψ) = 0` with a scalar tau fixes the
uniform streamfunction mode. Each inversion updates the wall data and reuses
the BVP solver, including when called from `qg_step!`.

Use `device=GPU()` in `qg_system_setup` to run on a single GPU. The coupled step has been tested on CPU and Apple Metal. A distributed
Fourier--Chebyshev field must keep the bounded Chebyshev axis local, while
`QGSystem` still constructs its interior bases in `(x, y, z)` order. Therefore
leave `mesh_xy=(1, 1)` and `mesh_z=1` for now; a nontrivial mesh is rejected by
the mixed-transform planner rather than producing an incorrect inversion.

## Summary

| Use Case | Velocity Source | Status |
|----------|-----------------|--------|
| SQG (surface buoyancy) | `SelfDerivedVelocity` | works, serial and MPI |
| Passive tracer in a known flow | `PrescribedVelocity` | works, serial and MPI |
| QG (dedicated coupled surface + interior) | `QGSystem` | single CPU rank or single GPU |
| Framework-level interior coupling | `InteriorDerivedVelocity` | **not functional** |

## See Also

- [Operators](../pages/operators.md): Fractional Laplacian details
- [Problems](../pages/problems.md): InitialValueProblem and LinearBoundaryValueProblem setup
- [Solvers](../pages/solvers.md): Timestepping and BVP solvers

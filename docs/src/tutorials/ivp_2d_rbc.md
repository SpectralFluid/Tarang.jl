# Tutorial: 2D Rayleigh-Bénard Convection

Simulate Rayleigh–Bénard convection between two no-slip plates with
`examples/ivp/rayleigh_benard_2d.jl`.

## Physical problem

The layer is periodic horizontally, with a hot bottom (`T = 1`), a cold top
(`T = 0`), and downward gravity. Above the critical Rayleigh number
(`Ra ≈ 1708`), the conductive state becomes unstable.

### Governing equations (thermal-diffusive non-dimensionalization)

Use box height `H` and thermal diffusion time `H²/κ` as units.

- length scale: `H`
- time scale: `τ_κ = H² / κ`
- velocity scale: `κ / H`
- pressure scale: `ρ (κ/H)²`
- temperature scale: `ΔT = T_bottom − T_top`

Define `T̃ = (T − T_top) / ΔT ∈ [0, 1]`. The dimensionless equations become:

```math
\begin{aligned}
\partial_t \mathbf{u} + \mathbf{u} \cdot \nabla \mathbf{u}
  &= -\nabla p + \mathrm{Pr}\, \nabla^2 \mathbf{u} + \mathrm{Ra}\cdot\mathrm{Pr}\, T\, \hat{\mathbf{z}} \\
\partial_t T + \mathbf{u} \cdot \nabla T &= \nabla^2 T \\
\nabla \cdot \mathbf{u} &= 0
\end{aligned}
```

Dimensionless parameters:
- **`Pr = ν/κ`** — Prandtl number (the viscous coefficient in the momentum equation)
- **`Ra = g α ΔT H³ / (ν κ)`** — Rayleigh number (buoyancy amplitude is `Ra·Pr`)

In these units the temperature diffusivity is one.

Run in serial so the wall-normal grid stays local. [Running the simulation](#Running-the-simulation)

### First-order reformulation

Introduce augmented gradients for the second-order operators.

```math
\begin{aligned}
\nabla_T &= \nabla T + \hat{\mathbf{z}}\, \mathrm{Lift}(\tau_{T_1}) \\
\nabla_u &= \nabla \mathbf{u} + \hat{\mathbf{z}}\, \mathrm{Lift}(\tau_{u_1})
\end{aligned}
```

Use the divergences of these gradients in the temperature and momentum equations.

```math
\begin{aligned}
\mathrm{tr}(\nabla_u) + \tau_p &= 0 \\
\partial_t T - \nabla \cdot \nabla_T + \mathrm{Lift}(\tau_{T_2}) &= -\mathbf{u} \cdot \nabla T \\
\partial_t \mathbf{u} - \mathrm{Pr}\, \nabla \cdot \nabla_u + \nabla p - \mathrm{Ra}\cdot\mathrm{Pr}\, T\, \hat{\mathbf{z}} + \mathrm{Lift}(\tau_{u_2}) &= -\mathbf{u} \cdot \nabla \mathbf{u}
\end{aligned}
```

The walls supply six scalar constraints per Fourier mode. The pressure gauge
adds a seventh at the zero mode. [Tau method](../pages/tau_method.md)

## Complete implementation

### Setup and parameters

```julia
using Tarang
using Printf

# ─── Parameters ───────────────────────────────────────────────
Lx, Lz      = 4.0, 1.0
Nx, Nz      = 256, 64
Rayleigh    = 2e6
Prandtl     = 1.0
dealias     = 3/2
stop_time   = 25.0    # thermal diffusion times
max_dt      = 0.001   # small to resolve viscous/thermal transport

# Coefficients in the diffusive-time formulation:
#   ∂t(T) - ∇²T = -u⋅∇T              (unit diffusivity)
#   ∂t(u) - Pr ∇²u + ∇p - Ra·Pr T ẑ = -u⋅∇u
nu   = Prandtl                  # viscous coefficient (= Pr in diffusive units)
buoy = Rayleigh * Prandtl       # buoyancy forcing Ra·Pr

@root_only begin
    println("2D Rayleigh-Benard Convection (thermal-diffusive scaling)")
    @printf("  Ra=%.2e, Pr=%.1f\n", Rayleigh, Prandtl)
    @printf("  Coefficients: Pr=%.4f, Ra·Pr=%.2e\n", Prandtl, buoy)
    @printf("  Domain: %.1f × %.1f, Resolution: %d × %d\n", Lx, Lz, Nx, Nz)
    @printf("  Stop time: %.1f thermal diffusion times\n\n", stop_time)
end
```

### Bases and domain

```julia
coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())

xbasis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, Lx), dealias=dealias)
zbasis = ChebyshevT(coords["z"];  size=Nz, bounds=(0.0, Lz), dealias=dealias)
```

### Fields

```julia
domain = Domain(dist, (xbasis, zbasis))

p = ScalarField(domain, "p")
T = ScalarField(domain, "T")        # Dimensionless temperature in [0, 1]
u = VectorField(domain, "u")
```

### Tau fields

Wall taus retain the tangential Fourier basis. The constant pressure tau has no bases.

```julia
tau_p  = ScalarField(dist, "tau_p",  (),         Float64)
tau_T1 = ScalarField(dist, "tau_T1", (xbasis,),  Float64)
tau_T2 = ScalarField(dist, "tau_T2", (xbasis,),  Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (xbasis,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (xbasis,), Float64)
```

Each temperature tau adds one unknown per Fourier mode and each velocity tau adds
two. Valid-mode filtering keeps `tau_p` only in the zero mode.

### First-order substitutions

```julia
ex, ez = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(zbasis, 1)
τ_lift(A) = lift(A, lift_basis, -1)

grad_u = grad(u) + ez * τ_lift(tau_u1)
grad_T = grad(T) + ez * τ_lift(tau_T1)
```

`τ_lift` inserts a tau in the last Chebyshev coefficient. The solver determines
the gradient and evolution-equation corrections jointly from both wall conditions.

### Problem and equations

```julia
problem = InitialValueProblem([p, T, u, tau_p, tau_T1, tau_T2, tau_u1, tau_u2])

add_parameters!(problem,
    nu=nu, buoy=buoy, ez=ez,
    grad_u=grad_u, grad_T=grad_T, τ_lift=τ_lift)

# Continuity (first-order form)
add_equation!(problem, "trace(grad_u) + tau_p = 0")

# Temperature: ∂t(T) - ∇²T = -u⋅∇T
add_equation!(problem, "∂t(T) - div(grad_T) + τ_lift(tau_T2) = -u⋅∇(T)")

# Momentum: ∂t(u) - Pr∇²u + ∇p - Ra·Pr T ẑ = -u⋅∇u
add_equation!(problem,
    "∂t(u) - nu*div(grad_u) + ∇(p) - buoy*T*ez + τ_lift(tau_u2) = -u⋅∇(u)")
```

`trace(grad_u)` includes the first velocity tau in continuity. The divergence
terms differentiate the augmented gradients, and the second taus enter the
evolution equations directly.

### Boundary conditions

```julia
add_bc!(problem, "T(z=0) = 1")        # hot bottom
add_bc!(problem, "T(z=$Lz) = 0")      # cold top
add_bc!(problem, "u(z=0) = 0")        # no-slip bottom
add_bc!(problem, "u(z=$Lz) = 0")      # no-slip top
add_bc!(problem, "integ(p) = 0")      # pressure gauge
```

!!! warning "Wall locations in equation strings"
    Tarang resolves names in the problem namespace. For a Julia variable `Lz`,
    interpolate `"T(z=$Lz) = 0"`, register `Lz`, or use a literal such as
    `"T(z=1) = 0"`. An unknown location can leave the system non-square.

`add_bc!` registers constraints and lets the solver refresh time- or space-dependent wall data.

### Solver

```julia
solver = InitialValueSolver(problem, RK222(); dt=max_dt)

@root_only diagnose(solver)
```

`diagnose(solver)` reports the domain, state fields, equations, constraints, and RHS plan.

### Output handler

```julia
snapshots = add_file_handler("snapshots", solver; sim_dt=0.1, max_writes=50)
add_task!(snapshots, T;               name="temperature")
add_task!(snapshots, u.components[1]; name="ux")
add_task!(snapshots, u.components[2]; name="uz")
```

Passing the solver to `add_file_handler` schedules the handler with `run!`.
For `add_file_handler(path, dist, vars)`, pass `outputs=[snapshots]` to `run!`.

Read tasks from the NetCDF `vars` group.

```julia
f = "snapshots/snapshots_s1/snapshots_s1.nc"
Tarang.group_variable_names(f, "vars")        # ["temperature", "ux", "uz"]
Tarang.group_ncread(f, "vars", "temperature") # (write, x, z)
Tarang.group_ncread(f, "time", "sim_time")    # (write,)
```

### Initial conditions

Start from the conduction profile `T(z) = 1 − z/Lz` with a small random perturbation to trigger convection:

```julia
x, z = local_grids(dist, xbasis, zbasis)
fill_random!(T, "g"; seed=42, distribution="normal", scale=1e-3)
get_grid_data(T) .*= z' .* (Lz .- z')        # damp noise at walls
get_grid_data(T) .+= 1.0 .- z' ./ Lz          # add linear conduction profile
ensure_layout!(T, :c)                          # pre-compute coefficients for timestepper
```

### CFL-adaptive time stepping

```julia
cfl = CFL(solver; initial_dt=max_dt, cadence=10, safety=0.5,
          threshold=0.05, max_change=1.5, min_change=0.5, max_dt=max_dt)
add_velocity!(cfl, u)
```

Register the velocity field with `add_velocity!` and pass `cfl=cfl` to `run!`
to enable adaptive steps.

### Diagnostic callback

```julia
ensure_layout!(T, :g)
T_data = get_grid_data(T)
@root_only @printf("Initial T: max=%.4f, min=%.4f, mean=%.4f\n",
                    maximum(T_data), minimum(T_data), sum(T_data)/length(T_data))
@root_only @printf("  z at max|T|: %.4f\n", z[argmax(T_data)[2]])
ensure_layout!(T, :c)
```

### Main loop

```julia
@root_only println("Starting main loop")

run!(solver;
     stop_time=stop_time,
     cfl=cfl,
     log_interval=100,
     callbacks=[
         on_interval(1) do s
             if s.iteration <= 5 || s.iteration % 10 == 0
                 ensure_layout!(T, :g)
                 max_T = global_max(dist, abs.(get_grid_data(T)))
                 ensure_layout!(u.components[2], :g)
                 max_uz = global_max(dist, abs.(get_grid_data(u.components[2])))
                 @root_only @printf("  iter=%d, t=%.4e, dt=%.4e, max|T|=%.4f, max|uz|=%.4e\n",
                                     s.iteration, s.sim_time, s.dt, max_T, max_uz)
             end
         end
     ])

@root_only println("Done!")
```

## Running the simulation

```bash
julia --project=. examples/ivp/rayleigh_benard_2d.jl
```

### Why this problem is serial-only

The CPU MPI layout splits the trailing grid axis. This example puts Chebyshev
last and uses horizontal tau fields and explicit wall-normal advection. A
distributed channel needs a Chebyshev-first grid, compatible taus, and an RHS
that supports those derivatives. [Running with MPI](../getting_started/running_with_mpi.md)

Expected early output:

```
2D Rayleigh-Benard Convection (thermal-diffusive scaling)
  Ra=2.00e+06, Pr=1.0
  Coefficients: Pr=1.0000, Ra·Pr=2.00e+06
  Domain: 4.0 × 1.0, Resolution: 256 × 64

Initial T: max=1.0000, min=0.0000, mean=0.5000
  z at max|T|: 0.0000
Starting main loop
  iter=1, t=1.0000e-03, dt=1.0000e-03, max|T|=1.0000, ...
  iter=2, t=2.0000e-03, dt=1.0000e-03, max|T|=1.0000, ...
  ...
```

The hot wall keeps `max|T| ≈ 1`. See Troubleshooting if it decays toward zero
or approaches `2 + √2`.

## Physical interpretation

### Flow regimes

| Ra | Regime | Characteristics |
|---|---|---|
| < 1708 | Conduction | No flow, pure linear conduction profile |
| 10³–10⁴ | Steady rolls | Stationary convection cells |
| 10⁵–10⁶ | Transitional | Time-dependent, irregular rolls |
| > 10⁶ | Turbulent | Chaotic small-scale structures |

### Nusselt number

The Nusselt number measures the ratio of total heat flux to the conductive heat flux:

```math
\mathrm{Nu} = \frac{\langle u_z T \rangle_{xz} + \langle -\partial_z T \rangle_{xz}}{\langle -\partial_z T_\mathrm{cond} \rangle_{xz}}
```

- `Nu = 1` → pure conduction (no convection)
- `Nu > 1` → enhanced heat transfer from convection
- Asymptotically, `Nu ~ Ra^(1/3)` in the turbulent regime

You can compute it online via a callback that integrates over the full domain.

## Visualization

Plots.jl is not a Tarang dependency — add it to your own environment first.

```julia
using Plots

ensure_layout!(T, :g)
T_grid = Array(get_grid_data(T))       # (Nx, Nz)
heatmap(T_grid', xlabel="x", ylabel="z", aspect_ratio=:equal,
        title="Temperature (Ra = $(Rayleigh))")
savefig("temperature.png")
```

## Parameter studies

### Exploring Ra

```julia
Ra_values = [1e4, 1e5, 1e6, 2e6]

for Ra in Ra_values
    nu   = Prandtl
    buoy = Ra * Prandtl
    # ... rebuild problem with new `buoy` parameter and run
end
```

### Aspect ratio

```julia
aspect_ratios = [2.0, 4.0, 8.0]

for ar in aspect_ratios
    Lx = ar * Lz
    xbasis = RealFourier(coords["x"]; size=Int(64*ar), bounds=(0.0, Lx), dealias=3/2)
    # ... rebuild problem and run
end
```

## Performance notes

### Resolution

For `Ra = 2×10⁶` in 2D:
- Minimum: `128 × 32` (under-resolved but stable)
- Recommended: `256 × 64`
- High-fidelity: `512 × 128`

Scaling: roughly `Nx, Nz × 1.5` for each `Ra × 10`.

### Timestep control

```julia
# For high Ra, reduce the safety factor to stay stable
cfl = CFL(solver; initial_dt=max_dt, safety=0.3, cadence=10, max_dt=max_dt)

# Smooth dt evolution to avoid thrashing the LHS cache
cfl = CFL(solver; initial_dt=max_dt, max_change=1.2, min_change=0.5, max_dt=max_dt)

add_velocity!(cfl, u)
```

A change in `dt` invalidates the cached stage factorizations. A CFL cadence above
one and a modest `max_change` allow several steps to reuse them.

## Troubleshooting

### `max|T|` decays to 0

Check the tau count, including velocity components and the pressure gauge.
[Tau method](../pages/tau_method.md)

### `max|T|` sticks at `2 + √2 ≈ 3.414`

This value is the RK222 factor `1/γ`. For a custom boundary equation, check that
the solver classifies the constraint in `sp.bc_rows` and applies the stage override.

### NaN in the solution

Causes and fixes:
- Timestep too large → reduce `cfl.safety` to 0.2–0.3 (`CFL` is mutable, so you can set the field directly)
- Insufficient resolution → bump `Nz` up
- For quadratic nonlinearities, use `dealias=3/2` on both the periodic Fourier basis and the wall-normal ChebyshevT basis. A value `≤ 1` switches padding off on that axis.

### Simulation not converging to a steady state

- Run longer — thermal diffusion time is `τ_κ = H² / κ`, and steady state takes many diffusion times
- Check that initial perturbation is large enough to grow above roundoff
- Verify `Ra > 1708` (the critical Rayleigh number for onset)

### Memory issues

- Reduce `Nx`, `Nz`
- Switch to `CNAB2` or `SBDF2` (smaller LU cache than multi-stage RK443)

## Short serial run

For a smaller calculation, use `Ra = 2 × 10⁴` on a `64 × 32` grid. A fixed
step of `1e-4` suffices here. At `Ra = 2 × 10⁶`, use the CFL-controlled setup above.

```julia
using Tarang

Lx, Lz = 4.0, 1.0
Nx, Nz = 64, 32
Rayleigh, Prandtl = 2e4, 1.0

coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, Lx), dealias=3/2)
zbasis = ChebyshevT(coords["z"]; size=Nz, bounds=(0.0, Lz), dealias=3/2)
domain = Domain(dist, (xbasis, zbasis))

p = ScalarField(domain, "p")                   # Pressure
T = ScalarField(domain, "T")                   # Temperature
u = VectorField(domain, "u")                   # Velocity

# One tau per boundary condition, carrying the Fourier bases (one per x-mode).
tau_p  = ScalarField(dist, "tau_p",  (), Float64)          # pressure gauge
tau_T1 = ScalarField(dist, "tau_T1", (xbasis,), Float64)
tau_T2 = ScalarField(dist, "tau_T2", (xbasis,), Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (xbasis,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (xbasis,), Float64)

# First-order reduction: grad_X = ∇X + ẑ·lift(τ)
ex, ez     = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(zbasis, 1)
τ_lift(A)  = lift(A, lift_basis, -1)
grad_u = grad(u) + ez * τ_lift(tau_u1)
grad_T = grad(T) + ez * τ_lift(tau_T1)

problem = InitialValueProblem([p, T, u, tau_p, tau_T1, tau_T2, tau_u1, tau_u2])
add_parameters!(problem, nu=Prandtl, buoy=Rayleigh*Prandtl, ez=ez,
                grad_u=grad_u, grad_T=grad_T, τ_lift=τ_lift)

add_equation!(problem, "trace(grad_u) + tau_p = 0")                                  # continuity
add_equation!(problem, "∂t(T) - div(grad_T) + τ_lift(tau_T2) = -u⋅∇(T)")
add_equation!(problem, "∂t(u) - nu*div(grad_u) + ∇(p) - buoy*T*ez + τ_lift(tau_u2) = -u⋅∇(u)")

# Boundary conditions go through add_bc!, never add_equation!.
add_bc!(problem, "T(z=0) = 1")                 # hot bottom
add_bc!(problem, "T(z=$Lz) = 0")               # cold top
add_bc!(problem, "u(z=0) = 0")                 # no-slip
add_bc!(problem, "u(z=$Lz) = 0")
add_bc!(problem, "integ(p) = 0")               # pressure gauge

# Conduction profile 1 - z, plus wall-damped noise to seed convection.
x, z = local_grids(dist, xbasis, zbasis)
fill_random!(T, "g"; seed=42, distribution="normal", scale=1e-3)
get_grid_data(T) .*= z' .* (1.0 .- z')
get_grid_data(T) .+= 1.0 .- z'
ensure_layout!(T, :c)

solver = InitialValueSolver(problem, RK222(); dt=1e-4)
diagnose(solver)                               # Print solver summary
run!(solver; stop_time=0.1, log_interval=100)
```

Check that the two walls retain their prescribed temperatures.

For linear stability about the conductive state, see [Eigenvalue Problems](eigenvalue_problems.md).

## References

1. Chandrasekhar, S. (1961). *Hydrodynamic and Hydromagnetic Stability*. Oxford.
2. Tritton, D. J. (1988). *Physical Fluid Dynamics*. Oxford.
3. Burns, K. J., Vasil, G. M., Oishi, J. S., Lecoanet, D., & Brown, B. P. (2020). *Physical Review Research*, 2, 023068.

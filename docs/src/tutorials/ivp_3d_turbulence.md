# Tutorial: 3D Turbulence Simulation

Track kinetic energy and enstrophy as a 3D Taylor–Green vortex decays in a periodic box.

## Physical Problem

The incompressible Navier–Stokes equations govern the flow.

```math
\begin{aligned}
\frac{\partial \mathbf{u}}{\partial t} + \mathbf{u} \cdot \nabla \mathbf{u} &= -\nabla p + \nu \nabla^2 \mathbf{u} \\
\nabla \cdot \mathbf{u} &= 0
\end{aligned}
```

where $\mathbf{u} = (u, v, w)$ is the velocity, $p$ the pressure (divided by density), and $\nu$ the
kinematic viscosity.

### Formulation: vorticity and vector potential

On a diagonal Fourier path, the implicit operator acts separately on each
field. An implicit pressure gradient couples momentum to a different field.
The vorticity formulation avoids this coupling.

Taking the curl removes pressure. In the Coulomb gauge the vector potential
``\mathbf A`` determines velocity.

```math
\begin{aligned}
\frac{\partial \boldsymbol{\omega}}{\partial t} - \nu \nabla^2 \boldsymbol{\omega}
   &= -(\mathbf{u}\cdot\nabla)\boldsymbol{\omega} + (\boldsymbol{\omega}\cdot\nabla)\mathbf{u} \\
\nabla^2 \mathbf{A} &= -\boldsymbol{\omega}, \qquad \mathbf{u} = \nabla \times \mathbf{A}
\end{aligned}
```

Each step treats the Laplacians implicitly, evaluates the nonlinear terms
explicitly, and reconstructs velocity from the vector potential.

Taking a curl makes the velocity divergence-free for any potential. Check the
Poisson solve against the Taylor–Green amplitude. After one step on the serial
$32^3$ grid, `max|u1| = 0.999940` agrees with $e^{-3\nu\,\Delta t}$.

## Domain Setup

### Coordinates and Distribution

```julia
using Tarang
using MPI
using Printf

MPI.Init()

coords = CartesianCoordinates("x", "y", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
```

Omit `mesh` for automatic selection. The default is `(1, 2)` on two ranks
and `(2, 2)` on four.

!!! tip "Keep at least one grid axis local"
    On eight CPU ranks, the default `mesh=(2, 4)` splits the last two axes into
    pencils. An explicit `mesh=(8,)` splits only the last axis into slabs.
    Domain construction rejects `mesh=(2, 2, 2)` because PencilFFTs needs a
    local axis for each transform stage.

### Spectral Bases

```julia
L  = 2π       # domain size
N  = 32       # N^3 grid points
Re = 100.0
nu = 1.0 / Re

x_basis = RealFourier(coords["x"]; size=N, bounds=(0.0, L), dealias=3/2)
y_basis = RealFourier(coords["y"]; size=N, bounds=(0.0, L), dealias=3/2)
z_basis = RealFourier(coords["z"]; size=N, bounds=(0.0, L), dealias=3/2)

domain = Domain(dist, (x_basis, y_basis, z_basis))
```

Use `dealias=3/2` to pad nonlinear products before truncating to the base modes.

Periodicity supplies the boundary conditions. The constant tau fields fix
the zero modes of the vector potential.

## Fields and Problem Definition

The unknowns are the three vorticity components (time-stepped), the three vector-potential components
and the three velocity components (both solved from constraints each step), plus one gauge constant per
Poisson equation:

```julia
w1 = ScalarField(domain, "w1"); w2 = ScalarField(domain, "w2"); w3 = ScalarField(domain, "w3")
A1 = ScalarField(domain, "A1"); A2 = ScalarField(domain, "A2"); A3 = ScalarField(domain, "A3")
u1 = ScalarField(domain, "u1"); u2 = ScalarField(domain, "u2"); u3 = ScalarField(domain, "u3")

tau_A1 = ScalarField(dist, "tau_A1", (), Float64)
tau_A2 = ScalarField(dist, "tau_A2", (), Float64)
tau_A3 = ScalarField(dist, "tau_A3", (), Float64)

problem = InitialValueProblem([w1, w2, w3, A1, A2, A3, u1, u2, u3, tau_A1, tau_A2, tau_A3])
add_parameters!(problem, nu=nu)

# Vorticity transport: advection + vortex stretching on the explicit side,
# viscous diffusion on the implicit side.
for (w, u) in (("w1", "u1"), ("w2", "u2"), ("w3", "u3"))
    add_equation!(problem,
        "∂t($w) - nu*Δ($w) = -(u1*∂x($w) + u2*∂y($w) + u3*∂z($w))" *
        " + (w1*∂x($u) + w2*∂y($u) + w3*∂z($u))")
end

# Vector potential: Δ(A) = -ω, one Poisson equation per component.
add_equation!(problem, "Δ(A1) + tau_A1 + w1 = 0")
add_equation!(problem, "Δ(A2) + tau_A2 + w2 = 0")
add_equation!(problem, "Δ(A3) + tau_A3 + w3 = 0")

# Velocity: u = ∇ × A.
add_equation!(problem, "u1 - (∂y(A3) - ∂z(A2)) = 0")
add_equation!(problem, "u2 - (∂z(A1) - ∂x(A3)) = 0")
add_equation!(problem, "u3 - (∂x(A2) - ∂y(A1)) = 0")

# Gauge: fix the mean of each vector-potential component.
add_bc!(problem, "integ(A1) = 0")
add_bc!(problem, "integ(A2) = 0")
add_bc!(problem, "integ(A3) = 0")
```

!!! note "Equation Syntax"
    - `∂t(w1)` — time derivative
    - `Δ(w1)` — Laplacian
    - `∂x(w1)`, `∂y(w1)`, `∂z(w1)` — partial derivatives (`dx(...)` is **not** valid syntax)
    - `integ(A1)` — domain integral, used here as the gauge condition
    - The problem is validated with one equation per variable (counting `add_bc!` conditions), which is
      why each of the three tau constants carries its own gauge condition.

## Solver Setup

```julia
solver = InitialValueSolver(problem, RK443(); dt=2e-3)

# The RHS compiles to a type-specialized plan (no interpreted fallback):
@assert solver.rhs_plan.is_compiled
```

`RK443` is an IMEX Runge-Kutta scheme; `RK222`, `SBDF2` and `SBDF3` are also exported and work with
this problem. Under MPI the pure-Fourier diagonal-IMEX path takes over automatically — the viscous
term stays implicit, the advection and vortex-stretching terms explicit.

!!! note "Three `Laplacian ... approximated as IDENTITY-on-operand` warnings are expected"
    Building the solver prints, once per Poisson equation:

    ```
    ┌ Warning: Implicit global matrix: operator Laplacian{...} has no spectral matrix builder and is
    │ approximated as IDENTITY-on-operand; the implicit solve will be wrong for this term.
    ```

    They come from the *global* matrix assembly, which this problem does not use — the actual stepping
    goes through the per-subproblem solve path, and the result is correct (the `Δ(A) = -ω` solve
    reproduces the exact Taylor-Green velocity, as above). The warnings are noise here; they are not a
    sign that the run is wrong.

!!! note "Adaptive timestep"
    The `CFL` controller takes a **`VectorField`** velocity (`add_velocity!(cfl, u)`). This formulation
    carries the velocity as three constraint-solved `ScalarField`s, so it uses a fixed `dt` chosen from
    the initial velocity: `dt ≲ safety · Δx / max|u|` (here `Δx = 2π/32 ≈ 0.2` and `max|u| = 1`).

## Initial Conditions

### Taylor-Green Vortex

The classic test case. The velocity

```math
\mathbf{u} = (\sin x \cos y \cos z,\; -\cos x \sin y \cos z,\; 0)
```

has the vorticity $\boldsymbol{\omega} = \nabla\times\mathbf{u}$ we initialize below (the solver
reconstructs $\mathbf{A}$ and $\mathbf{u}$ from it on the first step):

```julia
x, y, z = local_grids(dist, x_basis, y_basis, z_basis)
Z = reshape(z, 1, 1, :)          # broadcast the third axis

for w in (w1, w2, w3)
    ensure_layout!(w, :g)
end
get_grid_data(w1) .= -cos.(x) .* sin.(y') .* sin.(Z)
get_grid_data(w2) .= -sin.(x) .* cos.(y') .* sin.(Z)
get_grid_data(w3) .=  2 .* sin.(x) .* sin.(y') .* cos.(Z)
for w in (w1, w2, w3)
    ensure_layout!(w, :c)
end
```

`local_grids` returns each rank's coordinates. A function passed to `set!`
also evaluates on the local grid.

### Random Initial Conditions

For developed turbulence, seed the vorticity with noise instead — `fill_random!` is distributed-safe
and reproducible — and **band-limit it**:

```julia
for w in (w1, w2, w3)
    fill_random!(w, "g"; seed=42, distribution="normal", scale=1e-1)
    low_pass_filter!(w; scales=(0.25, 0.25, 0.25))     # keep |k| ≤ N/8
end
```

The low-pass filter matters. Grid noise puts energy right up to the Nyquist mode, where the spectral
derivative is not invertible, and the reconstructed velocity comes out only approximately
divergence-free (`max|∇·u| ≈ 5e-2` after 20 steps at `16^3`). With the noise band-limited, the same run
gives `max|∇·u| ≈ 3e-13`.

## Analysis and Output

### Diagnostics

The diagnostics below are box averages. `global_mean` includes the MPI reduction.

```julia
function kinetic_energy()
    for f in (u1, u2, u3)
        ensure_layout!(f, :g)
    end
    0.5 * global_mean(dist, get_grid_data(u1).^2 .+ get_grid_data(u2).^2 .+ get_grid_data(u3).^2)
end

function enstrophy()
    for f in (w1, w2, w3)
        ensure_layout!(f, :g)
    end
    0.5 * global_mean(dist, get_grid_data(w1).^2 .+ get_grid_data(w2).^2 .+ get_grid_data(w3).^2)
end

dissipation() = 2 * nu * enstrophy()     # ε = 2νΩ
```

At `Re = 100` the initial vorticity gives `Ω = 0.375` and `ε = 7.5e-3`.
Velocity is a constraint field. Its grid data starts at zero and gives
`KE = 0.124985` after the first serial step (analytic initial value `0.125`).

!!! warning "Velocity diagnostics under MPI"
    In this example the reconstructed velocity read from distributed fields
    can disagree with the serial result. On two, four, and eight ranks,
    `max|u1|` was `0.6658` versus `0.9987` in serial, while enstrophy agreed
    to roundoff. For MPI runs, diagnose enstrophy and dissipation from
    vorticity. Reconstruct velocity from saved vorticity for energy or spectra.

### Energy Spectrum

`power_spectrum` requires every axis to be Fourier (true here) and returns a NamedTuple
`(k, power, bin_counts, bin_edges)` with shell-averaged power at the bin centres `k`:

```julia
function velocity_spectrum()
    s1 = power_spectrum(u1)
    s2 = power_spectrum(u2)
    s3 = power_spectrum(u3)
    return (k = s1.k, E = 0.5 .* (s1.power .+ s2.power .+ s3.power))
end
```

`enstrophy_spectrum` and `energy_spectrum` are also available, but they take a `VectorField`.

## Time Integration

`run!` advances the solver, processes registered output, and calls `report` at
the requested interval.

```julia
function report(s)
    @root_only @printf("t = %.3f  KE = %.6e  Ω = %.6e  ε = %.6e\n",
                       s.sim_time, kinetic_energy(), enstrophy(), dissipation())
end

@root_only @printf("3D Taylor-Green: Re = %.0f, N = %d^3\n", Re, N)

run!(solver; stop_iteration=100, callbacks=[20 => report], progress=false)

MPI.Finalize()
```

Output of the run above (serial, `32^3`, `RK443`, `dt = 2e-3`):

```
3D Taylor-Green: Re = 100, N = 32^3
t = 0.040  KE = 1.247024e-01  Ω = 3.741384e-01  ε = 7.482767e-03
t = 0.080  KE = 1.244096e-01  Ω = 3.733526e-01  ε = 7.467051e-03
t = 0.120  KE = 1.241216e-01  Ω = 3.726414e-01  ε = 7.452828e-03
t = 0.160  KE = 1.238381e-01  Ω = 3.720037e-01  ε = 7.440074e-03
t = 0.200  KE = 1.235593e-01  Ω = 3.714385e-01  ε = 7.428770e-03
```

The energy decays at the viscous rate while the vortex tubes are still smooth; run longer (and at
higher `N`) to see the enstrophy rise as the Taylor-Green vortex breaks down.

## Saving Snapshots

Register the snapshot handler before calling `run!`. Pass the three vorticity
fields to `add_task!`. [Other task expressions](analysis_and_output.md)

```julia
snapshots = add_file_handler("turb3d/turb3d", solver; sim_dt=0.1, max_writes=10)
add_task!(snapshots, w1; name="w1")
add_task!(snapshots, w2; name="w2")
add_task!(snapshots, w3; name="w3")

run!(solver; stop_iteration=100, callbacks=[20 => report], progress=false)
```

The output is NetCDF-4 with the data in groups (`vars`, `time`, `grids`), one file per rank under MPI:

```julia
f = "turb3d/turb3d_s1/turb3d_s1.nc"
Tarang.group_variable_names(f, "vars")       # ["w1", "w2", "w3"]
Tarang.group_ncread(f, "vars", "w3")         # (write, x, y, z)
Tarang.group_ncread(f, "time", "sim_time")   # (write,)
```

For distributed output, save vorticity and reconstruct velocity as described
under [Diagnostics](#Diagnostics).

## Performance Considerations

### Resolution Requirements

| Reynolds Number | Minimum Grid | Recommended Grid |
|----------------|--------------|------------------|
| Re ~ 100       | 32³          | 64³              |
| Re ~ 1000      | 64³          | 128³             |
| Re ~ 10000     | 128³         | 256³             |
| Re ~ 100000    | 256³         | 512³+            |

### MPI Scaling

A 3D domain is decomposed with a 2D process mesh (see the warning above):

| Processes | Mesh       | Notes |
|-----------|------------|-------|
| 8         | (2, 4)     | Basic |
| 64        | (8, 8)     | Good scaling |
| 512       | (16, 32)   | Large scale |

### Memory Usage

Estimate: ~100 bytes per grid point (double precision, velocity + vorticity + vector potential + work
arrays)

```julia
N_est = 256
bytes_per_point = 100
total_memory = N_est^3 * bytes_per_point / 1e9  # GB
println("Estimated memory: $(total_memory) GB")   # Estimated memory: 1.6777216 GB
```

## Running the Simulation

```bash
# Set environment
export OMP_NUM_THREADS=1

# Run with MPI (8 ranks: a 2x4 pencil mesh)
mpiexecjl --project=. -n 8 julia turbulence_3d.jl
```

After 20 steps, `max|w1| ≈ 0.99893331` and enstrophy is about `0.37413836`
on one, two, four, and eight ranks. Transforms and reductions can differ in the
last digit.

## Visualization

Read a NetCDF slice and pass it to a plotting package such as Plots.jl.

```julia
f  = "turb3d/turb3d_s1/turb3d_s1.nc"
w3 = Tarang.group_ncread(f, "vars", "w3")    # (write, x, y, z)
xg = Tarang.group_ncread(f, "grids", "x")
yg = Tarang.group_ncread(f, "grids", "y")

slice = w3[end, :, :, 1]                     # last write, z = z[1] plane
# heatmap(xg, yg, slice')
```

Under MPI each rank writes its own file (`turb3d_s1_p0.nc`, `turb3d_s1_p1.nc`, …) containing its slab.

## References

1. Taylor, G. I., & Green, A. E. (1937). Mechanism of the production of small eddies from large ones.
2. Pope, S. B. (2000). Turbulent Flows. Cambridge University Press.
3. Canuto, C., et al. (2007). Spectral Methods: Fundamentals in Single Domains.

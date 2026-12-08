# Tutorial: Analysis and Output

Record temperature, velocity, and diagnostics from a `16 × 16` periodic
advection problem. The examples below share this setup.

## Setup

```julia
using Tarang

coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=16, bounds=(0.0, 2pi), dealias=3/2)
zbasis = RealFourier(coords["z"]; size=16, bounds=(0.0, 2pi), dealias=3/2)
domain = Domain(dist, (xbasis, zbasis))

T = ScalarField(domain, "T")
u = VectorField(domain, "u")

problem = InitialValueProblem([T, u])
add_parameters!(problem, kappa=0.05, nu=0.05)
add_equation!(problem, "∂t(T) - kappa*lap(T) = -u⋅∇(T)")
add_equation!(problem, "∂t(u) - nu*lap(u) = 0")

# Initial condition: local_grids is correct both in serial and under MPI
xg, zg = local_grids(dist, xbasis, zbasis)
ensure_layout!(T, :g)
get_grid_data(T) .= sin.(xg) .* cos.(zg')
ensure_layout!(T, :c)

ux, uz = u.components
ensure_layout!(ux, :g); get_grid_data(ux) .= 0.5;             ensure_layout!(ux, :c)
ensure_layout!(uz, :g); get_grid_data(uz) .= 0.2 .* sin.(xg); ensure_layout!(uz, :c)

solver = InitialValueSolver(problem, RK222(); dt=1e-3)
```

## File Output

### Handler bound to the solver

Pass the solver to `add_file_handler`. `run!` processes the handler on its
schedule and closes it when the run ends.

```julia
handler = add_file_handler("output/snapshots", solver;
                           parallel="gather",   # parallel I/O mode
                           sim_dt=0.002,        # write every 0.002 time units
                           max_writes=100)      # writes per file set

add_task!(handler, T; name="temperature")   # pass the FIELD OBJECT
add_task!(handler, u; name="velocity")      # a VectorField writes all components

run!(solver; stop_iteration=10, progress=false)
```

This writes `output/snapshots_s1/snapshots_s1.nc`: the directory part of the base
path is the output root, the file name part names the file *set*. When `max_writes`
is exceeded the handler rolls over to `output/snapshots_s2/…`. (A base path with no
directory part, `"snapshots"`, uses the name itself as the root, i.e.
`snapshots/snapshots_s1/…` — passing a directory is clearer.)

For a product, pass the operator object, for example
`add_task!(handler, u ⋅ u; name="u2")`. The handler also resolves a field name
such as `"T"`, a scalar derivative such as `"∂x(T)"`, or arithmetic on scalar
fields such as `"T*T"`. It reports unresolved names when the task is added.

On CUDA, ROCm and Metal, the handler copies each requested field, layout and
scale to host memory once per write. Tasks that use the same data share that
copy. The solver field stays on the GPU. The handler can reuse staging buffers
across writes up to its `staging_max_bytes` and `staging_max_entries` limits.

### Handler bound to the distributor

The `dist` method takes a dictionary of named fields. Supply the solver for
clock metadata and pass the handler to `run!` through `outputs=`.

```julia
handler_dist = add_file_handler("output/snapshots_dist", dist, Dict("T" => T);
                                solver=solver, parallel="virtual", iter=5, max_writes=100)
add_task!(handler_dist, T; name="temperature")

run!(solver; stop_iteration=20, outputs=[handler_dist], progress=false)
```

### Output Modes

```julia
h_gather  = add_file_handler("output/snap_gather",  solver; parallel="gather")
h_virtual = add_file_handler("output/snap_virtual", solver; parallel="virtual")
```

In serial, `parallel="gather"` writes `output/snap_gather_s1/snap_gather_s1.nc`.
Other modes use a rank suffix. Under MPI, each rank writes its local slab to
a separate file in the set directory.

To reassemble the per-rank files into one dataset, use `scripts/merge_netcdf.jl`.

### Output Frequency

The handler writes when any configured cadence is due. Use `sim_dt` for
simulation time, `iter` for iterations, or `wall_dt` for elapsed seconds.

```julia
h1 = add_file_handler("output/snaps_simdt", solver; sim_dt=0.002)  # every 0.002 sim-time
h2 = add_file_handler("output/timeseries",  solver; iter=5)        # every 5 iterations
h3 = add_file_handler("output/wall_snaps",  solver; wall_dt=60.0)  # every 60 wall seconds
```

In a custom loop, set a stopping criterion and call `process!` every step.
The handler checks its own schedule.

```julia
solver.stop_iteration = 5      # or solver.stop_sim_time = 0.01

while proceed(solver)
    step!(solver)
    process!(handler)   # no-op unless the schedule says "write"
end
```

### Reading the Output Back

Read task values from the NetCDF-4 `vars` group. The other groups contain
write times (`time`) and coordinates (`grids`).

```julia
f = "output/snapshots_s1/snapshots_s1.nc"

Tarang.group_variable_names(f, "vars")     # ["temperature", "velocity", ...]
group_ncread(f, "vars", "temperature")     # (nwrites, 16, 16)
group_ncread(f, "vars", "velocity")        # (nwrites, 2, 16, 16) — component axis first
group_ncread(f, "time", "sim_time")        # (nwrites,)
group_ncread(f, "grids", "x")              # (16,)
```

## Analysis Tasks

### Computing Means

`dims` are the dimensions **averaged over**:

```julia
# Average over x, leaving a profile in z
add_mean_task!(handler, T; dims=1, name="T_mean_x")

# Average over z, leaving a profile in x
add_mean_task!(handler, T; dims=2, name="T_mean_z")

# Full spatial average (scalar)
add_mean_task!(handler, T; dims=(1,2), name="T_avg")
```

### Extracting Slices and Profiles

```julia
# Slice at a specific index along a dimension
add_slice_task!(handler, T; dim=2, idx=1,  name="T_bottom")
add_slice_task!(handler, T; dim=2, idx=16, name="T_top")

# Profile: mean over every dimension EXCEPT `dim` (singular — the axis KEPT)
add_profile_task!(handler, T; dim=2, name="T_profile_z")
```

### Custom Analysis

`postprocess` is any function of the task's data array; its return value is written
in place of the field:

```julia
half_sumsq(data) = 0.5 * sum(abs2, data)

add_task!(handler, T; name="T_half_sumsq", postprocess=half_sumsq)
```

!!! warning "postprocess sees the rank-local slab"
    Under MPI a custom `postprocess` receives only this rank's data, so a reduction
    written that way is *per-rank*, not global. The built-in `add_mean_task!`,
    `add_profile_task!`, `add_rms_task!`, `add_variance_task!` and
    `add_extrema_task!` are MPI-aware and reduce globally.

## Global Diagnostics

### CFL Condition

Construct `CFL` from the solver and register the velocity field.
[Controller parameters](../api/analysis.md)

```julia
cfl = CFL(solver; initial_dt=1e-3, cadence=5, safety=0.5,
          max_change=1.5, min_change=0.5, max_dt=0.01)

add_velocity!(cfl, u)          # VectorField only

# Hand it to run!: the loop sets solver.dt from the CFL condition each step
run!(solver; stop_iteration=30, cfl=cfl, progress=false)
```

`compute_timestep` returns the proposed `dt`. `cadence` controls when it is
recomputed. `threshold` suppresses small relative changes so the implicit
solver can reuse its factorization.

### Flow Statistics

For a manual MPI reduction, reduce the underlying local array (`parent`) and
call `Allreduce` once. Reductions on an entire `PencilArray` are already collective.

```julia
using MPI

reducer = GlobalArrayReducer(dist.comm)

ensure_layout!(T, :g)
Td = parent(get_grid_data(T))                            # rank-local storage

T_max = reduce_scalar(reducer, maximum(abs, Td), MPI.MAX)
T_l2  = sqrt(reduce_scalar(reducer, sum(abs2, Td), MPI.SUM))
```

Tarang also provides whole-field reductions.

```julia
global_max(T)        # Float64, identical on every rank
global_sum(T)
integrate(T)         # quadrature-weighted domain integral

function total_energy(field)
    ensure_layout!(field, :g)
    return 0.5 * global_sum(field.dist, abs2.(parent(get_grid_data(field))))
end
```

### Reynolds Number

`reynolds_number(u, ν, L)` is built in. It is based on the **maximum** velocity
magnitude, `Re = max|u| · L / ν`, and reduces across ranks:

```julia
Re = reynolds_number(u, 0.05, 2pi)
```

### Nusselt Number

For thermal convection there is no built-in, so reduce explicitly:

```julia
function compute_nusselt(T::ScalarField, uz::ScalarField, L, kappa, dT)
    ensure_layout!(T, :g)
    ensure_layout!(uz, :g)
    Td  = parent(get_grid_data(T))
    uzd = parent(get_grid_data(uz))

    # Convective heat flux ⟨T·u_z⟩, averaged over the global grid
    r    = GlobalArrayReducer(T.dist.comm)
    npts = reduce_scalar(r, Float64(length(Td)), MPI.SUM)
    flux = reduce_scalar(r, sum(Td .* uzd), MPI.SUM) / npts

    # Nusselt = total flux / conductive flux, with dT the temperature difference
    return 1.0 + flux * L / (kappa * dT)
end

Nu = compute_nusselt(T, u.components[2], 2pi, 0.05, 1.0)
```

## Energy Spectra

`power_spectrum` bins scalar Fourier-mode power by wavenumber magnitude.
Every axis must be Fourier. The result contains `k`, `power`, `bin_counts`,
and `bin_edges`.

```julia
ps = power_spectrum(T)                  # T::ScalarField, every axis Fourier
ps.k                                    # bin centres: [0.5, 1.5, 2.5, ...]
ps.power                                # binned power
ps.bin_counts                           # modes per bin
```

For a `VectorField`, use the vector spectra, which return the same named fields.

```julia
es = energy_spectrum(u)                 # → (k, power, bin_counts, bin_edges)
en = enstrophy_spectrum(u)              # vorticity spectrum, same shape
```

Watch the return types of the related diagnostics: `kinetic_energy` returns the
*field* ½ρ|u|², not a number.

```julia
ke_field = kinetic_energy(u)            # ScalarField
ke_total = total_kinetic_energy(u)      # Float64
```

See the [Analysis API](../api/analysis.md#Spectral-Analysis) for options
(`max_wavenumber`, `radial_average`, binning).

## Time Series

### Storing Scalar Time Series

```julia
using DelimitedFiles

# Initialize storage
times = Float64[]
energies = Float64[]
nusselts = Float64[]

# Record diagnostics via a run! callback (Int interval = every N iterations;
# use a Float interval for every-Δt of sim-time).
# total_energy / compute_nusselt are the helpers defined under Global Diagnostics.
run!(solver; stop_iteration=40, progress=false,
     callbacks=[2 => function (s)
         push!(times, s.sim_time)
         push!(energies, total_energy(T))
         push!(nusselts, compute_nusselt(T, u.components[2], 2pi, 0.05, 1.0))
     end])

# Save to file (plain vectors → any format; here a CSV via the stdlib)
if dist.rank == 0
    writedlm("diagnostics.csv", [times energies nusselts], ',')
end
```

## Visualization Integration

`plot_1d`, `plot_2d`, `plot_vector_field`, and `plot_streamlines` prepare
plot data for a plotting backend. To plot the grid values directly, convert
them to an array. Under MPI each rank sees only its local slab.

```julia
ensure_layout!(T, :g)
data = Array(get_grid_data(T))    # dense (16, 16) Matrix{Float64}, ready to plot
```

`data'` is then the usual (x horizontal, z vertical) orientation for a `heatmap`.

## Checkpointing

Register a periodic checkpoint writer on the solver. Here Tarang writes every
100 iterations and once more at the final iteration.

```julia
add_checkpointer!(solver, Checkpointer("checkpoints/run1"; interval=100))
run!(solver; stop_iteration=250, checkpoint_at_end=true)
```

On a single CPU process or a single GPU, the writer saves iteration 100
to `checkpoints/run1.nc`, then replaces that file at iterations 200 and 250.
With multiple MPI ranks, each save replaces the rank files in the same
`checkpoints/run1/` directory. Keep those files together for pickup.
To retain earlier iterations as separate checkpoints, pass `overwrite=false`
to `Checkpointer`.

In a new process, reconstruct the same problem and solver. Registering the same
prefix lets `pickup=true` find iteration 250 and continue from step 251.
Open diagnostic handlers with `mode="append"` to retain existing records.
If diagnostics extend beyond the checkpoint, Tarang resumes writing after
the last committed iteration and simulation time.

```julia
add_checkpointer!(solver, Checkpointer("checkpoints/run1"; interval=100))
run!(solver; pickup=true, stop_iteration=500)
```

For a one-off save use `save_state(solver, path)`; restore it with
`load_state!(solver, path)`. See [Checkpoint and restart](../api/io.md#Checkpoint-and-restart)
for supported solver state, MPI layouts, and the runnable two-process example.

`load_state!` updates the integrator's live fields in `solver.state`. The
original problem fields share that storage after stepping, so writing through
a field handle also changes the state that will advance on the next step.

## Complete Example

```julia
using Tarang
using MPI
using Printf

MPI.Init()
rank = MPI.Comm_rank(MPI.COMM_WORLD)

# Setup
coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=16, bounds=(0.0, 2pi), dealias=3/2)
zbasis = RealFourier(coords["z"]; size=16, bounds=(0.0, 2pi), dealias=3/2)
domain = Domain(dist, (xbasis, zbasis))

T = ScalarField(domain, "T")
u = VectorField(domain, "u")

problem = InitialValueProblem([T, u])
add_parameters!(problem, kappa=0.05, nu=0.05)
add_equation!(problem, "∂t(T) - kappa*lap(T) = -u⋅∇(T)")
add_equation!(problem, "∂t(u) - nu*lap(u) = 0")

xg, zg = local_grids(dist, xbasis, zbasis)
ensure_layout!(T, :g); get_grid_data(T) .= sin.(xg) .* cos.(zg'); ensure_layout!(T, :c)
ux, uz = u.components
ensure_layout!(ux, :g); get_grid_data(ux) .= 0.5;             ensure_layout!(ux, :c)
ensure_layout!(uz, :g); get_grid_data(uz) .= 0.2 .* sin.(xg); ensure_layout!(uz, :c)

# Create solver
solver = InitialValueSolver(problem, RK222(); dt=1e-3)

# CFL — takes the SOLVER, not the problem
cfl = CFL(solver; initial_dt=1e-3, safety=0.5, max_dt=0.01)
add_velocity!(cfl, u)

# Output handler — pass the SOLVER so the handler auto-registers and `run!`
# processes it at its `sim_dt` cadence (no manual `process!` in the loop). No
# `vars` Dict needed: T is a problem variable, already in the solver namespace.
handler = add_file_handler("output/snapshots", solver; parallel="gather", sim_dt=0.1, max_writes=100)
add_task!(handler, T; name="temperature")            # field snapshot
add_mean_task!(handler, T; dims=1, name="T_mean")    # x-averaged profile

# Diagnostics storage (time series accumulated in a callback)
times, max_T = Float64[], Float64[]

# run! drives the whole loop: CFL-adaptive dt, auto-writes the registered handler,
# runs callbacks, and closes the handler at the end. A Float callback interval
# (0.1) fires every 0.1 sim-time units; an Int interval fires every N iterations.
# global_max is MPI-reduced, so the value is identical on every rank.
run!(solver; stop_time=1.0, cfl=cfl, progress=false,
     callbacks=[0.1 => function (s)
         push!(times, s.sim_time)
         push!(max_T, global_max(T))
         rank == 0 && @printf("t = %.3f, max|T| = %.6e\n", s.sim_time, max_T[end])
     end])

MPI.Finalize()
```

## See Also

- [Analysis API](../api/analysis.md): Full API reference
- [I/O API](../api/io.md): NetCDF output documentation
- [Parallelism](../pages/parallelism.md): Parallel I/O configuration

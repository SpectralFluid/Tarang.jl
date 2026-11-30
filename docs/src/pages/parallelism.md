# Parallelism

Tarang.jl supports CPU threads for independent local operations and MPI for
distributed-memory parallelism.

## CPU threads

Start Julia with multiple worker threads; an additional interactive thread pool
can be enabled with `--threads=4,1`:

```bash
julia --threads=4,1 --project=. simulation.jl
```

Independent Fourier derivative evaluations use task-local result pools and
exclusive reusable FFT scratch. Concurrent calls to shared `BlockDiagonalSolver`
and `SPQRSolver` factors check out separate solve workspaces, including when tasks
use different Julia thread pools. Give each call its own input/output fields or
arrays. This does not permit simultaneous mutation or stepping of the same field
or solver.

These paths are covered by the CPU concurrency regressions in the
[default test suite](testing.md). MPI collectives still require matching calls
from all ranks; adding Julia threads does not change that requirement.

Runge–Kutta and multistep subproblem steppers can also solve independent Fourier
modes concurrently within each CPU rank. Each worker owns its mode's RHS, result,
and factor workspace. Boundary evaluation, factor construction, field writes,
and MPI layout changes remain on the coordinating task.

```julia
solver = InitialValueSolver(problem, RK222(); threaded_modes=true)
```

The default, `threaded_modes=nothing`, enables workers only when enough local
modes and matrix work are available, Julia has multiple default-pool threads,
BLAS uses one thread, and the solver uses a supported built-in matrix solver.
Use `false` to disable this phase, or `true` to bypass the automatic thresholds
when benchmarking; a custom matrix solver must then support concurrent solves
on separate factor instances. CPU execution, at least two local modes, and
multiple Julia threads are still required. This setting applies
to the subproblem steppers; pure-Fourier diagonal steppers have a different solve
path. Set BLAS/FFTW thread counts before stepping, and keep ranks times threads
within the allocated CPU budget.

Compatible CPU/MPI RHS fields are transformed together before mode solves.
Packing fields into a local batch dimension lets each pencil exchange carry
several fields in one collective. Plans and scratch are cached by domain, dtype,
and batch width; mixed Fourier–Chebyshev transforms keep their coupled-axis
normalization and solve-layout transposes. Scaled fields and unsupported layouts
continue through the individual transform path. For comparisons, configure every
rank identically before stepping:

```julia
Tarang.set_group_transforms!(true; max_batch_size=32) # default
Tarang.set_group_transforms!(false)                 # individual transforms
```

Distributed mean, variance, and RMS output reductions combine the ranks'
local statistics into one MPI collective per statistic. Boundary plane
FFTs are also shared across local modes until the boundary values are refreshed.

## MPI Basics

### Initialization

```julia
using MPI
using Tarang

MPI.Initialized() || MPI.Init()

# Get process info
rank = MPI.Comm_rank(MPI.COMM_WORLD)
nprocs = MPI.Comm_size(MPI.COMM_WORLD)

# Your simulation code here
# ...

# If your application finalizes MPI explicitly, close its distributors first.
MPI.Finalized() || MPI.Finalize()
```

Loading Tarang normally initializes MPI. Setting `TARANG_USE_MPI=0` skips
that startup call. A distributor still initializes MPI if necessary.

### Running with MPI

```bash
# Run with 4 processes
mpiexecjl --project=. -n 4 julia simulation.jl

# With thread control
export OMP_NUM_THREADS=1
mpiexecjl --project=. -n 4 julia simulation.jl
```

## Process Mesh

The distributor organizes MPI processes into a mesh. With the default CPU
backend, PencilFFTs requires at least one local axis per transform stage.
A 2D grid uses a slab mesh. A 3D grid accepts either a slab or a pencil mesh.

```julia
# 2D domain -> 1D mesh
coords = CartesianCoordinates("x", "y")
dist = Distributor(coords; mesh=(4,))          # 4 processes

# 3D domain -> 2D mesh
coords = CartesianCoordinates("x", "y", "z")
dist = Distributor(coords; mesh=(2, 2))        # 4 processes
```

In practice, **omit `mesh=`**. The auto-generated mesh already follows the rule: a 2D domain
gets `(nprocs,)`, a 3D domain gets a balanced 2D mesh (`(2,2)` at 4 processes, `(2,4)` at 8).

```julia
dist = Distributor(coords; dtype=Float64, device=CPU())   # mesh chosen for you
dist.mesh    # (4,) for a 2D domain on 4 ranks; (2, 2) for a 3D domain on 4 ranks
```

### Mesh Guidelines

| Processes | 2D domain (1D mesh) | 3D domain (2D mesh) |
|-----------|---------------------|---------------------|
| 4 | (4,) | (2, 2) |
| 8 | (8,) | (2, 4) |
| 16 | (16,) | (4, 4) |
| 64 | (64,) | (8, 8) |

Each row shows the automatic choice. For example, on four ranks a 3D grid
also accepts `mesh=(4,)`, which splits the last grid axis into four slabs.
The product of the mesh entries must match the communicator size. A 2D
spectral domain rejects `mesh=(2, 2)` because both axes would be split.

## Domain Decomposition

### Pencil Decomposition

Tarang uses PencilArrays/PencilFFTs. The **trailing** axes are decomposed; the leading axis
stays local. A 2D domain is therefore cut into slabs:

```
2D domain (32×32) decomposed across 4 processes:

Full Domain:        Decomposed (mesh = (4,)):
┌─────────────┐     ┌──────┬──────┬──────┬──────┐
│             │     │      │      │      │      │
│    32×32    │     │  P0  │  P1  │  P2  │  P3  │
│             │     │ 32×8 │ 32×8 │ 32×8 │ 32×8 │
└─────────────┘     └──────┴──────┴──────┴──────┘
                       y is split, x stays local
```

A 3D domain with the default mesh has the last two grid axes split into
pencils. Spectral coefficients can have a different decomposition and a
different physical storage order. Use `PencilArrays.range_local` on the
array in the layout you are inspecting.

### Explicit transposes

CUDA and ROCm distributed fields use Tarang's explicit transpose backend.
Its grid layout distributes the **leading** axes. For a 3D grid on
`mesh=(Px, Py)`, each rank owns a block in `x` and `y` and a complete
`z` column. A transform exchanges data to make each transform axis local
in turn and returns coefficients to the original block decomposition.
Metal fields run on a single MPI rank. The examples below use CPU PencilArrays.

### Local vs Global

```julia
# Local data on this process
ensure_layout!(u, :g)
local_data = get_grid_data(u)     # a PencilArray when nprocs > 1
local_size = size(local_data)     # e.g. (32, 8) at np=4 on a 32×32 grid

# Global size — bases expose their metadata under `.meta`
global_size = (bx.meta.size, by.meta.size)     # (32, 32)

# This rank's global index range on an axis (a UnitRange, not a start index)
local_range = Tarang.local_indices(dist, 2, by.meta.size)   # rank 2 of 4 -> 17:24

# Same information straight from PencilArrays
using PencilArrays
PencilArrays.range_local(local_data)    # rank 2 of 4 -> (1:32, 17:24)
parent(local_data)                      # the raw local storage array
```

Grid coordinates come from `local_grids`, which returns **this rank's** slice of each axis,
so the same code is correct serially and in parallel:

```julia
xg, yg = local_grids(dist, bx, by)
ensure_layout!(u, :g)
get_grid_data(u) .= sin.(xg) .* cos.(yg')
ensure_layout!(u, :c)
```

`set!(u, (x, y) -> sin(x) * cos(y))` evaluates the initializer on each rank's local
grid and copies the result to the field's device.

### Restrictions under MPI

Distributed runs are more constrained than serial ones:

1. **A Chebyshev axis must come first.** PencilArrays decomposes the trailing axes, and a
   Chebyshev axis cannot be split (its DCT needs the whole axis on each rank). Put the
   Chebyshev basis before the Fourier bases — and order the coordinates the same way.

   ```julia
   coords = CartesianCoordinates("z", "x")
   dist   = Distributor(coords; dtype=Float64, device=CPU())
   zb     = ChebyshevT(coords["z"]; size=12, bounds=(0.0, 1.0))
   xb     = RealFourier(coords["x"]; size=16, bounds=(0.0, 2π))
   domain = Domain(dist, (zb, xb))       # Chebyshev FIRST
   ```

   Chebyshev last raises a clear error rather than silently producing a wrong answer.

2. **Use the appropriate RHS evaluator.** The default compiled MPI path
   handles explicit Fourier derivatives such as `-b*∂x(b)`. An explicit
   Chebyshev derivative requires `rhs_fallback=:interpreted` at solver
   construction. For a scalar Laplacian, the interpreted evaluator can
   differentiate along the whole Chebyshev axis in grid space. A linear
   diffusion term can also go on the implicit side.

3. **Per-Fourier-mode tau fields do not work**, since they require the Fourier axis first.
   Use tau fields with no bases (`ScalarField(dist, "tau1", (), Float64)`).

## Communication Patterns

### Automatic Communication

Communication happens automatically during:

1. **Layout transforms**: Grid ↔ Spectral
2. **Global reductions**: `global_sum`, `global_max`, `global_min`, `global_mean`, `integrate`
3. **File I/O**: per-rank writes, plus the manifest/merge step

### Manual Communication

Use the exported helpers — they already perform the collective correctly:

```julia
ensure_layout!(u, :g)
gmax = global_max(u)     # same value on every rank
gmin = global_min(u)
gsum = global_sum(u)
gmean = global_mean(u)
total = integrate(u)     # quadrature-weighted domain integral
```

For a manual reduction, use the **local storage** of the grid-space
`PencilArray` and the field's communicator:

```julia
gd = grid_data!(u)   # PencilArray under CPU MPI

local_max = maximum(abs, parent(gd); init=0.0)
global_max_val = MPI.Allreduce(local_max, MPI.MAX, u.dist.comm)

local_sum = sum(parent(gd))
global_sum_val = MPI.Allreduce(local_sum, MPI.SUM, u.dist.comm)
```

!!! warning "Never Allreduce a whole-PencilArray reduction"
    `sum`/`maximum`/`minimum` applied to a `PencilArray` are **already collective** — they
    Allreduce internally and return the global value. Wrapping them in another `MPI.Allreduce`
    double-reduces (a sum comes out `nprocs`× too large). On Apple Silicon, `sum(gd)` on a
    PencilArray does not even run: *"User-defined reduction operators are currently not
    supported on non-Intel architectures"*. Always reduce `parent(gd)`, or use the helpers above.

## Output Strategies

For an MPI restart, register a `Checkpointer`. By default, each save replaces
the checkpoint in the same directory, with one NetCDF file per rank. Pass the
directory to `pickup` to read the rank files directly. Use `overwrite=false`
to keep a directory for each saved iteration. See [Checkpoint and restart](../api/io.md#Checkpoint-and-restart).

### NetCDF File Handler

Under MPI, `add_file_handler` writes **one file per rank**, each holding that rank's local
slab — there is no gather to rank 0. Passing the handler a solver auto-registers it, so
`run!` processes it every step:

```julia
h = add_file_handler("snapshots", solver; iter=5, max_writes=10)
add_task!(h, u; name="u")
run!(solver; stop_iteration=10, progress=false)
```

At 2 ranks this writes `snapshots/snapshots_s1/snapshots_s1_p0.nc` and
`snapshots/snapshots_s1/snapshots_s1_p1.nc`. The data lives in NetCDF-4 groups, so read it
with the group helpers (on a 32×32 grid at np=2, rank 0's file holds `(nwrites, 32, 16)` —
its slab, not the global array):

```julia
f = "snapshots/snapshots_s1/snapshots_s1_p0.nc"
Tarang.group_variable_names(f, "vars")   # ["u"]
Tarang.group_ncread(f, "vars", "u")      # (nwrites, 32, 16) at np=2
```

**Pros**: scalable, no rank-0 memory limit
**Cons**: post-processing needed to stitch the ranks together

### Virtual Mode

`VirtualFileHandler` writes per-rank files *plus* a rank-0 manifest recording each slab's
global offsets, which `merge_virtual!` uses to reconstruct the global array offline. It is
driven manually (it is not accepted by `run!`'s `outputs=`):

```julia
vfh = VirtualFileHandler(outdir, "virt"; comm=MPI.COMM_WORLD, cadence=5)
add_task!(vfh, u; name="u")

wall0 = time()
solver.stop_iteration = 10
while proceed(solver)
    step!(solver)
    Tarang.process!(vfh, solver, time() - wall0, solver.sim_time, solver.iteration)
end

# Post-processing (rank 0): stitch the per-rank slabs back into the global array
if rank == 0
    merged = merge_virtual!(vfh; set_num=1)   # -> virt_s1_merged.nc, u has the global shape
end
```

**Pros**: scalable parallel I/O, reconstruction metadata included
**Cons**: an extra merge step

## Performance Optimization

### Load Balance

Ensure even distribution:

```julia
# Good: Global size divisible by mesh
N = 256  # 256 / 4 = 64 per process
mesh = (4,)

# Bad: Uneven distribution
N = 250  # Runs, but some ranks get more points than others
```

Uneven splits are legal — a 30-point axis across 4 ranks is spread 7/8/7/8 — but the fullest
rank sets the pace of every transpose.

### Communication Minimization

```julia
# Minimize layout transforms
ensure_layout!(u, :g)
# Do all grid-space operations
# Then transform once
ensure_layout!(u, :c)
```

Distributed grid-to-coefficient transforms can require multiple pencil
exchanges. Keep successive grid-space operations in the same layout to avoid
repeating those exchanges.

### FFT Plans

Transform plans belong to each distributor and are reused for fields with
the same domain and element type. Different domains and element types may
need separate plans. Construct domains and fields in the same order across
participating ranks because MPI planning is collective. Call `close(dist)`
on every rank when finished to release its owned communicators before finalizing MPI.

## Troubleshooting

### Common Issues

**Deadlock**: All processes must call MPI functions together

```julia
# Bad - only rank 0 calls
if rank == 0
    MPI.Barrier(MPI.COMM_WORLD)
end

# Good - all ranks call
MPI.Barrier(MPI.COMM_WORLD)
if rank == 0
    # Only rank 0 does work
end
```

The same trap applies to the collective reductions above: `global_max(u)` and friends must be
called on **every** rank, never inside an `if rank == 0` block.

**Memory errors**: Each process memory limited

```julia
# Estimate memory per process
memory = total_points * bytes_per_point / nprocs
```

### Debugging

```julia
# Print from specific rank
if rank == 0
    println("Debug info...")
end

# Print from all ranks (with ordering)
for r in 0:nprocs-1
    if rank == r
        println("Rank $r: ", size(get_grid_data(u)))
    end
    MPI.Barrier(MPI.COMM_WORLD)
end
```

## See Also

- [Coordinates](coordinates.md): Distributor setup
- [Domains](domains.md): Domain decomposition
- [Running with MPI](../getting_started/running_with_mpi.md): Getting started

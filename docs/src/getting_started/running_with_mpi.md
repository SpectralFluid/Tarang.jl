# [Running with MPI](@id running-with-mpi)

Launch one Julia process per MPI rank and match the process count to the distributor's mesh.

## Basic MPI Execution

### Running a Script

On Unix, macOS, or WSL, run a script with MPI.jl's project-aware launcher.
[Launcher installation](installation.md)

```bash
mpiexecjl --project=. -n 4 julia your_script.jl
```

Here `-n 4` starts four ranks.

On native Windows, save this Julia launcher as `launch_mpi.jl`.

```julia
using MPI
run(`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=. your_script.jl`)
```

Run that launcher with `julia --project=. launch_mpi.jl`. When MPI.jl is
explicitly configured for Microsoft MPI, the matching `mpiexec.exe` can also
launch the script directly.

### Process Mesh Configuration

The default CPU backend (PencilArrays/PencilFFTs) distributes the trailing
`length(mesh)` axes and keeps at least one transform axis local. Use a slab
in 2D. In 3D a slab splits the last axis and a pencil splits the last two.
[Other transpose backends](../pages/parallelism.md#Domain-Decomposition)

```julia
# 2D domain, 4 processes: slab decomposition (one axis split, one axis local)
dist = Distributor(coords; mesh=(4,))

# 3D domain, 4 processes: pencil decomposition (two axes split, one axis local)
dist = Distributor(coords; mesh=(2, 2))

# Best default: omit `mesh` entirely and let Tarang pick
dist = Distributor(coords)     # 2D -> (nprocs,) ;  3D -> a 2D pencil mesh
```

On a 2D domain, `(4, 1)` and `(1, 4)` normalize to `(4,)`. Two non-unit mesh
dimensions would split both spectral axes.

```julia
dist = Distributor(coords; mesh=(2, 2))   # allowed for data distribution
# Building a 2D spectral domain with this distributor raises an ArgumentError.
```

!!! tip "Matching Process Count"
    `prod(mesh)` must equal the number of MPI processes:
    ```julia
    mesh=(4,)     # 2D domain, requires 4 MPI ranks
    mesh=(16,)    # 2D domain, requires 16 MPI ranks
    mesh=(4, 2)   # 3D domain, requires 8 MPI ranks
    mesh=(4, 4)   # 3D domain, requires 16 MPI ranks
    ```

## Process Mesh Strategies

### 2D Problems

A 2D slab distributes the last axis across all ranks.

```julia
mesh=(8,)     # 8 processes, last axis split 8 ways
mesh=(16,)    # 16 processes
```

For even work per rank, choose a rank count that divides the last axis length.
An uneven split differs by at most one plane per rank (e.g. `2, 3, 2, 3` for 10 planes).

### 3D Problems

The default 3D mesh distributes the last two axes. An explicit slab mesh
distributes only the last axis.

```julia
# Square pencil mesh (for isotropic domains)
mesh=(8, 8)     # 64 processes

# Anisotropic mesh
mesh=(16, 4)    # 64 processes

# Slab mesh
mesh=(64,)      # 64 processes, last axis split
```

**Rule of thumb**: match the mesh aspect ratio to the sizes of the two decomposed (trailing)
axes, so each rank's block is roughly cubic.

## Which Basis Layouts Work Under MPI

### Pure Fourier in 2D and 3D

```julia
coords = CartesianCoordinates("x", "y")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xb = RealFourier(coords["x"]; size=32, bounds=(0.0, 2π))
yb = RealFourier(coords["y"]; size=32, bounds=(0.0, 2π))
dom = Domain(dist, (xb, yb))          # decomposed on y
```

### Mixed Chebyshev–Fourier domains

Put the Chebyshev axis first. Its local FFTW cosine transform needs the
entire axis on each rank. PencilArrays distributes the trailing Fourier axes.

```julia
coords = CartesianCoordinates("z", "x")            # note the coordinate order too
dist   = Distributor(coords; dtype=Float64, device=CPU())
zb = ChebyshevT(coords["z"];  size=12, bounds=(0.0, 1.0))
xb = RealFourier(coords["x"]; size=16, bounds=(0.0, 2π))
domain = Domain(dist, (zb, xb))                    # Chebyshev FIRST
```

Domain construction reports the offending axis if a trailing mesh dimension
would split the Chebyshev grid.

!!! note "Distributed channels"
    `ChannelDomain` and `ChannelDomain3D` place Chebyshev last. Construct
    `Domain` with Chebyshev first for MPI.

This diffusion problem runs on one, two, or four ranks.

```julia
b    = ScalarField(domain, "b")
tau1 = ScalarField(dist, "tau1", (), Float64)   # under MPI, tau fields carry NO bases
tau2 = ScalarField(dist, "tau2", (), Float64)

ez, ex   = unit_vector_fields(coords, dist)     # coords are ("z","x") => ez is first
τ_lift(A) = lift(A, derivative_basis(zb, 1), -1)
grad_b    = grad(b) + ez * τ_lift(tau1)

problem = InitialValueProblem([b, tau1, tau2])
add_parameters!(problem, kappa=0.1, ez=ez, grad_b=grad_b, τ_lift=τ_lift)
add_equation!(problem, "∂t(b) - kappa*div(grad_b) + τ_lift(tau2) = 0")
add_bc!(problem, "b(z=0) = 0")
add_bc!(problem, "b(z=1) = 0")

solver = InitialValueSolver(problem, RK222(); dt=1e-3)

zg, xg = local_grids(dist, zb, xb)              # per-rank LOCAL grids
ensure_layout!(b, :g)
get_grid_data(b) .= sin.(π .* zg) .* (1 .+ 0.5 .* cos.(2 .* xg'))
ensure_layout!(b, :c)

run!(solver; stop_iteration=20, progress=false)
```

Per-Fourier-mode tau fields (`ScalarField(dist, "tau", (xbasis,), Float64)`) only work with the
Fourier axis first, which MPI forbids — under MPI use bases-free `()` tau fields and accept
boundary enforcement at ~1e-6 instead of machine precision.

## What Is Not Supported Under MPI

| Not supported | Message / behaviour | Do this instead |
|---|---|---|
| **1D domains** | `MPI parallelization is not supported for 1D problems. 1D FFT requires global data access.` | Run 1D problems serially. |
| **Pure-Chebyshev domains** | `MPI parallelization is not supported for pure Chebyshev domains.` | Needs at least one Fourier axis to decompose; run serially. |
| **Chebyshev axis not first** | The "Reorder your bases" error above. | Put the Chebyshev axis first. |
| **Mesh leaves no local spectral axis** | Domain construction raises an `ArgumentError` about the process-mesh dimensionality. | Omit `mesh` or use a lower-dimensional mesh. |
| **Resolution-changing `set_scales!`, `preset_scales!`, or `change_scales!`** | The operation throws before changing field metadata or storage; distributed transform plans have a fixed global shape. | Construct the field/domain at the required basis resolution. For nonlinear terms, use Tarang's automatic distributed padded dealiasing path. |
| **Legendre, ChebyshevU or other Jacobi bases as distributed coupled axes** | MPI transform planning rejects these basis types. | Use a mixed `ChebyshevT`–Fourier domain or run those bases in serial. |

On a Chebyshev-first domain, a linear implicit Chebyshev derivative and an
explicit Fourier derivative such as `-b*∂x(b)` work with the default solver.
An explicit Chebyshev derivative requires the interpreted RHS because the
coefficient pencil splits that axis. The default MPI solver rejects uncompiled
terms at construction. For example, `dt(q) = nu*lap(q)` can use
`InitialValueSolver(problem, RK222(); dt=1e-4, rhs_fallback=:interpreted)`
to evaluate derivatives on a grid pencil that holds the full Chebyshev axis.

## Setting Initial Conditions in Parallel

`set!(u, (x, y) -> sin(x) * cos(y))` evaluates the function at each rank's local
coordinates. Use `local_grids` when you also need the coordinate vectors:

```julia
xg, yg = local_grids(dist, xb, yb)
ensure_layout!(u, :g)
get_grid_data(u) .= sin.(xg) .* cos.(yg')     # correct at any process count
ensure_layout!(u, :c)
```

`set!(field, ::Number)` and `fill_random!(field, "g"; seed=..., scale=...)` are safe distributed.

## Environment Variables

### Thread Control

With multiple ranks Tarang defaults to one FFTW thread per rank. Limit BLAS
and OpenMP threads to avoid oversubscribing cores.

```bash
export OMP_NUM_THREADS=1
mpiexecjl --project=. -n 8 julia script.jl
```

To allocate more FFTW threads per rank, set `TARANG_FFTW_THREADS`.

```bash
export TARANG_FFTW_THREADS=4     # 4 FFTW threads per rank
mpiexecjl --project=. -n 2 julia script.jl
```

### Other Useful Variables

```bash
# Tarang logging, read at `using Tarang` time
export TARANG_LOG_LEVEL=DEBUG      # TRACE, DEBUG, INFO, NOTICE, WARN, ERROR
export TARANG_LOG_FILE=tarang.log  # optional log file
```

## HPC Cluster Execution

### SLURM

```bash
#!/bin/bash
#SBATCH --job-name=tarang_sim
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=32
#SBATCH --time=24:00:00
#SBATCH --partition=compute

# Load modules
module load julia/1.10
module load openmpi/4.1

# Set environment
export OMP_NUM_THREADS=1
export JULIA_NUM_THREADS=1

# Calculate total tasks
NTASKS=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))

# Run simulation
srun -n $NTASKS julia --project=. simulation.jl
```

Submit with:
```bash
sbatch submit_tarang.sh
```

### PBS/Torque

```bash
#!/bin/bash
#PBS -N tarang_sim
#PBS -l nodes=4:ppn=32
#PBS -l walltime=24:00:00
#PBS -q batch

cd $PBS_O_WORKDIR

module load julia/1.10
module load openmpi/4.1

export OMP_NUM_THREADS=1

mpiexecjl --project=. julia simulation.jl
```

Submit with:
```bash
qsub submit_tarang.pbs
```

## Load Balancing

1. **Divide each distributed axis evenly** when possible. For a grid of size
   `(Nx, Ny, Nz)` on `mesh=(Py, Pz)`, check that `Py` divides `Ny` and `Pz` divides `Nz`.
2. **Compare candidate meshes** on the same problem to measure transpose and load-balancing costs.
3. **Consider memory**: each process needs enough RAM for its subdomain.

### Checking Load Distribution

Import MPI explicitly and inspect the local storage on each rank.

```julia
using Tarang, MPI

# webdocs-audit: skip - T is the distributed temperature field created by the simulation.
rank  = MPI.Comm_rank(MPI.COMM_WORLD)
nproc = MPI.Comm_size(MPI.COMM_WORLD)

local_size = size(parent(get_grid_data(T)))   # this rank's slab

println("Rank $rank/$nproc: local grid size = $local_size")
```

`parent(get_grid_data(T))` accesses local storage.
`PencilArrays.range_local(get_grid_data(T))` gives its global index ranges.

## Communication Patterns

### PencilArrays Transposes

- **FFTs**: May require transposes between different pencil orientations
- **Derivatives**: Computed in spectral space (minimal communication)
- **Nonlinear terms**: Evaluated in grid space (may require transforms)

### Reductions Are Already Collective

A reduction over an entire `PencilArray` performs an MPI collective. A second
`Allreduce` double-counts a sum. Some non-Intel systems reject user-defined
reductions. Use a Tarang helper or reduce `parent(array)` locally and perform
one explicit collective.

```julia
comm = u.dist.comm
gd   = grid_data!(u)

# Correct: reduce the local slab, then one collective
lmax = maximum(abs, parent(gd); init=0.0)
gmax = MPI.Allreduce(lmax, MPI.MAX, comm)

# Correct: Tarang's helpers already do exactly that
global_max(u)     # Float64
global_sum(u)     # Float64
integrate(u)      # Float64, quadrature-weighted

# WRONG: sum(gd) is itself an Allreduce -> nprocs× too large
MPI.Allreduce(sum(gd), MPI.SUM, comm)
```

Call `global_max`, `global_sum`, and `integrate` on every rank. Restrict only
the print or file write to rank zero.

## Performance Monitoring

### MPI Profiling

```bash
# With mpiP
mpiexecjl --project=. -n 8 julia script.jl

# With Intel MPI
export I_MPI_STATS=20
mpiexecjl --project=. -n 8 julia script.jl
```

### Tarang.jl Built-in Profiling

```julia
using Tarang

# Setup logging with MPI awareness
Tarang.setup_tarang_logging(
    level="INFO",
    filename="performance.log",
    mpi_aware=true,
    console=true
)
```

### Timing Critical Sections

```julia
using Printf, MPI

t_start = time()

# ... simulation code ...

t_end = time()
elapsed = t_end - t_start

if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    @printf "Total time: %.2f seconds\n" elapsed
end
```

## Debugging MPI Applications

### Running in Serial

```bash
julia --project=. script.jl  # No MPI launcher
```

The same script runs serially and in parallel — just omit `mesh=` and let the `Distributor`
size itself from the communicator:

```julia
dist = Distributor(coords)   # mesh = (1,) on 1 process, (nprocs,) under MPI
```

### MPI Debugging Tools

```bash
# With TotalView
mpiexecjl --project=. -tv -n 4 julia script.jl

# With DDT (ARM Forge)
ddt mpiexecjl --project=. -n 4 julia script.jl

# With gdb (attach to rank 0)
mpiexecjl --project=. -n 4 xterm -e gdb julia script.jl
```

### Rank-Specific Output

For a diagnostic on one rank, reduce its local slab via `parent`.

```julia
using Tarang, MPI

# webdocs-audit: skip - u is the distributed velocity field created by the simulation.
rank = MPI.Comm_rank(MPI.COMM_WORLD)
lmax = maximum(abs, parent(get_grid_data(u)))   # this rank's slab only

if rank == 0
    println("Debug: Rank 0 max|u| = ", lmax)
end

# Or print from every rank
println("Rank $rank: max|u| = $lmax")
```

## Common Issues and Solutions

### Deadlocks

All ranks in a communicator must reach the same collectives in the same order.

```julia
# All ranks must call collective operations
MPI.Barrier(MPI.COMM_WORLD)  # All ranks must call this
```

### Load Imbalance

Some ranks own an extra plane when the distributed axis does not divide evenly.
For equal local sizes, choose a rank count that divides that axis.

```julia
# 2D domain, trailing axis size 100
mesh=(8,)    # 100 = 12×8 + 4  -> four ranks carry 13 planes, four carry 12
mesh=(4,)    # 100 = 25×4      -> balanced
```

### Memory Issues

Reduce the resolution or add ranks to lower the memory required per rank.

```julia
# Reduce resolution
x_basis = RealFourier(coords["x"]; size=512, bounds=(0.0, 2π))  # was 1024

# Or use more processes to distribute memory (2D domain -> 1D mesh)
mesh=(16,)   # was (4,)
```

### Wrong Number of Processes

```
ERROR: ArgumentError: Mesh size 9 does not match number of processes 4
```

Match `mpiexecjl -n` to `prod(mesh)`.

```julia
mesh=(4, 2)  # 3D domain, requires 8 MPI ranks
```

### No local axis for the FFT

For example, constructing a 2D spectral domain on `mesh=(2, 2)` raises
`ArgumentError: Process-mesh dimensionality (2) must be less than spectral domain dimensionality (2)`.
PencilFFTs needs a whole local axis for each transform stage.

Use `mesh=(4,)` for four ranks in 2D, or omit `mesh` for automatic selection.

## Performance Tips

On multi-socket nodes:

```bash
# Bind processes to cores
mpiexecjl --project=. -n 16 --bind-to core julia script.jl

# Use one process per socket
mpiexecjl --project=. -n 2 --map-by socket julia script.jl
```

### Network Optimization

For InfiniBand or high-speed networks:

```bash
# Enable UCX (if available)
export OMPI_MCA_pml=ucx
export OMPI_MCA_osc=ucx

mpiexecjl --project=. -n 32 julia script.jl
```

## Benchmarking

From the repository root, run the CPU benchmark driver to compare a fixed
periodic advection–diffusion problem at one, two, and four MPI ranks:

```bash
julia --project=. scripts/benchmark_cpu_parallel.jl results/mpi
```

The driver warms up each solver, times the slowest rank, and writes
`results/mpi/summary.toml`. By default it compares final fields across runs.
Set `TARANG_BENCH_SHAPE` and `TARANG_BENCH_RANKS` to change the grid and rank counts.

### Weak Scaling

Keep the number of points per process constant while the total grows. With a slab mesh only the
trailing axis is split, so grow both axes and let the split absorb the extra ranks:

```julia
# 4 processes:  local slab 256×32   = 8192 points
mesh=(4,);  x_size=256;  z_size=128

# 16 processes: local slab 512×16   = 8192 points
mesh=(16,); x_size=512;  z_size=256

# 64 processes: local slab 1024×8   = 8192 points
mesh=(64,); x_size=1024; z_size=512
```

Ideal weak scaling: time remains constant.

### Strong Scaling

Keep total problem size constant, increase processes:

```julia
# All use: x_size=1024, z_size=512  (2D domain -> 1D mesh)
mesh=(4,)    # 4 processes,  local 1024×128
mesh=(8,)    # 8 processes,  local 1024×64
mesh=(16,)   # 16 processes, local 1024×32
```

Ideal strong scaling halves runtime when the rank count doubles.

See [Configuration](../pages/configuration.md) for runtime settings and
[Parallelism](../pages/parallelism.md) for the transpose implementations.

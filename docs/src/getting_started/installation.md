# Installation

Install [Julia 1.10 or later](https://julialang.org/downloads/). On Apple silicon,
choose the ARM64 build. Check your version with `julia --version`.

## Installing Tarang.jl

From Julia in your project environment, run

```julia
using Pkg
Pkg.add(url="https://github.com/SpectralFluid/Tarang.jl")
```

Tarang installs its numerical and MPI dependencies, including a portable MPI
runtime. Add packages your own script imports directly. The manual's examples
use the following packages.

```julia
using Pkg
Pkg.add(["FFTW", "KernelAbstractions", "MPI", "NetCDF", "PencilArrays"])
```

For GPU runs, install and load the backend for your hardware. Apple Metal
requires `Float32` and a single rank. [GPU computing](../pages/gpu_computing.md)
and the [Metal QG tutorial](../tutorials/qg_turbulence.md) cover backend setup.

### Development Installation

Run from a checkout to test local changes.

```bash
git clone https://github.com/SpectralFluid/Tarang.jl.git
cd Tarang.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

To use that checkout from another Julia environment, run

```julia
using Pkg
Pkg.develop(path="/path/to/Tarang.jl")
```

## Configuring MPI

On Unix, macOS, or WSL, install the project-aware launcher once.

```julia
using MPI
MPI.install_mpiexecjl()
```

Add the first Julia depot's `bin` directory (usually `~/.julia/bin`) to `PATH`.
Native Windows uses `MPI.mpiexec()` as shown below.

### Cluster or vendor MPI

Load the site's Julia and MPI modules before configuring MPI.jl. For example,

```bash
module load julia/1.10
module load openmpi/4.1
```

For a system Open MPI installation, use `sudo apt-get install openmpi-bin libopenmpi-dev`
on Ubuntu/Debian or `brew install open-mpi` on macOS. Native Windows can use
[Microsoft MPI](https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi).

```julia
using Pkg
Pkg.add("MPIPreferences")  # needed once in the active environment
using MPIPreferences
MPIPreferences.use_system_binary()
```

Restart Julia and run `using MPI; MPI.versioninfo()` to verify the library.
Use its matching launcher. On Slurm, a site using `srun` can set
`use_system_binary(mpiexec="srun")`. [MPI.jl configuration guide](https://juliaparallel.org/MPI.jl/stable/configuration/)

## Verification

Load `Tarang` and check the package version with `pkgversion(Tarang)`. To run
the package tests, use

```julia
using Pkg
Pkg.test("Tarang")
```

### Test a distributed domain

Save this script as `test_tarang.jl`.

```julia
using Tarang, MPI

MPI.Init()

rank = MPI.Comm_rank(MPI.COMM_WORLD)
size = MPI.Comm_size(MPI.COMM_WORLD)

if rank == 0
    println("Running Tarang on $size MPI processes")
end

# Put the bounded Chebyshev coordinate first for distributed mixed transforms
coords = CartesianCoordinates("z", "x")
dist = Distributor(coords; mesh=(size,), dtype=Float64, device=CPU())

x = RealFourier(coords["x"]; size=64, bounds=(0.0, 2π))
z = ChebyshevT(coords["z"]; size=32, bounds=(0.0, 1.0))

domain = Domain(dist, (z, x))

if rank == 0
    println("Successfully created domain!")
end

MPI.Finalize()
```

Launch it on four ranks on Unix, macOS, or WSL.

```bash
mpiexecjl --project=. -n 4 julia test_tarang.jl
```

On native Windows, save this launcher as `launch_test_tarang.jl` and run
`julia --project=. launch_test_tarang.jl`.

```julia
using MPI
run(`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=. test_tarang.jl`)
```

## Troubleshooting

| Symptom | Action |
|:---|:---|
| MPI.jl cannot load the system library | Run `using MPIPreferences; MPIPreferences.use_jll_binary()` and restart Julia to use the bundled MPI. |
| MPI version mismatch | Select the matching library and launcher with `MPIPreferences.use_system_binary(mpiexec="mpiexec")`, then restart Julia. |
| OpenMP thread warning | Set `OMP_NUM_THREADS=1` before launching MPI ranks. |
| FFTW planning error | Check transform dimensions and try `TARANG_FFTW_THREADS=1`. See [Configuration](../pages/configuration.md). |
| Missing NetCDF artifacts | In the active project, run `using Pkg; Pkg.instantiate(); Pkg.precompile()`. |

## Containers

This Dockerfile installs Tarang and binds MPI.jl to the container's Open MPI.

```dockerfile
FROM julia:1.10

RUN apt-get update && apt-get install -y \
    openmpi-bin \
    libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/*

RUN julia -e 'using Pkg; \
    Pkg.add("MPIPreferences"); \
    using MPIPreferences; \
    MPIPreferences.use_system_binary(); \
    Pkg.add(url="https://github.com/SpectralFluid/Tarang.jl"); \
    Pkg.add(["FFTW", "KernelAbstractions", "MPI", "NetCDF", "PencilArrays"]); \
    Pkg.precompile()'

WORKDIR /work
```

Continue with [First Steps](first_steps.md) or [Running with MPI](running_with_mpi.md).

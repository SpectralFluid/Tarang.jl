# Tarang.jl

```@raw html
<div class="hero-banner">
    <p style="margin: 0; color: white;">A spectral PDE solver for Julia</p>
</div>
```

[![Build status](https://github.com/SpectralFluid/Tarang.jl/workflows/CI/badge.svg)](https://github.com/SpectralFluid/Tarang.jl/actions)
[![Stable documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://spectralfluid.github.io/Tarang.jl/stable/)
[![MIT license](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/SpectralFluid/Tarang.jl/blob/main/LICENSE)

Write equations as strings and choose a Fourier or polynomial basis for each
coordinate. Run on a CPU, a supported GPU, or multiple MPI ranks.

## Quick Start

Install Tarang in Julia 1.10 or later.

```julia
using Pkg
Pkg.add(url="https://github.com/SpectralFluid/Tarang.jl")
```

### 1D Diffusion

Evolve a sine wave on a periodic interval with thermal diffusivity `kappa = 0.01`.

```julia
using Tarang

domain = PeriodicDomain(64)                     # 64-point periodic [0, 2π]
T = ScalarField(domain, "T")                    # Temperature field

problem = InitialValueProblem([T])
add_parameters!(problem, kappa=0.01)
add_equation!(problem, "∂t(T) - kappa*Δ(T) = 0")

set!(T, x -> sin(x))                            # Initial condition
solver = InitialValueSolver(problem, RK222(); dt=0.01)
run!(solver; stop_time=1.0)
```

At `t = 1`, the peak temperature agrees with the exact value `exp(-0.01) ≈ 0.99004983`
to a relative error of about `4e-12`.

### Suggested learning path

1. Follow [First Steps](getting_started/first_steps.md) to solve the 2D heat equation between a hot wall and a cold wall.
2. Add fluid motion in [Rayleigh–Bénard convection](tutorials/ivp_2d_rbc.md) and see how no-slip [boundary conditions](tutorials/boundary_conditions.md) constrain the velocity.
3. Use [Analysis and Output](tutorials/analysis_and_output.md) to track diagnostics, save NetCDF snapshots, and restart from a checkpoint.

## Problem Types

| To compute | Problem | Solver |
|:---|:---|:---|
| Evolution from an initial state | [`InitialValueProblem`](problems/initial_value.md) | `InitialValueSolver` |
| A steady linear solution | [`LinearBoundaryValueProblem`](problems/linear_boundary_value.md) | `BoundaryValueSolver` |
| A steady nonlinear solution | [`NonlinearBoundaryValueProblem`](problems/nonlinear_boundary_value.md) | `BoundaryValueSolver` |
| Eigenvalues and modes | [`EigenvalueProblem`](problems/eigenvalue.md) | `EigenvalueSolver` |

Use these full constructor names in place of the former `IVP`, `LBVP`, `NLBVP`, and `EVP` aliases.

## GPU Example

```julia
using Tarang, CUDA

domain = PeriodicDomain(128, 128; device=GPU(backend=:cuda), dtype=Float32)
field = ScalarField(domain, "u")
forward_transform!(field)   # Uses cuFFT automatically
```

For AMD, load `AMDGPU` and select `GPU(backend=:amdgpu)`. For Apple silicon,
load `Metal` and use `GPU(backend=:metal)` with `Float32` on one MPI rank.
[GPU computing](pages/gpu_computing.md) lists supported transforms and solves.

## Documentation

- [Installation](getting_started/installation.md) and [Running with MPI](getting_started/running_with_mpi.md) cover workstation and cluster setup.
- [Spectral bases](pages/bases.md) and [time steppers](pages/timesteppers.md#Where-each-scheme-runs) cover discretization and execution support.
- Browse the [example gallery](examples/gallery.md) or find a runnable file in the [script index](examples/index.md).

The [stable manual](https://spectralfluid.github.io/Tarang.jl/stable/) follows tagged releases.
The [development manual](https://spectralfluid.github.io/Tarang.jl/dev/) follows `main`.

## Citation

```bibtex
@software{tarang_jl,
  author = {Kar, Subhajit},
  title  = {Tarang.jl: A Spectral PDE Solver for Julia},
  url    = {https://github.com/SpectralFluid/Tarang.jl},
  year   = {2024}
}
```

Tarang.jl uses the [MIT license](https://github.com/SpectralFluid/Tarang.jl/blob/main/LICENSE).
See [Contributing](https://github.com/SpectralFluid/Tarang.jl/blob/main/CONTRIBUTING.md) for bug reports and pull requests.

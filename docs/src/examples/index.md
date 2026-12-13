# Example Scripts

Run these scripts from the root of a [Tarang.jl checkout](https://github.com/SpectralFluid/Tarang.jl/tree/main/examples).
For a short CPU example, solve the Lane–Emden equation and check the result
against the reference solution.

```bash
julia --project=. examples/bvp/lane_emden.jl
```

## Boundary value problems

| Script | What to look for |
|:---|:---|
| `examples/bvp/poisson.jl` | [2D Poisson](../tutorials/lbvp_2d_poisson.md) with different conditions at the two walls |
| `examples/bvp/lane_emden.jl` | [Newton iteration](../tutorials/nlbvp_lane_emden.md) for a nonlinear radial equation |

## Initial value problems

| Script | What to look for |
|:---|:---|
| `examples/ivp/checkpoint_restart.jl` | [Save and resume a heat equation](../api/io.md#Checkpoint-and-restart) in separate Julia processes |
| `examples/ivp/rayleigh_benard_2d.jl` | [Convection between plates](../tutorials/ivp_2d_rbc.md) with tau fields and adaptive timesteps |
| `examples/ivp/rotating_rayleigh_benard_3d.jl` | [Rotating convection](fluid_dynamics.md) with a third spatial dimension |
| `examples/ivp/forced_2d_turbulence.jl` | [Stochastic forcing](gallery.md#Forced-2D-Turbulence) on a ring of Fourier modes |
| `examples/ivp/QG_turbulence.jl` | Quasi-geostrophic potential vorticity on a periodic square |
| `examples/ivp/decaying_sqg.jl` | [Decaying surface turbulence](../tutorials/sqg_turbulence.md) from a prescribed buoyancy field |
| `examples/ivp/forced_sqg_turbulence.jl` | [Surface quasi-geostrophic dynamics](../tutorials/surface_dynamics.md) with forcing |
| `examples/ivp/rswm_exponential.jl` and `examples/ivp/rswm_butterworth.jl` | Compare two [temporal filters for rotating shallow water](../tutorials/rotating_shallow_water.md) |

## GPU examples

Use a Julia environment containing this checkout and the corresponding
[GPU package](../pages/gpu_computing.md).

| Script | Backend |
|:---|:---|
| `examples/gpu_example.jl` | CUDA |
| `examples/2d_decaying_turbulence_gpu.jl` | CUDA by default, or pass `--cpu` for a CPU run |
| `examples/ivp/decaying_qg_metal.jl` and `examples/ivp/forced_qg_metal.jl` | Apple Metal for the [barotropic QG simulations](../tutorials/qg_turbulence.md) |

Keep the scripts with their shared code when copying an example. The Metal
pair includes `examples/ivp/common/barotropic_qg_metal.jl`. Both shallow-water
scripts include `examples/ivp/common/shallow_water.jl` for halo exchange.

For shorter examples, see the [PDE gallery](gallery.md),
[portable kernels](kernel_operation.md), [GPU transform dispatch](gpu_fft_heuristics.md),
and [CUDA preconditioning](gpu_solvers_preconditioning.md).

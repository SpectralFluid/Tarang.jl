# Tutorials Overview

Start with [First Steps](../getting_started/first_steps.md) to solve the 2D heat
equation, or [choose a problem type](../pages/problems.md#Problem-Types) for a
minimal example of each solver.

## Time-dependent flows

| Tutorial | What you will compute |
|:---|:---|
| [2D Rayleigh–Bénard convection](ivp_2d_rbc.md) | Heat transport between rigid plates with adaptive time stepping |
| [3D Taylor–Green vortex](ivp_3d_turbulence.md) | Kinetic energy and enstrophy in a periodic flow |
| [Decaying and forced QG turbulence](qg_turbulence.md) | Potential vorticity and energy on Apple Metal |
| [Decaying SQG turbulence](sqg_turbulence.md) | Surface buoyancy and front strength during free decay |
| [Surface dynamics](surface_dynamics.md) | Surface quasi-geostrophic flow using fractional Laplacian inversion |
| [Rotating shallow water](rotating_shallow_water.md) | Separation of inertia–gravity waves from the mean flow |
| [Channel flow](../notebooks/channel_flow.md) | A velocity profile compared with the laminar Poiseuille solution |
| [Fluid dynamics examples](../examples/fluid_dynamics.md) | Shear flows, rotating convection, and turbulence |

## Steady states and stability

| Tutorial | What you will compute |
|:---|:---|
| [Linear boundary value problems](../problems/linear_boundary_value.md) | A 1D Poisson solution with an analytic check |
| [2D Poisson equation](lbvp_2d_poisson.md) | A steady field on a periodic strip with mixed wall conditions |
| [Nonlinear boundary value problems](../problems/nonlinear_boundary_value.md) | A steady solution by Newton iteration |
| [Lane–Emden equation](nlbvp_lane_emden.md) | A nonzero radial solution and its error under refinement |
| [Eigenvalue problems](../problems/eigenvalue.md) | Diffusion modes and their decay rates |
| [Stability analysis](eigenvalue_problems.md) | Growth rates of perturbations about a base flow |

## Techniques

- [Boundary conditions](boundary_conditions.md) and [custom operators](../pages/custom_operators.md)
- [Analysis and output](analysis_and_output.md) for diagnostics, snapshots, and checkpoints
- [Generalized quasi-linear approximation](../pages/gql_approximation.md) for spectral truncation of flow interactions
- [Running with MPI](../getting_started/running_with_mpi.md) and [performance tuning](../pages/optimization.md)

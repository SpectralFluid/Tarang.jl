# Architecture and Codebase Structure

Start with [`src/Tarang.jl`](../../src/Tarang.jl) to trace package loading.
To follow a PDE from equation strings to a solution, see
[Solver build and step path](#solver-build-and-step-path). Paths are
relative to the repository root unless a directory is specified.

## Package layout

| Directory | Where to start |
|:---|:---|
| `src/core/` | Fields, operators, problems, solvers, and time integration. `src/core/module_contracts.jl` declares shared abstract types and documents buffer ownership. |
| `src/tools/` | Utilities, matrix solvers, output, checkpoints, configuration, and temporal filters. |
| `src/extras/` | `src/extras/quick_domains.jl` provides domain constructors and problem helpers. `src/extras/flow_tools.jl` loads CFL control, spectra, QG, and boundary advection. `src/extras/plot_tools.jl` extracts plot data. |
| `src/api/` | Supported root exports and the modules that re-export them by topic. |
| `ext/` | Optional [GPU extensions](#gpu-ownership) and shared device code. |
| `examples/` | [Runnable scripts](../src/examples/index.md) for initial and boundary value problems and GPU computations. |
| `scripts/` | CPU and GPU benchmarks, NetCDF merging, visualization, and GPU test reporting. |
| `test/` | `test/file_lists.jl` selects cases for the [test runners](testing.md). |
| `docs/` | `docs/make.jl` builds the manual from `docs/src/`. Scripts in `docs/figures/` generate tutorial assets. |

### Package startup

`src/Tarang.jl` defines the root module and includes five files in order.

1. `src/dependencies.jl` imports the packages used by the implementation.
2. [`src/load_order.jl`](../../src/load_order.jl)
   includes the implementation in the stages below.
3. `src/public_api.jl` defines `@public_api` and loads the export declarations.
4. `src/api/namespaces.jl` loads the domain-specific API modules.
5. `src/runtime_init.jl` defines `__init__`. At runtime it initializes MPI
   when enabled, sets FFTW threads, reads configuration, and starts logging.
   GPU backends register when their extensions load.
   See [Startup settings](../src/pages/configuration.md#startup-settings).

## Dependency direction

The core, tools, and extras files share the `Tarang` module. Their loaders
interleave because earlier definitions are needed by later stages. For
example, matrix solvers load before solver construction, and NetCDF output
loads before the evaluator. Julia also permits a function body to call a
method defined later. `test/test_layering.jl` tracks these calls across
directories and checks for new dependencies on later stages.

| Order | Loader in `src/load_order.jl` | Definitions |
|---:|:---|:---|
| 1 | `src/core/load_contracts.jl` | Architectures and abstract interfaces |
| 2 | `src/tools/load_bootstrap.jl` | Utilities, exceptions, caches, dispatch, parsing |
| 3 | `src/core/load_fields.jl` | Coordinates, bases, distributor, domain, fields, pools, deferred operations, arithmetic |
| 4 | `src/core/load_problem_stack.jl` | Operators, transforms, boundary conditions, problems, subsystems, pencil and coefficient systems, linear algebra |
| 5 | `src/tools/load_matsolvers.jl` | Matrix solvers, including GPU and batched solvers |
| 6 | `src/core/load_solver_stack.jl` | Solvers, forcing, timesteppers, distributed GPU support, `TransposableField` |
| 7 | `src/tools/load_output.jl` | NetCDF group API and output handlers |
| 8 | `src/core/load_evaluation.jl` | Evaluator, reducers, nonlinear products |
| 9 | `src/tools/load_runtime.jl` | Configuration, arrays, parallel helpers, logging, progress, random arrays, NetCDF readers, checkpoints, temporal filters |
| 10 | `src/core/load_models.jl` | Large eddy simulation (LES) models |
| 11 | `src/extras/load_extras.jl` | Flow and plotting tools, domain constructors, and problem helpers |
| 12 | `src/tools/load_pretty_printing.jl` | Display methods |

## Public API boundary

The macro `@public_api` exports each name declared in `src/api/public/` and
records it in the supported API. Some implementation files still export
legacy names. Use the registry to check whether a root binding belongs to
the supported API.

```julia
using Tarang

@assert Tarang.is_public_api(:InitialValueSolver)
@assert Tarang.Fields.ScalarField === Tarang.ScalarField
Tarang.public_api_names()  # sorted list of supported names
```

The six modules in `src/api/namespaces.jl` re-export existing bindings.
`test/test_namespaces.jl` checks their identities and API membership.

| Module | Source | Example binding |
|:---|:---|:---|
| `Tarang.Fields` | `src/api/fields.jl` | `ScalarField` |
| `Tarang.Problems` | `src/api/problems.jl` | `add_equation!` |
| `Tarang.Solvers` | `src/api/solvers.jl` | `InitialValueSolver` |
| `Tarang.Timesteppers` | `src/api/timesteppers.jl` | `RK222` |
| `Tarang.TransformOps` | `src/api/transform_ops.jl` | `forward_transform!` |
| `Tarang.Output` | `src/api/output.jl` | `Checkpointer` |

Use `Tarang.TransformOps` for Tarang's transform API. The name
`Tarang.Transforms` already refers to a module imported from PencilFFTs.

## Fields and operators

Each entry point includes the files for one part of the implementation.

| To trace | Start here | Follow into |
|:---|:---|:---|
| Coordinates and domain geometry | `src/core/coords.jl`, `src/core/domain.jl` | `src/core/basis.jl` loads wavenumbers, basis operators, and product matrices from `src/core/basis/`. |
| Field storage and layout | `src/core/field.jl` | `src/core/field/types.jl` for storage, `src/core/field/field_data/` for buffers and scales, `src/core/field/field_layout/` for access and arithmetic |
| Transforms | `src/core/transforms.jl` | `src/core/transforms/` for layout rules, planning, Fourier and polynomial transforms, device dispatch, and distributed execution |
| Symbolic and Cartesian operators | `src/core/operators/core.jl`, `src/core/cartesian_operators.jl` | `src/core/operators/` for registration, derivatives, tensor operations, and matrix builders. `src/core/cartesian_operators/` implements Cartesian dispatch and evaluation. |
| Nonlinear products | `src/core/nonlinear.jl` | `src/core/nonlinear/` for evaluation, padding, and dealiasing |
| Boundary conditions | `src/core/boundary_conditions.jl` | `src/core/boundary_conditions/` for types and construction |
| Stochastic and deterministic forcing | `src/core/stochastic_forcing.jl` | `src/core/forcing/` for generation, application, and diagnostics |

A field's storage records which buffer is current. `grid_data!` and
`coeff_data!` transform as needed. To retain a snapshot across steps, copy
the data. The solver reuses storage and updates the field handles in
`problem.variables` after each successful step.

## Problem compilation lifecycle

`src/core/problems.jl` loads the problem types, parser, and matrix builders.
`src/core/problems/ir.jl` defines the intermediate representation and the
lifetime of compiled data.

| State | Owner | Contents |
|:---|:---|:---|
| Equation names | `problem.namespace` | Substitutions registered by `add_parameters!`, including coefficients and fields |
| Parameter dictionary | `problem.parameters` | Values stored by `set_parameter!` and compatibility entries |
| Parsed equations | `problem.equation_data` | One `EquationIR` per equation with `mass`, `linear`, `forcing`, `forcing_expr`, `lhs`, `equation_size`, and metadata |
| Solver artifacts | `problem.compiled` | A `CompiledProblem` with assembled matrices, subsystems, subproblems, coefficient system, and `RuntimeCacheContext` |

`EquationIR` also implements `AbstractDict{String,Any}`. A key such as `"M"`
always exists, even when `ir.mass === nothing`. Read the named field when
checking for a value. Similarly, read matrices and subproblems from
`problem.compiled`. Some entries in `problem.parameters` mirror them for
compatibility. `reset_compiled_problem!` clears the artifacts and caches.

## Solver build and step path

Start with `src/core/solvers.jl` for the list of solver files. The following
sequence traces an [initial value problem](../src/problems/initial_value.md).

1. **Construct the solver.** `src/core/solvers/types.jl` validates the problem,
   flattens its fields into solver state, selects a matrix solver, and calls
   `_assemble_ivp_geometry!`.
2. **Build the equations.** `src/core/problems/parsing.jl` checks the expressions.
   `src/core/problems/problem_matrices/build.jl` builds the equation data.
   When assembly is needed, `src/core/problems/problem_matrices/` builds the
   global mass and linear matrices. For coupled polynomial axes,
   `src/core/subsystems.jl` loads `src/core/subsystems/subproblem_build.jl`
   to assemble smaller systems for each Fourier mode.
3. **Record the result.** `src/core/solvers/execution_plan.jl` records the
   architecture, distribution, basis structure, and which systems were built.
   `src/core/solvers/lazy_rhs.jl` compiles the explicit right-hand side (RHS).
   The solver then prepares boundary values and checks algebraic constraints
   on paths without matrices.
4. **Advance one step.** `src/core/solvers/stepping.jl` calls the helpers in
   `src/core/solvers/runtime.jl` to check the grid, refresh time-dependent
   boundary data, and prepare timestepper state. `src/core/timesteppers/dispatch.jl`
   checks operator, forcing, and mass compatibility before dispatching the scheme.
5. **Commit the step.** The solver binds the public fields to the accepted
   state, advances the clock, and updates temporal filters. `step!` then checks
   scheduled checkpoints. In the `run!` loop, output handlers and callbacks
   run before that checkpoint check.

Pure Fourier GPU problems skip global CPU matrix assembly. MPI CPU solvers
also skip it for `RK222`, `RK443`, and `SBDF2` when every state field is
spatial and uses only Fourier bases on distributed pencils. Both paths still
parse and validate the equations. Inspect `solver.execution_plan` to see what
was assembled. The first query for an implicit linear term caches its answer
on that plan.

```text
EquationIR
    ├── Fourier, matrix-free  → field updates or diagonal solves
    ├── Fourier, assembled    → global matrices or per-mode multipliers
    └── Coupled axes          → subproblems grouped by Fourier mode
```

### Timestepper runtime paths

`src/core/timesteppers/core.jl` loads scheme definitions, state management,
and dispatch. `src/core/load_solver_stack.jl` then loads the local and batched
mode solvers. The files below are in `src/core/timesteppers/`.

| Execution path | Files | Selection |
|:---|:---|:---|
| Coupled subproblems | `step_subproblem_rk.jl`, `step_subproblem_multistep.jl` | IMEX Runge–Kutta (RK) or multistep solves along polynomial axes. `step_local_modes.jl` coordinates independent CPU mode solves within a rank. |
| Batched RK | `step_subproblem_rk_batched.jl` | Compatible single-rank Fourier–Chebyshev mode groups on CUDA and ROCm, or CPU with `batched_modes=true`. Other modes use individual solves. |
| Global matrices | `step_rk.jl`, `step_multistep.jl`, `step_global_matrix.jl`, `step_etd.jl` | Serial CPU systems without subproblems or a selected diagonal solve |
| Explicit fields | `step_rk.jl`, `step_multistep_field.jl`, `step_etd.jl` | GPU or MPI Fourier RK and multistep updates without an implicit term. Single-GPU ETD also supports this case. |
| Serial diagonal IMEX | `step_diagonal_imex.jl` | Fourier GPU solves or serial Fourier solves with an attached spectral operator. `RK111`, `RK222`, `RK443`, `RKSMR`, `RKGFY`, and `SBDF2` can use this path. |
| Distributed diagonal IMEX and ETD | `step_diagonal_imex.jl` | CPU MPI Fourier pencils with a compatible RK, SBDF2, or ETD scheme |

`step_selection.jl` declares scheme capabilities. `types.jl` defines
`RK443_IMEX` as an alias of `RK443`. `state.jl` manages accepted
history and reusable stage fields. `src/core/subsystems/subproblem_runtime.jl`
loads the per-mode data movement, RHS, and batching code. See
[Time Steppers](../src/pages/timesteppers.md#where-each-scheme-runs) for restrictions and
[Parallelism](../src/pages/parallelism.md) for threading and MPI layout choices.

### Grid changes

`src/core/field/field_data/scales.jl` implements `set_scales!`. A change to a
serial solution grid invalidates grid-dependent operators, even when the old
and new real Fourier grids have the same half-spectrum length.

- `_sync_ivp_geometry!` in `src/core/solvers/runtime.jl` rebuilds the execution
  and RHS plans, refreshes generated boundary coordinates, and starts new
  timestepper history at the current simulation time.
- `src/extras/flow_tools/cfl.jl` checks the solver's grid version so a CFL
  calculation sees the new grid even if output or checkpointing triggered
  the rebuild first.
- `_sync_bvp_geometry!` rebuilds boundary value matrices and invalidates
  factorizations before a new solve.

See [Field resolution](../src/pages/fields.md#field-resolution) for resizing restrictions.

### Steady and eigenvalue solves

`solve!` in `src/core/solvers/stepping.jl` dispatches by problem type.
`BoundaryValueSolver` uses a direct linear solve or Newton iteration.
`src/core/solvers/compiled_rhs.jl` contains expression evaluation and the
global Newton residual and Jacobian. `src/core/solvers/state_vectors.jl`
moves data between fields and coefficient vectors.

`EigenvalueSolver` solves the generalized eigenproblem for each active
subproblem and selects finite eigenvalues. MPI ranks exchange their local
spectra before selection. The global path uses Arpack when no active
subproblem is available. See [Eigenvalue Problems](../src/problems/eigenvalue.md).

## RHS execution policy

`src/core/solvers/rhs_runtime.jl` selects the compiled plan, its buffered
variant, or the interpreted evaluator in `src/core/timesteppers/state_utils.jl`.
The solver keyword `rhs_fallback=:auto` permits interpreted evaluation on
serial CPU and requires compilation on GPU and multi-rank MPI.

Use `rhs_fallback=:strict` to require compilation on serial CPU too.
GPU state rejects `:interpreted`. MPI allows explicit opt-in only for
supported cases and rejects interpreted all-Fourier execution.

## Output and checkpoint ownership

`src/core/evaluator.jl` defines `UnifiedEvaluator`, dictionary and virtual
file handlers, and global reducers. `src/core/solvers/types.jl` defines
`Checkpointer`. File formats and restart logic live in `src/tools/`.

| Layer | Files | Responsibility |
|---|---|---|
| Scheduled output | `netcdf_group_api.jl`, `netcdf_output.jl` | NetCDF groups, task scheduling, and host staging for writes |
| Reconstruction | `netcdf_merge.jl`, `netcdf_merge_layout.jl` | processor-file discovery, coverage validation, and spectral reconstruction |
| Slab I/O | `netcdf_slab_io.jl` | index-range intersections and local slab reads, without fields, solvers, or MPI collectives |
| Field persistence | `field_netcdf_io.jl` | field metadata, layouts, and redistribution across restart decompositions |
| Stochastic state | `stochastic_checkpoint.jl` | forcing configuration, private RNG state, cached draw, and update time |
| Solver restart | `solver_checkpoint.jl` | collective preflight, field restoration, simulation clock, and restartable timestepper checks |
| Scheduled checkpoints | `checkpoint_restart.jl` | fixed-path or numbered generation selection for `restart!` |
| Integrator history | `timestepper_checkpoint.jl` | accepted states, timesteps, tendencies, and checks for compatible model parameters and local mode layouts |
| Temporal filters | `filter_checkpoint.jl` | accumulators for the filters in `src/tools/temporal_filters/` |

For `add_mean_task!`, `add_slice_task!`, and `add_profile_task!`, edit
`src/tools/netcdf_output.jl`. `src/extras/analysis_tasks.jl` is a compatibility
file.

Restart validates metadata across processor files before installing the
restored fields. A checkpoint can still require fresh multistep history
after changing a deterministic forcing parameter. See
[Restart fidelity](../src/api/io.md#restart-fidelity).

## LES model ownership

`src/core/load_models.jl` loads `src/core/les_models.jl`, which owns the
`SmagorinskyModel` and `AMDModel` types, gradient validation, eddy viscosity and
diffusivity calculations, subgrid stress, and diagnostics. CPU and GPU
implementations broadcast the same scalar kernels over backend-specific arrays.

Callers supply grid-space gradients and apply the resulting stress to the RHS.
See [LES Models](../src/pages/les_models.md) for AMD gradient normalization and the full
variable-viscosity stress, and [Testing](testing.md) for CPU/JLArrays/CUDA coverage.

## GPU ownership

`Project.toml` declares three optional extensions. `src/core/architectures.jl`
defines the device interface and kernel launch API. Matrix solver selection
and workspaces live in `src/tools/matsolvers.jl`,
`src/tools/gpu_matsolvers.jl`, and `src/tools/batched_matsolvers.jl`.

| Trigger package | Extension | Backend implementation |
|:---|:---|:---|
| `CUDA` | `ext/TarangCUDAExt.jl` | `ext/cuda/` supplies CUDA arrays, cuFFT, batched matrix solves, and NCCL transposes. |
| `AMDGPU` | `ext/TarangAMDGPUExt.jl` | `ext/amdgpu/` supplies ROCArray support, ROCm solvers, and ROCm-aware MPI. |
| `Metal` | `ext/TarangMetalExt.jl` | The extension defines Metal device methods. `ext/metal/solvers.jl` implements single-precision LU with Metal Performance Shaders. |

All three extensions include resampling, Chebyshev derivatives, and mixed
transforms from `ext/gpu/`. AMDGPU and Metal share `ext/gpu/fft.jl`. CUDA and
AMDGPU share `ext/gpu/transpose.jl`. For supported combinations of precision,
basis, and device, see [GPU Computing](../src/pages/gpu_computing.md).

## MPI data movement

`src/core/distributor.jl` loads MPI setup, exchanges, and grouped transposes
from `src/core/distributor/`. `src/core/transposable_field.jl` loads buffer
management, packing, and synchronous and asynchronous exchanges from
`src/core/transpose/`. `src/core/gpu_distributed.jl` loads distributed FFTs,
staging, and NCCL support from `src/core/gpu_distributed/`.

Distributed FFTs communicate between ranks. A mixed Fourier–Chebyshev solve
can also require a transpose between FFT and solve layouts. The mode solves
themselves are rank-local. Keep collectives outside the per-mode loop so
all ranks enter them in the same order, even with different mode counts.
See [Running with MPI](../src/getting_started/running_with_mpi.md).

### Which axes are decomposed

Pass the field's dimensionality as `ndim`. A tangential tau field, for
example, can have fewer axes than `dist.dim`.

```julia
Tarang.decomposed_axes(dist, ndim)        # split grid axes, in ascending order
Tarang.mesh_axis_for(dist, ndim, axis)    # mesh index, or nothing for a local axis
```

PencilArrays splits the last `length(dist.mesh)` axes when the field has
enough dimensions. `TransposableField` splits up to two leading axes.
`src/core/distributor/core.jl` defines both conventions.
`test/test_decomposition_convention.jl` checks for duplicate axis arithmetic.

## Extension checklist

1. Add the implementation to the corresponding loader. Use abstract
   interfaces for device code and leave vendor imports in `ext/`.
2. Keep compiled data in `CompiledProblem`, `RuntimeCacheContext`, or a
   typed subsystem cache. Follow the buffer lifetime rules in
   `src/core/module_contracts.jl`.
3. For a new RHS operator, cover lazy evaluation and report unsupported cases.
4. Declare supported names with `@public_api` in `src/api/public/` and
   update the relevant namespace in `src/api/`.
5. Register new test files in `test/file_lists.jl` and include them in the
   commit. Update the [manual](../../CONTRIBUTING.md#updating-the-web-documentation)
   when public behavior, source ownership, or execution paths change.

## See also

- [Solvers](../src/pages/solvers.md)
- [Time Steppers](../src/pages/timesteppers.md)
- [GPU Computing](../src/pages/gpu_computing.md)
- [Tau Method](../src/pages/tau_method.md)
- [Testing](testing.md)

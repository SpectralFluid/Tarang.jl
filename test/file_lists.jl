# Central registry of test files, grouped by how they must be executed.
#
# This is the single source of truth for the test inventory. It is included by:
#   * test/runtests.jl     — the package test entry point (CPU + optional + GPU)
#   * test/run_mpi_ci.jl   — the multi-rank MPI driver used in CI
#   * test/test_test_inventory.jl (transitively) — guards that every test_*.jl
#     file on disk is registered in exactly one of the lists below.
#
# Keep new test files registered here so they cannot silently sit outside the
# runner. The inventory test fails if a file is unlisted or a listed file is
# missing.

# Default CPU suite — runs on every CI job and `Pkg.test()`.
const TEST_FILES = [
    "test_test_inventory.jl",
    "test_aqua.jl",
    "test_jet.jl",
    "test_coords.jl",
    "test_basis.jl",
    "test_basis_wavenumbers.jl",
    "test_architectures.jl",
    "test_config.jl",
    "test_cpu_parallel_benchmark_config.jl",
    "test_spectral_padding_allocations.jl",
    "test_single_gpu_nonlinear.jl",
    "test_real_padding_kernels.jl",
    "test_cfl_workspace.jl",
    "test_gpu_rk_fused_combinations.jl",
    "test_mode_batch_3d.jl",
    "test_gpu_iterative_workspace.jl",
    "test_batched_fft_workspace.jl",
    "test_fields.jl",
    "test_problems.jl",
    "test_operators_basic.jl",
    "test_interpolation.jl",
    "test_review_numerics_checkpoint.jl",
    "test_matrix_apply.jl",
    "test_field_layout_operations.jl",
    "test_layout_discipline_ratchet.jl",   # layout is a mutable Symbol and get_*_data does not consult it — reading the wrong buffer is stale numbers, not an error; pins the manual-management population
    "test_backend_dispatch_ratchet.jl",    # `is_gpu(arch)` branches are unreachable text on CPU-only CI; pins the population and the host-identity contract of to_architecture
    "test_execution_plan.jl",              # runtime path facts must be RECORDED at construction, not re-inferred; pins the per-scheme capability table that silently diverged across the multistep family
    "test_layering.jl",                    # Julia resolves calls at run time, so a core->tools inversion loads and runs fine and is invisible; derives load stages from load_order.jl and ratchets the backward references
    "test_deriv_pool_ownership.jl",        # grad() stored rotating-pool buffers in its result: two live 3-D vector gradients need 18 slots against a pool of 16, so grad(u) was silently overwritten by grad(v) (max err 3.0)
    "test_cpu_derivative_result_concurrency.jl",
    "test_cpu_fourier_concurrency.jl",
    "test_nl_product_ownership.jl",        # same family on the nonlinear pool: Base.:*(field, field) returned one of 8 rotating buffers, so a held product was silently overwritten (max err 99) — and the index is shared with the solver RHS
    "test_buffer_ownership_ratchet.jl",    # the set of rotating pools cannot grow without an ownership decision, and no FieldPool is installed behind a caller's back
    "test_hasfield_ratchet.jl",            # hasfield(typeof(x), :f) answers false both when x has no such thing and when the field was renamed — the second silently; pins the population and the structural facts the deleted guards asserted
    "test_equation_ir.jl",                 # EquationIR's AbstractDict shim is not a Dict: haskey is true for every canonical slot whether assigned or not, and keys are case-sensitive — both shapes caused live silent-fallback bugs
    "test_cartesian_operator_core.jl",
    "test_transforms_extended.jl",
    "test_transform_stage_shapes.jl",
    "test_transform_inplace.jl",
    "test_bc_regression.jl",
    "test_cfl.jl",
    "test_domain_metadata.jl",
    "test_subsystems.jl",
    "test_expression_matrices.jl",
    "test_ncc_product_matrices.jl",
    "test_lift_convert.jl",
    "test_pencil_system.jl",
    "test_pencil_matrices.jl",
    "test_transforms.jl",
    "test_jacobi_transforms.jl",
    "test_fft_dct.jl",
    "test_fftw_threads.jl",
    "test_solvers.jl",
    "test_cpu_matsolver_concurrency.jl",
    "test_bvp_solve.jl",
    "test_nlbvp_newton_regressions.jl",
    "test_evp_solve.jl",
    "test_subproblem_modes.jl",
    "test_problem_matrices_support.jl",
    "test_flow_tools.jl",
    "test_qg_inversion.jl",             # public QG inversion must build a square tau LinearBoundaryValueProblem and honor both surface-buoyancy Neumann conditions
    "test_spectra.jl",
    "test_quick_domains.jl",
    "test_plot_tools.jl",
    "test_compatibility.jl",
    "test_namespaces.jl",
    "test_root_module_structure.jl",
    "test_export_surface_ratchet.jl",   # 853 names are exported but undeclared in the @public_api manifest — an exported name is a promise, and unexamined ones rot (save_field/load_field! were exported, broken and untested at once)
    "test_cartesian_operators.jl",
    "test_stochastic_forcing.jl",
    "test_separable_stochastic_forcing.jl",
    "test_stochastic_checkpoint_restart.jl",
    "test_filter_checkpoint.jl",
    "test_temporal_filters.jl",
    "test_temporal_filters_extended.jl",
    "test_arithmetic.jl",
    "test_distributor.jl",
    "test_decomposition_convention.jl",  # the decomposition convention was re-derived by hand at nine sites; two of them disagreed about whether a field with fewer dims than the mesh is decomposed at all
    "test_transpose_geometry_reuse.jl",
    "test_les_models.jl",
    "test_les_models_gpu_compat.jl",   # AMD/Smagorinsky device-safety via JLArray (no GPU needed)
    "test_chebyshev.jl",
    "test_complex_fourier_chebyshev.jl",     # a ComplexFourier axis beside Chebyshev: wavenumbers_fft had no ComplexFourier method, so the solver never built
    "test_domain.jl",
    "test_boundary_conditions.jl",
    "test_nonlinear.jl",
    "test_general.jl",
    "test_cartesian_features.jl",
    "test_symbolic_diff.jl",
    "test_derivatives_polynomial.jl",
    "test_streamfunction.jl",
    "test_cpu_audit_2026_06_19.jl",
    "test_cpu_audit_2026_06_20.jl",
    "test_cpu_audit_batch3.jl",
    "test_cpu_audit_2026_06_21.jl",
    # CPU coverage-raising tests (2026-06-19): behavior-driven, target previously
    # under-covered serial-CPU modules.
    "test_cov_step_diagonal_imex.jl",
    "test_cov_problem_parsing.jl",
    "test_cov_basis_operators.jl",
    "test_cov_solver_compiled_rhs.jl",
    "test_cov_solver_state_vectors.jl",
    "test_cov_solver_utils.jl",
    "test_cov_subsystem_types.jl",
    "test_cov_subproblem_expr_helpers.jl",
    "test_cov_matrices_subproblem_helpers.jl",
    "test_cov_field_data_scales.jl",
    "test_cov_field_data_copy_alloc.jl",
    "test_cov_tensor_fractional_laplacian.jl",
    "test_cov_flow_tools_domain_utils.jl",
    "test_analysis_tasks.jl",
    "test_phi_functions.jl",
    "test_etd_matrix_phi_review.jl",
    "test_evaluator.jl",
    "test_parsing.jl",
    "test_operators_tensor.jl",
    "test_diagonal_imex.jl",
    "test_diagonal_operator_composition.jl",
    "test_gpu_diagonal_operator_composition_jlarray.jl",
    "test_gpu_implicit_guard.jl",             # single-GPU implicit-operator guard (CPU-side logic)
    "test_gpu_zero_rhs_freeze.jl",             # a pure-Fourier GPU InitialValueProblem had an identically-zero RHS and held its initial condition forever — empty equation_data compiled to an empty lazy plan flagged is_compiled
    "test_gpu_implicit_guard_jlarray.jl",     # the same guard must FIRE on device fields — its detector read IR the GPU path never builds
    "test_2d_gpu_domain_compat.jl",           # 2D pure-Fourier GPU refresh device-safety (JLArray)
    "test_gpu_2d_device_stack.jl",            # 2D forcing kernels / device fields / staging contract (JLArray)
    "test_multistep_field_path.jl",           # matrix-free multistep for explicit GPU/MPI problems — was a permanent forward-Euler collapse
    "test_multistep_subproblem_review.jl",
    "test_timestepper_mass_guard.jl",
    "test_gpu_timesteppers_jlarray.jl",       # every stepper on the single-GPU dispatch path via JLArray + a CPU-twin FFT: device == CPU, nominal order, loud refusals — MCNAB2/CNLF2 silently ran first-order on device
    "test_bc_value_matrix.jl",                # time-/space-dependent BCs must be enforced with the VALUE they name — only the FLAGS were tested
    "test_bc_context_regressions.jl",
    "test_bc_projection_cache.jl",
    "test_bc_allocation_caches.jl",
    "test_bc_projection_memory.jl",
    "test_3d_copy_scaling_allocations.jl",
    "test_3d_timestep_workspaces.jl",
    "test_subproblem_gather_caches.jl",
    "test_cpu_local_mode_threads.jl",
    "test_stress_free_bc_regressions.jl",
    "test_gpu_boundary_regressions_jlarray.jl",
    "test_periodic_bc_marker.jl",
    "test_tau_lift_axis_and_guard.jl",       # a tangential-basis tau must count ONE DOF per subproblem in every axis ordering (it was the full coeff length unless the Chebyshev axis came last), and duplicate tau lifts must be refused however the lift basis is spelled (the guard compared bases with ===, which a fresh derivative_basis call never satisfies)
    "test_configuration_matrix.jl",           # every basis x problem x timestepper cell must solve correctly or refuse — no silent third option
    "test_bvp_fourier_forcing.jl",            # an unassemblable BVP operator must refuse, not skip a block and return a confident wrong answer
    "test_group_vara_bounds.jl",              # group_ncread/ncwrite must validate start/count before the ccall — a short vector was read past its end
    "test_slab_io.jl",                        # NetCDF slab index math + serial file round-trip
    "test_run_pickup.jl",
    "test_solver_and_boundary_review.jl",
    "test_checkpoint_restart.jl",             # save_field/load_field! + solver save_state/load_state!
    "test_gpu_checkpoint_staging.jl",         # checkpoint load uploads to device storage (JLArray, no GPU needed)
    "test_gpu_output_parity_jlarray.jl",      # CPU vs device NetCDF files must be bit-identical across grid/scales/postprocess/expression/coeff-layout tasks over 3 records — device output coverage was 1-D, grid-layout, single-record
    "test_etd_multistep.jl",
    "test_rksmr_convergence.jl",
    "test_kernel_operations.jl",
    "test_cpu_architecture.jl",
    "test_dealiasing_math.jl",
    "test_gpu_solver_cpu.jl",
    "test_type_stability.jl",
    "test_field_typestability.jl",
    "test_filter_forcing_typestability.jl",
    "test_reference_timesteppers.jl",
    "test_rk_time_scaling.jl",
    "test_fourier_algebraic_constraints.jl",
    "test_gpu_field_rk_allocations.jl",
    "test_lazy_rhs_fourier.jl",
    "test_lazy_rhs_vector_ops.jl",           # lap/div(grad)/div compile to the lazy RHS and match the interpreted evaluator
    "test_lazy_rhs_transform_budget.jl",     # lap() is fused (1 fwd + 1 bwd, not one round-trip per axis); alloc guards are blind to this
    "test_subproblem_gather_alloc.jl",       # 3D per-mode gather/scatter must use the strided path, not the Any-splat view (−39% alloc/step)
    "test_silent_zero_terms.jl",             # compound-constant BCs and unit-vector RHS forcing were silently enforced/applied as ZERO
    "test_bc_function_arity.jl",             # BC callback arity was probed by exception: body errors masked as arity misses, and `func` itself returned as a value
    "test_subproblem_permutations.jl",       # pins the ragged L0[eq][comp][coeff] regrouping so the BoundsError-driven loops could be replaced by bounds checks
    "test_lift_not_dropped.jl",              # the parser silently dropped `lift` on auto-detect failure; a dropped Lift leaves the tau solve ~100% wrong
    "test_catch_ratchet.jl",                 # bare `catch` population must not grow — every silent-wrong-value bug found so far came from one
    "test_timestepper_boundaries.jl",
    "test_field_pool.jl",
    "test_memory_ownership_workspaces.jl",
    "test_netcdf_staging_cache.jl",
    "test_linalg.jl",
    "test_tools_array.jl",
    "test_tools_parallel.jl",
    "test_random_arrays.jl",
    "test_matrices_builders.jl",
    "test_component_buffers.jl",
    "test_tensor_misc.jl",
    "test_subproblem_ncc.jl",
    "test_implicit_ncc_memo.jl",   # implicit-NCC build-pass memo: one build per coefficient per pass (MPI collective-count safety), invalidated when the coefficient data changes
    "test_mode_batch_signature.jl",   # batchability must be OBSERVED from built matrices, never inferred from nz/nvars — a gauge-constrained kx=0 mode batched with the rest solves the wrong system silently
    "test_mode_batch_kernels_cpu.jl",  # the real KA kernel objects on the CPU backend — the KA CPU miscompile of same-slot RMW is invisible to a reimplement-and-compare test
    "test_gpu_solver_workspace_reuse.jl",
    "test_gpu_transpose_metadata_cache.jl",
    "test_batched_dense_lu.jl",        # getrf_batched reports singularity in an info ARRAY and returns normally — an unchecked singular mode returns buffer contents that read as a plausible solution
    "test_mode_batch_parity.jl",       # batching must be OFF by default on CPU and never construct under MPI, or every existing run silently changes numerics
    "test_batched_mass_solve.jl",      # M_min is a 0/1 partial permutation so its pseudo-inverse is its transpose — but applying that to a genuine mass matrix is silently wrong, so the structure is verified, not assumed
    "test_pretty_printing.jl",
    "test_progress.jl",
    "test_convenience_api.jl",
    "test_distributed_gpu_dct1_support.jl",
    "test_variable_coefficient_lhs.jl",      # field-valued LHS coefficient must not be silently dropped
    "test_rhs_error_propagation.jl",         # a failed RHS term must not silently become zero
    "test_rhs_dispatch_contract.jl",         # RHS node handling must resolve by specificity, not by source order — the generic ::Operator branch shadowed all 11 specific ones
    "test_diagonal_imex_robustness.jl",      # DiagonalIMEX must not silently drop the implicit operator
    "test_cfl_diffusive.jl",                 # CFL diffusive limit for explicitly-treated diffusion
    "test_conservative_flux.jl",              # div(a*u) conservative flux form
    "test_equation_structure_validation.jl",  # misplaced-term validation must match what actually builds
    "test_cuda_extension_loads.jl",  # ext-load smoke test — runs without GPU hardware
    "test_gpu_transpose_kernels_cpu.jl",  # transpose pack/unpack index math on the KA CPU backend — no GPU needed
    "test_gpu_nccl_transpose_kernels_cpu.jl",  # the EIGHT directional NCCL pack/unpack kernels: live in transpose_*_to_*!, every launch site hardcodes CUDABackend(), multi-GPU CI is disabled — verified against an independent spec on the KA CPU backend
    "test_legendre_normalization.jl",  # Legendre stores ORTHONORMAL coefficients but differentiation_matrix/evaluate_basis are classical; nothing bridged them, so a Legendre LinearBoundaryValueProblem was silently 80% wrong
    "test_gpu_test_files_reachable.jl", # the GPU test files are executed by NOTHING (buildkite pipeline is inert), so they rot silently; parses them and checks the extension API they call still exists
    "test_webdocs_code.jl",          # Julia/Bash/TOML/Dockerfile fences parse; opt-in isolated CPU and two-rank MPI sweeps catch API drift
    "test_gpu_kernels_cpu.jl",          # element-wise/fused/spectral-pad kernels had ZERO test references and the GPU CI that would run them is inert; KA CPU backend executes the real kernel objects
    "test_state_arith_layout.jl",       # axpy/linear-combination state helpers forced :g, paying a transform per operand; pins "no forced transform" AND that the coefficient-space answer matches the grid-space one
    "test_gpu_dct1_kernels_cpu.jl",       # DCT-I / Cheb-derivative kernel values AND the full FF/FC device transform drivers (2D+3D) on the KA CPU backend (FFTW standing in for cuFFT) — no GPU needed
    "test_solver_review_regressions.jl",   # malformed RHS, IMEX/ETD DAE failure policy, coeff-current derivatives, reused BCs, forcing, and schedule semantics
    "test_solver_ordering_regressions.jl",
    "test_spectral_review_regressions.jl",
    "test_filter_output_review_regressions.jl",
    "test_boundary_api_audit.jl",
    "test_boundary_solver_audit.jl",
    "test_boundary_spectral_audit.jl",
    "test_boundary_stokes_audit.jl",
    "test_netcdf_integration_regressions.jl", # overwrite/append transactions and fail-closed NetCDF reconstruction
    "test_cuda_dct_cache_context.jl",      # CPU-only AST/helper guard for distributed CUDA DCT cache context and explicit communicator teardown
]

# CPU tests that are valid in ordinary CI but are kept out of the default
# package test path because they are slower convergence/end-to-end checks.
# Run with TARANG_RUN_OPTIONAL_TESTS=true (alongside the default suite) or
# TARANG_ONLY_OPTIONAL_TESTS=true (these only). The `optional-cpu-tests` CI job
# uses the latter.
const OPTIONAL_TEST_FILES = [
    "test_gpu_derivative_memory_jlarray.jl",
    "test_etdrk2_convergence.jl",  # Convergence test - may be slow
    "test_end_to_end_pde.jl",      # Full PDE solve test
    "test_pencil_imex.jl",
    "test_subproblem_rk.jl",       # Subproblem RK integration test (RBC 2D)
    "test_permode_tau_lx.jl",      # per-mode IMEX LX history must carry lift(tau) — 0-D tau DOFs cannot round-trip through empty field storage (zero_dim_stash)
    "test_coeff_axis_global_size.jl",  # only the FIRST Fourier axis is rfft-halved — per-mode index math must not halve a second RealFourier axis (MPI local ranges)
    "test_netcdf_slab_geometry.jl",    # non-pencil (GPU+MPI) NetCDF start/count must partition exactly — balanced start vs remainder-first count overlapped+gapped when N%P!=0
]

# Single-process CUDA tests. Run with TARANG_RUN_GPU_TESTS=true on a CUDA host
# (the JuliaGPU Buildkite pipeline sets this).
const GPU_TEST_FILES = [
    "test_gpu_batch_stream_ordering.jl",
    "test_gpu_cheb_pipeline_cuda.jl",
    "test_gpu_memory_allocations_cuda.jl",
    "test_les_models.jl",
    "test_stochastic_forcing.jl",
    "test_stochastic_checkpoint_restart.jl",
    "test_gpu_nonlinear_optimizations.jl",
    "test_gpu_rk_optimizations_cuda.jl",
    "test_gpu_optional_workspaces_cuda.jl",
    "test_gpu_transform_correctness.jl",
    "test_gpu_fc_2d_complete.jl",
    "test_ilu0_preconditioner.jl",
    # GPU-CI-only: distributed RealFourier×Chebyshev DCT-I local primitives PLUS an
    # end-to-end field-level testset (Task 9) that round-trips a 3D RealFourier ×
    # Chebyshev × Chebyshev GPU field through forward/backward_transform! and
    # checks that an unsupported distributed Fourier layout is rejected explicitly.
    # Self-guards with CUDA.functional() (skips cleanly when no GPU is present).
    # NOTE: at nprocs==1 (single-process include here) the field test is a wiring +
    # round-trip smoke test through the single-GPU device transform path.
    # It is also registered in DISTRIBUTED_GPU_TEST_FILES below, where Buildkite
    # launches it under mpiexec with NCCL to exercise the live multi-rank path.
    "test_gpu_distributed_dct1.jl",
    # First GPU coverage of step! itself: DiagonalIMEX exact viscous decay,
    # explicit-RK order (stage-aliasing regression), and the loud refusal when
    # a nonzero implicit L has no GPU-capable path (silent L-drop regression).
    "test_gpu_timesteppers.jl",
]

# Multi-rank MPI tests. Each file calls MPI.Init itself and must be launched in
# its own `mpiexec -n <ranks>` world (never include()-ed into one process).
# Every file here is CPU-capable: the two CUDA-named entries fall back to a CPU
# path (round-trip on CPU arrays / @test_skip when CUDA is absent), so the whole
# list runs on GitHub-hosted runners. Driven by test/run_mpi_ci.jl.
# Run one manually with, e.g.:
#   mpiexec -n 4 julia --project test/test_mpi_distributor.jl
# Or the whole list:
#   ./test/run_mpi_tests.sh 4
const MPI_TEST_FILES = [
    "test_mpi_distributor.jl",
    "test_gpu_memory_emulated.jl",
    "test_mpi_2d_backend_regressions.jl", # domain/dtype-owned plans, canonical coefficient geometry, scaling rejection, and mixed-basis parity
    "test_mpi_local_indices.jl",
    "test_mpi_field_initialization.jl",
    "test_mpi_algebraic_constraints.jl",
    "test_mpi_lazy_rhs_fourier.jl",
    "test_mpi_dealiasing_product.jl",
    "test_mpi_advection_term.jl",
    "test_mpi_implicit_advection.jl",
    "test_mpi_transform_planning_guards.jl", # plan reuse keys on basis signature (not just gshape); replan clears stale pencil_solve; ChebyshevU/Jacobi refuse loudly instead of silent NoTransform
    "test_mpi_fill_random_reproducible.jl",  # reproducible fill_random! must be decomposition-independent for EVERY layout — coeff fills seed from the coeff pencil's own geometry, not the grid pencil's
    "test_mpi_output_coeff_layout_refusal.jl", # layout="c" output tasks refuse at registration under MPI — permuted coeff pencil under grid-convention metadata wrote scrambled slabs silently
    "test_mpi_diagonal_imex_alloc.jl",       # distributed diagonal-IMEX SBDF2/ETD O(1)-alloc (no per-step copy_state) + behavior-preserving (np>=2 bit-identical)
    "test_mpi_rhs_buffer_layout.jl",         # distributed diagonal-IMEX steppers must not leave the shared lazy-RHS buffer :c-flagged (spurious backward FFT/step)
    "test_mpi_collective_budget.jl",         # a Fourier-axis derivative must not drag a coupled-DCT round-trip (2 collective transposes) on a mixed distributed field
    "test_mpi_lazy_rhs_vector_ops.jl",       # distributed lap/div on the explicit RHS must compile (interpreted fallback FROZE the field under MPI)
    "test_mpi_batched_transform.jl",
    "test_mpi_dotproduct_term.jl",
    "test_stochastic_forcing_mpi.jl",
    "test_mpi_integrate.jl",
    "test_mpi_reductions.jl",
    "test_mpi_diagnostic_moments.jl",
    "test_mpi_cfl_diffusive.jl",             # CFL diffusive limit must use the GLOBAL max diffusivity
    "test_mpi_reduction_double_reduce.jl",   # global_sum/mean/turbulence_rms must not double-reduce PencilArray (np>=2)
    "test_mpi_fill_random_walltime.jl",      # fill_random reproducible decomp-independent + proceed() collective wall-time stop (np>=2)
    "test_mpi_interp_hilbert_guard.jl",      # replicated Fourier slices and the decomposed-axis Hilbert guard (np>=2)
    "test_mpi_polynomial_axis_guard.jl",     # Chebyshev derivative refuses an axis split by the plain-array (GPU+MPI / use_pencil_arrays=false) slab — it used to differentiate each slab silently (np>=2)
    "test_mpi_spectral_filter.jl",
    "test_mpi_virtual_output.jl",
    # MPI correctness fixes 2026-06-21 (see memory/project_mpi_audit_2026_06_21.md).
    "test_mpi_spectra_consistency.jl",       # spectra axes_local + global num_bins (np>=2)
    "test_mpi_forcing_diag.jl",              # C4 _forcing_reduce_partial (np>=2)
    "test_mpi_unit_factor_mesh.jl",          # (1,N) mesh normalization (np>=2)
    "test_mpi_grouped_transpose_rankinv.jl", # N1 rank-invariant grouping (np>=2)
    "test_mpi_grouped_exchange.jl",
    "test_mpi_grouped_rhs.jl",
    "test_mpi_distributor_match_np4.jl",     # C1 coord ordering, 2x2 mesh (np==4)
    "test_mpi_distributor_remainder_np2.jl", # C3 remainder-on-last-rank (np==2)
    "test_mpi_fourier_chebyshev.jl",         # FFC: Cheb-last clear error, Cheb-first round-trip (np>=2)
    "test_mpi_cheb_fourier_ivp.jl",          # distributed Cheb-Fourier IMEX InitialValueProblem == serial (np>=2/4)
    "test_mpi_sbdf_high_order.jl",            # SBDF3/4 subproblem startup-limited convergence (np>=2)
    "test_mpi_explicit_multistep_field.jl",   # explicit multistep on distributed pure-Fourier: field path == serial (np>=2); used to throw
    "test_mpi_multistep_review.jl",
    "test_mpi_timestepper_mass_guard.jl",
    "test_mpi_diagonal_operator_composition.jl",
    "test_mpi_checkpoint_restart.jl",         # checkpoint written on N ranks loads on M and matches serial (np>=2)
    "test_mpi_cheb_fourier_ivp_nonlinear.jl", # distributed NONLINEAR Cheb-Fourier channel InitialValueProblem (advection+dealias+tau-BC+IMEX) == serial (np>=2)
    "test_mpi_cheb_fourier_3d_pencil.jl",    # 3D Cheb-Fourier on a 2-D process mesh: the fft<->solve transpose differed in TWO decomp slots and threw (np==4)
    "test_mpi_bc_projection_cache.jl",
    "test_cpu_local_mode_threads.jl",
    # MPI correctness fixes 2026-06-23 (see memory/project_mpi_audit_2026_06_21.md).
    "test_mpi_decomp_forcing_audit.jl",      # #1/#4 get_local_range slab; #2 forcing wavenumber placement (np>=2)
    "test_mpi_audit_2026_06_28.jl",          # dealias cutoff np-independence; apply_forcing! offset; mixed Cheb-Fourier :c DCT; over-decomp solve fails loud (np>=4)
    "test_mpi_audit_med_2026_06_28.jl",      # MED batch: LES diagnostics global reduce; VirtualFileHandler complex round-trip


    "test_mpi_bvp_cheb_fourier.jl",          # steady LinearBoundaryValueProblem/NonlinearBoundaryValueProblem solve-layout transpose + Newton resnorm Allreduce (np>=2)
    "test_mpi_output_audit.jl",              # wall_dt schedule Bcast (no deadlock) + complex checkpoint metadata (np>=2)
    "test_mpi_forcing_work.jl",              # work_stratonovich/ito/instantaneous_power distributed == serial (np>=2)
    "test_mpi_padded_dealiasing.jl",         # distributed 3/2 padded dealiasing == serial (transpose-pad) (np>=2)
    "test_mpi_padded_dealiasing_3d.jl",      # distributed 3D padded dealiasing == serial (N-D, 2D-mesh at np=4) (np>=2)
    "test_mpi_padded_workspace_budget.jl",  # retained scratch and transpose budgets with changing 3D operands
    "test_mpi_padded_dealiasing_3d_slab.jl", # 3D padded dealiasing must also run on a 1-D slab mesh — the D-1 decomposition gate silently routed it to 2/3-rule truncation (np>=2)
    "test_mpi_padded_dealiasing_chebfourier.jl", # distributed mixed Cheb-Fourier dealiasing == serial (Fourier-only pad) (np>=2)
    "test_mpi_dealiasing_ivp_3d.jl",         # 3D Burgers InitialValueProblem solve distributed == serial (e2e dealias-in-timestepper) (np>=2)
    "test_mpi_padded_dealiasing_3d_mixed.jl", # 3D Cheb-Fourier-Fourier dealiasing == serial (decomp-order alignment fix) (np>=2)
    "test_distributed_gpu_transpose.jl",
    "test_transposable_field.jl",
    "test_transpose_geometry_reuse.jl",
    "test_mpi_transposable_parity.jl",  # distributed COEFFICIENTS must equal serial, not merely round-trip — a permutation applied by both directions is invisible to a round trip
    "test_mpi_netcdf_subcommunicator.jl",  # NetCDF handlers must use the owning Distributor communicator, never COMM_WORLD
    "test_stochastic_forcing_subcomm.jl",  # stochastic forcing RNG synchronization is scoped to the target field communicator (np>=4)
    # The distributed half of the configuration matrix. test_configuration_matrix.jl
    # pins the serial cells; the backend is the axis it cannot see, and nearly every
    # correctness bug in this project was backend-specific (np>=2).
    "test_mpi_configuration_matrix.jl",
]

# Distributed CUDA/NCCL tests. These require CUDA extension symbols, NCCL, or
# multi-process GPU setup, so they cannot run on GitHub-hosted runners — they
# run on the JuliaGPU Buildkite pipeline. Keep this list explicit so new CPU
# test files do not silently sit outside the runner.
const DISTRIBUTED_GPU_TEST_FILES = [
    "test_gpu_memory_allocations_cuda.jl",
    "test_distributed_gpu_transpose.jl", # 2D ComplexFourier TransposableField round-trip on CUDA+MPI
    "test_distributed_dct.jl",
    "test_distributed_dispatch.jl",
    "test_distributed_parseval.jl",
    "test_gpu_distributed_dct1.jl",
    "test_nccl_alltoall.jl",
    "test_nccl_subcomm.jl",
    "test_pencil_decomposition.jl",
]

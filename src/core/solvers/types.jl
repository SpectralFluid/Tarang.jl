"""
Solver classes for different problem types.

## CPU/GPU Architecture Strategy

This module supports both CPU and GPU architectures with strict field-device
execution:

1. **Field data**: Stored on the target architecture (CPU or GPU)
   - ScalarField, VectorField, TensorField can have GPU arrays
   - All field operations respect the architecture

2. **Linear algebra / Matrix solves**: Match field architecture for coupled IVPs
   - Coupled GPU IVPs default to `:cuda_sparse`
   - CPU-only solvers are rejected for coupled GPU fields
   - A GPU solver failure is reported; it does not retry on CPU

3. **Time-stepping**: Works on target architecture
   - Field updates use broadcasting which works on GPU
   - Nonlinear term evaluation uses architecture-aware operations
   - FFTs use CUFFT on GPU via architecture abstraction

4. **Data transfers**:
   - GPU InitialValueProblem state and solve vectors stay on-device
   - Explicit output, checkpoint, and diagnostic APIs may copy results to host

## Linear Solver Options

| Solver | Type | Best For |
|--------|------|----------|
| `:auto` (default) | Per architecture | CPU state -> `:sparse`; GPU state -> `:cuda_sparse` |
| `:sparse` | CPU sparse LU | Small-medium sparse systems |
| `:dense` | CPU dense LU | Small dense systems |
| `:cuda_cg` | GPU iterative CG | Large SPD systems |
| `:cuda_gmres` | GPU iterative GMRES | Large non-symmetric systems |
| `:cuda_dense` | GPU dense LU | Medium dense systems |
| `:gpu` / `:hybrid` | Auto-select | Automatic CPU/GPU selection |

## Usage

```julia
# CPU solver (default) - best for most spectral method problems
solver = InitialValueSolver(problem, RK443(); dt=0.001)

# Coupled GPU fields select a GPU sparse solve automatically
domain = Domain(bases..., architecture=GPU())
problem = InitialValueProblem([eq1, eq2, eq3], namespace=namespace)
solver = InitialValueSolver(problem, RK443(); dt=0.001)

# GPU LinearBoundaryValueProblem fields select a GPU sparse solve automatically, as an InitialValueProblem does.
# Passing a CPU-only solver explicitly is still rejected rather than silently honoured.
solver = BoundaryValueSolver(problem)
solver = BoundaryValueSolver(problem; matsolver=:cuda_cg)   # or choose one

# :hybrid is normalized to a strict CUDA sparse solve for GPU fields
solver = BoundaryValueSolver(problem; matsolver=:hybrid)
```

## Performance Guidelines

For typical spectral method problems (N < 100K modes):
- CPU sparse solvers are usually fastest
- GPU transfer overhead can exceed GPU solve speedup
- Use GPU solvers only if benchmarking shows improvement

For large problems (N > 100K modes):
- GPU iterative solvers (CG, GMRES) can be faster
- Requires good preconditioner for efficiency
- Memory bandwidth often the bottleneck
"""

# LinearAlgebra, SparseArrays, MPI already in Tarang.jl
using Arpack
using .MatSolvers

abstract type Solver end

mutable struct SolverPerformanceStats
    total_time::Float64
    total_steps::Int
    total_solves::Int
    avg_step_time::Float64

    function SolverPerformanceStats()
        new(0.0, 0, 0, 0.0)
    end
end

mutable struct SolverBaseData
    problem::Problem
    matrix_coupling::Vector{Bool}
    entry_cutoff::Float64
    matsolver::Any         # Solver choice (Symbol, Tuple, or concrete solver)
    evaluator::Union{Nothing, AbstractEvaluator}
    # Batched per-Fourier-mode solve. `nothing` means automatic: batch on GPU,
    # do not batch on CPU. `true` forces it on wherever the structural
    # conditions allow (this is what the test suite uses to exercise the
    # device-generic path without a GPU); `false` forces it off everywhere.
    batched_modes::Union{Nothing, Bool}
    batched_modes_max_bytes::Int
    # Independent CPU mode solves within each MPI rank. `nothing` selects a
    # conservative work threshold; `true`/`false` enable/disable threading.
    # Transforms, MPI calls, boundary updates and field writes stay serial.
    threaded_modes::Union{Nothing, Bool}
end

function _normalize_matsolver(choice)
    if choice isa Tuple
        key, opts... = choice
        normalized = _normalize_matsolver(key)
        if normalized == :hybrid || normalized == :gpu
            return (normalized, opts...)
        end
        return normalized
    elseif choice isa AbstractString || choice isa Symbol
        key = lowercase(String(choice))
        if key in ("direct", "lu", "sparse")
            return :sparse
        elseif key == "dense"
            return :dense
        elseif key == "iterative"
            @warn "Iterative solver requested; using sparse direct solver instead"
            return :sparse
        elseif key in ("gpu", "hybrid")
            return Symbol(key)
        end
    end
    return choice
end

function SolverBaseData(problem::Problem; matrix_coupling=nothing,
                        entry_cutoff::Real=1e-12, matsolver=:sparse,
                        batched_modes::Union{Nothing, Bool}=nothing,
                        batched_modes_max_bytes::Int=1 << 30,
                        threaded_modes::Union{Nothing, Bool}=nothing)
    dim = (problem.domain !== nothing && hasproperty(problem.domain, :dist)) ? problem.domain.dist.dim : 0
    coupling = if matrix_coupling === nothing
        fill(true, dim)
    else
        collect(Bool.(matrix_coupling))
    end
    if length(coupling) != dim
        coupling = fill(true, dim)
    end
    solver_choice = _normalize_matsolver(matsolver)
    if solver_choice isa Tuple
        key, rest... = solver_choice
        solver_type = MatSolvers.get_solver(key)
        SolverBaseData(problem, coupling, Float64(entry_cutoff), (solver_type, rest...), nothing,
                      batched_modes, batched_modes_max_bytes, threaded_modes)
    else
        solver_type = MatSolvers.get_solver(solver_choice)
        SolverBaseData(problem, coupling, Float64(entry_cutoff), solver_type, nothing,
                      batched_modes, batched_modes_max_bytes, threaded_modes)
    end
end

function solver_comm(problem::Problem)
    if problem.domain !== nothing && hasproperty(problem.domain, :dist)
        return problem.domain.dist.comm
    else
        return MPI.COMM_WORLD
    end
end

function collect_state_fields(variables::Vector{Operand})
    state = ScalarField[]
    for var in variables
        if isa(var, ScalarField)
            push!(state, var)
        elseif isa(var, VectorField)
            append!(state, var.components)
        elseif isa(var, TensorField)
            append!(state, vec(var.components))
        end
    end
    return _concretize_state_fields(state)
end

function _concretize_state_fields(state::Vector{ScalarField})
    isempty(state) && return state

    T = typeof(state[1])
    for field in state
        if typeof(field) !== T
            return state
        end
    end

    concrete_state = Vector{T}(undef, length(state))
    copyto!(concrete_state, state)
    return concrete_state
end

function sync_state_to_problem!(problem::Problem, state::Vector{<:ScalarField})
    # Public handles may still share the preceding step's storage. Copying a
    # stage into them would overwrite that retained state (and RK/multistep
    # history). Rebind the handles to the stage instead.
    _alias_state_to_problem!(problem, state)
    return nothing
end

# The solver schedules checkpoints. The output layer implements their format.
function _write_checkpoint! end
function load_state! end
function restart! end

"""Return the common stem for all generations of a checkpoint series."""
function _checkpoint_series_stem(path::AbstractString)
    isempty(path) && throw(ArgumentError("A checkpoint series needs a file prefix"))
    prefix = joinpath(splitpath(path)...)
    stem = endswith(prefix, ".nc") ? chop(prefix; tail=3) : prefix
    basename(stem) in ("", ".", "..") &&
        throw(ArgumentError("A checkpoint series needs a file prefix, got $(repr(path))"))
    return stem
end

_checkpoint_generation_path(path::AbstractString, iteration::Integer) =
    string(_checkpoint_series_stem(path), "_iteration", iteration)

"""
    Checkpointer(path; interval=1, overwrite=true)

Write a restart checkpoint every `interval` completed solver iterations after
registration with `add_checkpointer!`. By default, each save replaces the
previous checkpoint at the same path. A single rank writes `<path>.nc`, and
multiple MPI ranks write a directory at `<path>` with one file per rank.
An optional `.nc` suffix on `path` is stripped. Set `overwrite=false` to
retain separate checkpoints named `<path>_iteration<N>`.

```julia
writer = Checkpointer("checkpoints/flow"; interval=100)
add_checkpointer!(solver, writer)
```
"""
struct Checkpointer
    path::String
    interval::Int
    overwrite::Bool

    function Checkpointer(path::AbstractString; interval::Integer=1, overwrite::Bool=true)
        interval > 0 || throw(ArgumentError("Checkpoint interval must be positive"))
        _checkpoint_series_stem(path)
        return new(String(path), Int(interval), overwrite)
    end
end

# LazyRHSPlan is defined later in lazy_rhs.jl (included after this file), so the
# solver field below names the `AbstractRHSPlan` contract from module_contracts.jl
# rather than the concrete type.

# Saves and restores share one transform field and transfer buffers sized for
# the active element types and dimensions. The lock protects concurrent I/O.
mutable struct CheckpointWorkspace
    lock::ReentrantLock
    field::Union{Nothing,ScalarField}
    host::Dict{Tuple{DataType,Int},Array}
    transfer::Dict{DataType,AbstractVector}
    history_bytes::Vector{UInt8}
end
CheckpointWorkspace() = CheckpointWorkspace(ReentrantLock(), nothing,
    Dict{Tuple{DataType,Int},Array}(), Dict{DataType,AbstractVector}(), UInt8[])

mutable struct InitialValueSolver <: Solver
    base::SolverBaseData
    problem::InitialValueProblem
    timestepper::TimeStepper

    # State variables
    sim_time::Float64
    iteration::Int
    stop_sim_time::Float64
    stop_wall_time::Float64
    stop_iteration::Int

    # Solution state
    state::Vector{<:ScalarField}
    dt::Float64

    # Timestepper state for existing timesteppers.jl infrastructure
    timestepper_state::Union{Nothing, AbstractTimestepperState}

    # Evaluator for analysis
    evaluator::Union{Nothing, AbstractEvaluator}

    # Performance tracking
    wall_time_start::Float64
    performance_stats::SolverPerformanceStats

    # RHS fallback policy resolved at construction. `:strict` rejects an
    # uncompiled RHS; `:interpreted` permits the compatibility evaluator.
    rhs_fallback_policy::Symbol

    # Type-specialized lazy RHS evaluation plan (LazyRHSPlan from lazy_rhs.jl),
    # or `nothing` when compilation was skipped or declined. Declared through the
    # `AbstractRHSPlan` contract rather than `::Any` so the field matches its
    # siblings above and cannot be assigned an unrelated object. Consumers still
    # narrow to `::LazyRHSPlan` to reach concrete fields.
    rhs_plan::Union{Nothing, AbstractRHSPlan}

    # Runtime path facts resolved once at the end of construction. Timesteppers
    # read this instead of re-deriving architecture/distribution/assembly state,
    # so every consumer necessarily agrees. See execution_plan.jl.
    execution_plan::ExecutionPlan
    checkpointers::Vector{Checkpointer}
    checkpoint_workspace::CheckpointWorkspace
end

"""
    _resolve_rhs_fallback_policy(choice, state) -> Symbol

Resolve the public `rhs_fallback` solver keyword. `:auto` is strict whenever
the state uses a GPU or more than one MPI rank. GPU state rejects interpreted
execution even when requested explicitly; serial CPU retains it for
compatibility and MPI may opt in only for a verified supported case.
"""
function _resolve_rhs_fallback_policy(choice, state)
    gpu = any(field -> is_gpu(field.dist.architecture), state)
    distributed = any(field -> field.dist.size > 1, state)
    return _resolve_rhs_fallback_policy(choice, gpu, distributed)
end

function _resolve_rhs_fallback_policy(choice, gpu::Bool, distributed::Bool)
    key = Symbol(lowercase(String(choice)))
    if key === :auto
        return (gpu || distributed) ? :strict : :interpreted
    elseif key === :strict
        return :strict
    elseif key in (:interpreted, :allow, :compatibility)
        gpu && throw(ArgumentError(
            "rhs_fallback=:interpreted is unavailable for GPU state: GPU " *
            "execution never falls back to the interpreted/CPU path. Rewrite " *
            "the RHS using supported operators.",
        ))
        return :interpreted
    end
    throw(ArgumentError(
        "rhs_fallback must be :auto, :strict, or :interpreted; got $(repr(choice))",
    ))
end

@inline _strict_rhs_required(solver::InitialValueSolver) =
    solver.rhs_fallback_policy === :strict || REQUIRE_LAZY_RHS[]

"""
    add_checkpointer!(solver, writer::Checkpointer) -> Checkpointer

Register an iteration-based checkpoint writer for both `step!` and `run!`.
Under MPI, register the same writers in the same order on every solver rank.
Registration leaves the filesystem untouched until a scheduled step completes.
"""
function add_checkpointer!(solver::InitialValueSolver, writer::Checkpointer)
    series = abspath(_checkpoint_series_stem(writer.path))
    for existing in solver.checkpointers
        abspath(_checkpoint_series_stem(existing.path)) == series || continue
        existing.interval == writer.interval || throw(ArgumentError(
            "Checkpoint series '$series' already has interval $(existing.interval)"))
        existing.overwrite == writer.overwrite || throw(ArgumentError(
            "Checkpoint series '$series' already has overwrite=$(existing.overwrite)"))
        return existing
    end
    push!(solver.checkpointers, writer)
    return writer
end

function attach_evaluator!(solver::InitialValueSolver)
    if solver.base.evaluator === nothing
        solver.base.evaluator = Evaluator(solver)
    else
        solver.base.evaluator.solver = solver
    end
    solver.evaluator = solver.base.evaluator
end

"""
Auto-detect mixed Fourier+Chebyshev domains and build subproblem matrices.
Stores solver artifacts in `problem.compiled` while maintaining the legacy
`problem.parameters["subproblems"]` mirror.
"""
function _try_build_subproblems!(solver::InitialValueSolver)
    problem = solver.problem
    state = solver.state

    if isempty(state)
        return
    end

    # Find a field with bases
    field = nothing
    for f in state
        if !isempty(f.bases)
            field = f
            break
        end
    end
    field === nothing && return

    # Find one Fourier and one Chebyshev/Jacobi basis
    fourier_basis = nothing
    cheb_basis = nothing
    for basis in field.bases
        basis === nothing && continue
        if isa(basis, FourierBasis) && fourier_basis === nothing
            fourier_basis = basis
        elseif isa(basis, JacobiBasis) && cheb_basis === nothing
            cheb_basis = basis
        end
    end

    # Build whenever there is a coupled (Chebyshev/Jacobi) direction — its implicit
    # operator is NOT diagonal, so it needs a per-mode tau subproblem. This covers
    # both mixed Fourier+Chebyshev AND pure-Chebyshev (no Fourier) problems. A
    # pure-Fourier problem (cheb_basis === nothing) has a diagonal per-mode implicit
    # operator handled by a separate path, so it is intentionally skipped here.
    cheb_basis === nothing && return

    # Set matrix coupling: Fourier dimensions are separable (each mode independent),
    # Chebyshev/Jacobi dimensions are coupled (modes interact via differentiation).
    # This determines how build_subsystems creates per-mode subproblems.
    coupling = Bool[]
    for basis in field.bases
        if basis === nothing
            push!(coupling, true)
        elseif isa(basis, FourierBasis)
            push!(coupling, false)  # Separable
        else
            push!(coupling, true)   # Coupled (Chebyshev, Jacobi, etc.)
        end
    end
    solver.base.matrix_coupling = coupling

    @info "Building subproblem matrix system"
    subsystems = build_subsystems(solver)
    subproblems = build_subproblems(solver, subsystems; build_matrices=["M", "L"])
    set_compiled_subproblems!(problem, subproblems; subsystems)

    n_total = length(subproblems)
    n_with_mats = count(sp -> sp.M_min !== nothing && sp.L_min !== nothing, subproblems)
    @info "  $n_total subproblems built ($n_with_mats with matrices)"
end

"""True for a GPU-resident InitialValueProblem whose spatial axes are all Fourier.

Such problems advance through the device-native field path and refresh their
algebraic constraints spectrally.  They neither use the global CPU matrices nor
build coupled (Jacobi/Chebyshev) subproblems.
"""
function _gpu_pure_fourier_state(state::Vector{<:ScalarField})
    found_spatial = false
    for field in state
        isempty(field.bases) && continue
        found_spatial = true
        _field_uses_gpu(field) || return false
        all(is_fourier_axis, field.bases) || return false
    end
    return found_spatial
end

"""MPI configurations whose public timestepper never consumes global matrices."""
function _mpi_matrix_free_fourier_state(state::Vector{<:ScalarField}, timestepper)
    timestepper isa Union{RK222, RK443, SBDF2} || return false
    isempty(state) && return false
    return all(state) do field
        _mpi_pencil_distribution_active(field.dist) && !_field_uses_gpu(field) &&
            !isempty(field.bases) && all(is_fourier_axis, field.bases)
    end
end

function _gpu_coupled_state(state::Vector{<:ScalarField})
    found_spatial = false
    found_coupled = false
    for field in state
        isempty(field.bases) && continue
        found_spatial = true
        _field_uses_gpu(field) || return false
        found_coupled |= any(b -> isa(b, JacobiBasis), field.bases)
    end
    return found_spatial && found_coupled
end

function _ivp_state_architecture(state::Vector{<:ScalarField})
    for field in state
        isempty(field.bases) && continue
        return is_gpu(field.dist.architecture) ? field.dist.architecture : field_architecture(field)
    end
    return CPU()
end

function _select_ivp_matsolver(choice, architecture::AbstractArchitecture,
                               coupled::Bool)
    return _select_ivp_matsolver(choice, is_gpu(architecture), coupled)
end

function _cpu_only_matsolver_type(choice)
    cpu_types = (
        MatSolvers.DummySolver,
        MatSolvers.DenseLUSolver,
        MatSolvers.SparseLUSolver,
        MatSolvers.WoodburySolver,
        MatSolvers.BandedLUSolver,
        MatSolvers.BlockDiagonalSolver,
        MatSolvers.SPQRSolver,
    )
    return any(T -> choice === T || (choice isa Type && choice <: T), cpu_types)
end

function _hybrid_matsolver_choice(choice)
    key = choice isa Tuple ? first(choice) : choice
    return key in (:gpu, :hybrid) || key === StrictGPUSolver ||
           key === HybridSolver || (key isa Type && key <: HybridSolver)
end

_matsolver_backend(choice) = nothing
_matsolver_backend(::Type{<:Union{CuDenseLU,CuSparseLU,CuIterativeCG,CuIterativeGMRES}}) = :cuda
function _matsolver_backend(choice::Union{Symbol,AbstractString})
    name = lowercase(String(choice))
    startswith(name, "cuda_") && return :cuda
    name == "rocm_dense" && return :amdgpu
    name == "metal_dense" && return :metal
    return nothing
end

"""Is this matsolver choice the architecture-dispatched `:auto`?"""
_matsolver_is_auto(choice) =
    (choice isa Symbol || choice isa AbstractString) && lowercase(String(choice)) == "auto"

function _select_ivp_matsolver(choice, gpu::Bool, coupled::Bool; gpu_solver=:cuda_sparse, backend=:cuda)
    if _matsolver_is_auto(choice)
        return gpu && coupled ? gpu_solver : :sparse
    end

    normalized = _normalize_matsolver(choice)
    required = _matsolver_backend(normalized)
    if gpu && required !== nothing && required !== backend
        throw(ArgumentError("Matrix solver $choice requires the $required backend. Use :auto for $backend fields."))
    end
    if gpu && _hybrid_matsolver_choice(normalized)
        # HybridSolver may silently choose or retry a CPU solver. A GPU field
        # instead gets the concrete device solver so failure stays explicit.
        return gpu_solver
    end
    if gpu && coupled &&
       (normalized in (:sparse, :dense) || _cpu_only_matsolver_type(normalized))
        throw(ArgumentError(
            "A coupled Jacobi/Chebyshev GPU InitialValueProblem cannot use the CPU-only " *
            "matrix solver :$normalized. Leave matsolver=:auto or select " *
            "the device matrix solver explicitly.",
        ))
    end
    return normalized
end

function _select_ivp_matsolver(choice, state::Vector{<:ScalarField})
    architecture = _ivp_state_architecture(state)
    coupled = _gpu_coupled_state(state)
    return _select_ivp_matsolver(choice, architecture, coupled)
end

function _build_initial_value_solver(problem::InitialValueProblem, timestepper;
                                     dt::Real=1e-3,
                                     device::String="cpu",
                                     matsolver::Union{String,Symbol,Type,Tuple}=:auto,
                                     rhs_fallback::Union{String,Symbol}=:auto,
                                     batched_modes::Union{Nothing, Bool}=nothing,
                                     batched_modes_max_bytes::Int=1 << 30,
                                     threaded_modes::Union{Nothing, Bool}=nothing)
    h = _checked_timestep(dt, 0.0)
    reset_compiled_problem!(problem)
    setup_domain!(problem)

    # Merge boundary conditions into equation system
    _merge_boundary_conditions!(problem)

    validate_problem(problem)

    state = collect_state_fields(problem.variables)
    rhs_fallback_policy = _resolve_rhs_fallback_policy(rhs_fallback, state)
    selected_matsolver = _select_ivp_matsolver(matsolver, state)
    base = SolverBaseData(problem; matsolver=selected_matsolver,
                          batched_modes, batched_modes_max_bytes, threaded_modes)

    perf_stats = SolverPerformanceStats()

    # Placeholder plan: replaced below once assembly has actually run. Nothing
    # between here and there consults it.
    provisional_plan = _resolve_execution_plan(state, problem;
                                               assembled_global_matrices=false)

    solver = InitialValueSolver(base, problem, timestepper, 0.0, 0, Inf, Inf, typemax(Int),
                                state, h, nothing, nothing, time(),
                                perf_stats, rhs_fallback_policy, nothing,
                                provisional_plan, Checkpointer[], CheckpointWorkspace())
    attach_evaluator!(solver)

    if has_time_dependent_bcs(problem.bc_manager)
        @info "Solver: Time-dependent BCs detected - enabling BC updates"
        set_time_variable!(problem.bc_manager, "t")
    end

    assembled_global_matrices = false
    if _gpu_pure_fourier_state(state)
        # Validate the equation IR even when no host matrices are assembled.
        # Keep format errors outside the optional lazy-RHS fallback below.
        build_matrix_expressions!(problem)
        # RK/IMEX dispatch deliberately uses the field-wise explicit path for
        # pure-Fourier GPU states.  Building global host matrices here is both
        # unused and prohibitive at production sizes (e.g. the 512² turbulence
        # example), while the algebraic constraints are solved spectrally by
        # the constraint refresh (checked below).
        @info "Pure-Fourier GPU InitialValueProblem: skipping unused global CPU matrix assembly"
    elseif _mpi_matrix_free_fourier_state(state, timestepper)
        # Keep parsing and format validation, but omit unused sparse L/M and F.
        # The distributed diagonal path builds only rank-local Fourier multipliers.
        build_matrix_expressions!(problem)
        @info "Pure-Fourier MPI InitialValueProblem: using matrix-free diagonal timestepping"
    else
        build_solver_matrices!(solver)
        _try_build_subproblems!(solver)
        assembled_global_matrices = true
    end

    # Record what assembly ACTUALLY did, rather than leaving later code to infer
    # it from an empty `equation_data` — the inference that made the GPU implicit
    # guard blind to the very case it existed to catch.
    solver.execution_plan = _resolve_execution_plan(state, problem;
                                                    assembled_global_matrices)

    # Build the type-specialized lazy RHS plan. Serial CPU solvers may opt into
    # the compatibility evaluator; MPI/GPU solvers are strict by default.
    try
        solver.rhs_plan = build_lazy_rhs_plan!(solver)
    catch e
        _strict_rhs_required(solver) && rethrow()
        @debug "LazyRHS build skipped: $e — using interpreted evaluation"
        solver.rhs_plan = nothing
    end

    _prepare_boundary_values!(problem, 0.0)

    # With neither global matrices nor subproblems, nothing but the spectral
    # constraint refresh imposes the algebraic equations. Refuse one it cannot
    # solve exactly now, naming it, rather than step with it stale or wrong.
    # (After the boundary values above: they are part of what it reads.)
    if !assembled_global_matrices && !solver.execution_plan.assembled_subproblems
        _require_refreshable_constraints!(problem, state)
    end

    return solver
end

"""Install the boundary evaluation context and initial RHS for any solver."""
function _prepare_boundary_values!(problem::Problem, current_time=0.0)
    manager = problem.bc_manager
    # Keep the live namespace, including values registered with add_parameters!.
    manager.namespace = problem.namespace
    if has_space_dependent_bcs(manager) || has_time_dependent_bcs(manager)
        _auto_register_coordinate_fields!(problem)
        update_time_dependent_bcs!(manager, current_time)
        _apply_bc_values_to_equations!(problem, current_time)
    end
    return nothing
end

"""
    _auto_register_coordinate_fields!(problem)

Walk the problem's variables, collect the unique bases, and register their
GLOBAL grid-coordinate arrays on `problem.bc_manager.coordinate_fields`
under the basis's element label (typically `"x"`, `"y"`, `"z"`, etc.).

Using the global grid (not the per-rank local grid) means every MPI rank
sees the same full coordinate array. BC expressions like `sin(2*pi*x/Lx)`
therefore evaluate to the same full-size grid array on every rank, and
the per-subproblem Fourier projection (which needs the full array to
produce correct global coefficients) works without any inter-rank
communication. The small per-rank FFT overhead is negligible compared to
the volumetric work of the stepper.

Skips axes already registered by the user and skips bases with no grid
(0-D tau variables). Registered entries use CPU `Vector{Float64}` so the
string-expression evaluator in `boundary_conditions.jl` (which uses
scalar broadcasts) works uniformly.
"""
function _auto_register_coordinate_fields!(problem::Problem)
    bc_manager = problem.bc_manager

    seen = Set{String}()
    for var in problem.variables
        for comp in scalar_components(var)
            isempty(comp.bases) && continue
            scales = comp.scales === nothing ?
                     ntuple(_ -> 1.0, max(length(comp.bases), 1)) :
                     comp.scales
            # A BC lives on the boundary PLANE, which is spanned by the Fourier axes. When there
            # are two or more of them, a coordinate registered as a bare 1-D vector loses its axis
            # identity: `cos(2*pi*y/Ly)` evaluates to a length-Ny vector that is indistinguishable
            # from a length-Nx one, and the projection assumed the FIRST Fourier axis — so the
            # y-profile was silently applied along x. Give each coordinate its axis identity in its
            # SHAPE ((Nx,1) and (1,Ny)), so broadcasting reconstructs the correct boundary plane and
            # the projection sees the true 2-D dependence.
            fourier_axes = [i for (i, b) in enumerate(comp.bases)
                            if b !== nothing && isa(b, FourierBasis)]
            n_fourier = length(fourier_axes)
            for (axis_idx, basis) in enumerate(comp.bases)
                basis === nothing && continue
                label = String(basis.meta.element_label)
                (label in seen) && continue
                haskey(bc_manager.coordinate_fields, label) && (push!(seen, label); continue)
                try
                    scale = axis_idx <= length(scales) ? scales[axis_idx] : 1.0
                    grid = _global_bc_grid(basis, scale)
                    fpos = findfirst(==(axis_idx), fourier_axes)
                    if fpos !== nothing && n_fourier >= 2
                        # Orient this Fourier coordinate along its own axis of the boundary plane.
                        shape = ntuple(d -> d == fpos ? length(grid) : 1, n_fourier)
                        grid = reshape(grid, shape)
                    end
                    bc_manager.coordinate_fields[label] = grid
                    push!(seen, label)
                catch err
                    @debug "auto-register coordinate field for $label failed" err
                end
            end
        end
    end
    return
end

"""
    _global_bc_grid(basis, scale) -> Vector{Float64}

Return the full (non-distributed) grid-coordinate array for a basis in
problem coordinates (applies change-of-variables for bounded intervals).
Used by `_auto_register_coordinate_fields!` so that BC expressions see
the global grid regardless of MPI layout.
"""
function _global_bc_grid(basis, scale::Real)
    native = _native_grid(basis, scale)
    # Fourier bases: `_native_grid` already returns problem coordinates.
    # Other bases (e.g. Chebyshev) return the canonical [-1, 1] grid, so
    # apply the COV to map back to problem space.
    mapped = if isa(basis, FourierBasis)
        native
    elseif basis.meta.COV !== nothing
        problem_coord(basis.meta.COV, native)
    else
        _problem_coord_fallback(basis, native)
    end
    return collect(Float64, mapped)
end

"""Merge boundary_conditions strings into equations and track indices.

For each raw BC string in `problem.boundary_conditions`, ensure one equivalent
entry exists in `problem.equations` (so the equation parser sees it) and try to associate
it with a concrete `AbstractBoundaryCondition` object in `bc_manager.conditions`
via `bc_to_equation(manager, bc)`.

**Matching is lenient**: we normalize whitespace and small number-formatting
differences (e.g. `0` vs `0.0`) before comparing, because
`add_bc!(problem::Problem, ::String)` auto-registers a `DirichletBC`/`NeumannBC`
whose `bc_to_equation` output isn't byte-identical to the raw user string.
Without lenient matching, space- and time-dependent BCs wouldn't get their
`bc_equation_indices` populated, so `_apply_bc_values_to_equations!` would
fail to refresh them and silently fall back to zero-F BC behavior.
"""
function _merge_boundary_conditions!(problem::Problem)
    if isempty(problem.boundary_conditions)
        return
    end

    bc_manager = problem.bc_manager
    used_bc_idxs = Set{Int}()
    used_eq_idxs = Set{Int}()

    for bc_str in problem.boundary_conditions
        # Solver construction may be repeated with the same Problem.  Reuse a
        # one-to-one equivalent equation left by an earlier merge instead of
        # growing the system on every construction.  `used_eq_idxs` still
        # preserves intentionally repeated raw BC entries.
        eq_idx = findfirst(eachindex(problem.equations)) do candidate_idx
            candidate_idx in used_eq_idxs && return false
            _bc_strings_equivalent(problem.equations[candidate_idx], bc_str)
        end
        if eq_idx === nothing
            push!(problem.equations, bc_str)
            eq_idx = length(problem.equations)
        end
        push!(used_eq_idxs, eq_idx)

        # First pass: exact or lenient string match against every BC object
        # the user (or our auto-registration) has already added.
        matched_bc_idx = 0
        for (bc_idx, bc) in enumerate(bc_manager.conditions)
            if isa(bc, PeriodicBC)
                continue
            end
            bc_idx in used_bc_idxs && continue
            eq = bc_to_equation(bc_manager, bc)
            if isa(eq, Vector)
                for eq_str in eq
                    if _bc_strings_equivalent(eq_str, bc_str)
                        matched_bc_idx = bc_idx
                        break
                    end
                end
                matched_bc_idx > 0 && break
            elseif _bc_strings_equivalent(eq, bc_str)
                matched_bc_idx = bc_idx
                break
            end
        end

        if matched_bc_idx > 0
            bc_manager.bc_equation_indices[matched_bc_idx] = eq_idx
            push!(used_bc_idxs, matched_bc_idx)
        end
    end

    @debug "Merged $(length(problem.boundary_conditions)) BCs into equations (total: $(length(problem.equations)))"
end

"""Parse a BC string in either Dirichlet or Neumann form, or `nothing` if it is neither.

Both parsers raise `ArgumentError` for a string not in their form — that is the
expected miss here, since this helper exists precisely to ask "which form is this?".
Any other exception is a fault inside a parser and is re-raised, so a broken parser
cannot masquerade as an unrecognised BC and silently make two different boundary
conditions compare equal."""
function _try_parse_bc_string(s::AbstractString)
    for parser in (parse_bc_string, parse_neumann_bc_string, parse_robin_bc_string)
        try
            return parser(String(s))
        catch err
            err isa ArgumentError || rethrow()
        end
    end
    return nothing
end

"""
    _bc_strings_equivalent(a, b) -> Bool

Compare two BC equation strings for functional equivalence, allowing:
- whitespace differences
- number-formatting differences (`0` vs `0.0`, `1` vs `1.0`)

Returns `true` if the strings represent the same BC. Used by
`_merge_boundary_conditions!` to link an auto-registered `DirichletBC`
(whose `bc_to_equation` re-stringifies positions via `string(0.0) = "0.0"`)
back to the raw user string (`"T(z=0) = ..."`).

Strategy:
1. Fast path — exact equality.
2. Fast path — whitespace-stripped equality.
3. Try parsing both via `parse_bc_string` / `parse_neumann_bc_string` and
   compare the structured `(field, coord, position, value)` tuples,
   normalizing numeric positions via `Float64` equality. This handles the
   `0` ↔ `0.0` round-trip issue transparently.
"""
function _bc_strings_equivalent(a::AbstractString, b::AbstractString)
    a == b && return true
    sa = replace(a, r"\s+" => "")
    sb = replace(b, r"\s+" => "")
    sa == sb && return true
    # Structured comparison via the BC string parser.
    pa = _try_parse_bc_string(a)
    pb = _try_parse_bc_string(b)
    (pa === nothing || pb === nothing) && return false
    length(pa) == length(pb) || return false
    # Tuple layout: (field_name, coordinate, position, value)
    pa[1] == pb[1] || return false
    pa[2] == pb[2] || return false
    _bc_positions_equivalent(pa[3], pb[3]) || return false
    # Value: Numbers via ==, Strings via whitespace-stripped compare
    # Robin tuples also include both coefficients before their RHS value.
    for (va, vb) in zip(pa[4:end], pb[4:end])
        equal = if isa(va, Number) && isa(vb, Number)
            Float64(va) == Float64(vb)
        elseif isa(va, AbstractString) && isa(vb, AbstractString)
            replace(va, r"\s+" => "") == replace(vb, r"\s+" => "")
        else
            va == vb
        end
        equal || return false
    end
    return true
end
_bc_strings_equivalent(a, b) = a == b

function _bc_positions_equivalent(a, b)
    anum = a isa Real ? Float64(a) : tryparse(Float64, string(a))
    bnum = b isa Real ? Float64(b) : tryparse(Float64, string(b))
    if anum !== nothing && bnum !== nothing
        return anum == bnum
    end
    return replace(string(a), r"\s+" => "") == replace(string(b), r"\s+" => "")
end

"""
    _apply_bc_values_to_equations!(solver, current_time)

Inject the latest BC values into `equation_data["F"]` / `["F_expr"]` for
every registered BC that is time-dependent, space-dependent, or both.

Scalar/constant results are wrapped in `ConstantOperator`; array-valued
results are wrapped in `ArrayOperator` — the subproblem-level
`gather_alg_F!` then dispatches on the operator type (`_evaluate_alg_F`)
to project the value onto each Fourier mode.

Because BC arrays are swapped in fresh here, we also invalidate the
per-problem BC-array FFT cache so the next gather call will re-transform.
"""
function _apply_bc_values_to_equations!(solver::InitialValueSolver, current_time)
    return _apply_bc_values_to_equations!(solver.problem, current_time)
end

function _apply_bc_values_to_equations!(problem::Problem, current_time)
    bc_manager = problem.bc_manager
    equation_data = problem.equation_data

    isempty(equation_data) && return

    # If this problem has space-dependent BCs, refresh their cached values
    # against the current coordinate fields first. Pure time-dependent BCs
    # are refreshed in `update_time_dependent_bcs!` which is called by the
    # stepper before this function.
    if !isempty(bc_manager.space_dependent_bcs) &&
       !isempty(bc_manager.coordinate_fields)
        # Space-dependent BC values are cached by `(bc_idx, time, hash)` and
        # recomputed against the current coordinate fields below. Drop stale
        # entries first so the cache stays bounded across steps.
        _drop_spatial_cache_entries!(bc_manager)
        evaluate_space_dependent_bcs!(bc_manager, bc_manager.coordinate_fields, current_time)
    end

    # Iterate over the union of time- and space-dependent BC indices so
    # every non-constant BC gets its equation_data refreshed.
    # Use the pre-computed cache on bc_manager; rebuild only when empty
    # (invalidated by add_bc! at setup time, stable throughout the solve).
    bc_indices = bc_manager.nonconstant_bc_indices
    if isempty(bc_indices)
        append!(bc_indices, bc_manager.time_dependent_bcs)
        append!(bc_indices, bc_manager.space_dependent_bcs)
        unique!(bc_indices)
    end

    for bc_idx in bc_indices
        eq_idx = get(bc_manager.bc_equation_indices, bc_idx, 0)
        eq_idx <= 0 || eq_idx > length(equation_data) || _write_bc_value_to_eq!(
            equation_data[eq_idx], bc_manager, bc_idx, current_time,
        )
        # Note: the `||` short-circuit above reads "if invalid eq_idx, skip".
    end

    # Any ArrayOperator we may have written is a new object: invalidate the
    # RFFT cache so the next gather will recompute transforms on demand.
    invalidate_bc_array_cache!(problem)
end

"""
    _write_bc_value_to_eq!(eq_data, bc_manager, bc_idx, current_time)

Read the most recent cached BC value and store it as a `ConstantOperator`
(scalar) or `ArrayOperator` (array) in the equation's `F` / `F_expr` slots.

Handles:
- Scalar Dirichlet/Neumann: `ConstantOperator(value)`
- Scalar Robin: uses the value component; skips if it isn't numeric
- Array Dirichlet/Neumann: `ArrayOperator(value)` (for space-dependent BCs)
"""
function _write_bc_value_to_eq!(eq_data::AbstractDict, bc_manager, bc_idx::Int, current_time)
    bc = bc_manager.conditions[bc_idx]

    # Scalar time-dependent path (cache key `(bc_idx, current_time)`).
    value = get_current_bc_value(bc_manager, bc_idx, current_time)

    # Fall back to the space-dependent cache if the time cache didn't yield
    # a value. Space-dependent entries are keyed by `(bc_idx, time, hash)`.
    if value === nothing && bc_idx in bc_manager.space_dependent_bcs
        value = _get_spatial_bc_value(
            bc_manager.bc_cache, bc, bc_idx, current_time, bc_manager.coordinate_fields,
        )
    end

    value === nothing && return

    if isa(value, Number)
        eq_data["F"] = ConstantOperator(Float64(value))
        eq_data["F_expr"] = ConstantOperator(Float64(value))
    elseif isa(value, Tuple)
        # Robin BC tuple (alpha, beta, value) — we only lift the value
        # component into the RHS; alpha/beta are already baked into the
        # LHS operator structure at problem build time.
        robin_val = length(value) >= 3 ? value[3] : nothing
        if robin_val isa Number
            eq_data["F"] = ConstantOperator(Float64(robin_val))
            eq_data["F_expr"] = ConstantOperator(Float64(robin_val))
        elseif robin_val isa AbstractArray
            eq_data["F"] = ArrayOperator(robin_val)
            eq_data["F_expr"] = ArrayOperator(robin_val)
        end
    elseif isa(value, AbstractArray)
        eq_data["F"] = ArrayOperator(value)
        eq_data["F_expr"] = ArrayOperator(value)
    end
    return
end

"""Clear all cached space-dependent BC values before recomputing them."""
function _drop_spatial_cache_entries!(bc_manager)
    _clear_spatial_bc_cache!(bc_manager.bc_cache)
    return
end

const _InitialValueSolver_constructor = _build_initial_value_solver

# Extract the concrete matsolver choice. A `(type, kwargs)` Tuple carries the
# solver type first (matching `_subproblem_solver_type` in the timestepper path);
# otherwise the choice (Symbol/String/Type) is passed through to `get_solver`.
_solver_type(choice) = choice isa Tuple ? choice[1] : choice

function _build_boundary_value_solver(problem::Union{LinearBoundaryValueProblem, NonlinearBoundaryValueProblem};
                                      device::String="cpu",
                                      matsolver::Union{String,Symbol,Type}=:auto,
                                      solver_type::Union{Nothing, String, Symbol}=nothing,
                                      tolerance::Real=1e-10,
                                      max_iterations::Int=100,
                                      batched_modes::Union{Nothing, Bool}=nothing,
                                      batched_modes_max_bytes::Int=1 << 30)
    reset_compiled_problem!(problem)
    setup_domain!(problem)
    # Merge add_bc! boundary conditions into the equation system (tau rows),
    # mirroring the InitialValueProblem build (_build_initial_value_solver). Without this the BVP
    # system is under-determined and validation fails.
    _merge_boundary_conditions!(problem)
    validate_problem(problem)

    state = collect_state_fields(problem.variables)
    solver_choice = solver_type === nothing ? matsolver : solver_type
    has_gpu_state = any(_field_uses_gpu, state)
    # `:auto` resolves per architecture, exactly as it does for an InitialValueProblem. Without this
    # the BVP default (:sparse) reached `_select_ivp_matsolver(:sparse, true, true)` on
    # any GPU state and was rejected as a CPU-only solver — so a GPU BVP could not be
    # constructed with default arguments at all, and the refusal advised "leave
    # matsolver=:auto", which was not the BVP default. Only `:auto` is intercepted
    # here; every other CPU choice is still passed through untouched, so existing
    # string/Type arguments keep reaching SolverBaseData exactly as before.
    selected_matsolver = if has_gpu_state
        _select_ivp_matsolver(solver_choice, _ivp_state_architecture(state), true)
    elseif _matsolver_is_auto(solver_choice)
        :sparse
    else
        solver_choice
    end
    base = SolverBaseData(problem; matsolver=selected_matsolver,
                          batched_modes, batched_modes_max_bytes)

    L, M, F = build_matrices(problem)
    apply_entry_cutoff!(L, base.entry_cutoff)
    apply_entry_cutoff!(M, base.entry_cutoff)
    apply_entry_cutoff!(F, base.entry_cutoff)

    L_sparse = sparse(L)
    M_sparse = sparse(M)
    F_vec = F

    perf_stats = SolverPerformanceStats()

    set_compiled_matrices!(problem, L_sparse, M_sparse, F_vec)

    # The global L can be rank-deficient for multi-variable tau systems, which
    # would make a direct (LU) factorization throw. Build the global solver
    # tolerantly: on failure `global_solver` is left `nothing` and the solve
    # falls back to the robust per-subproblem path.
    global_solver = try
        MatSolvers.solver_instance(_solver_type(base.matsolver), L_sparse)
    catch err
        @debug "BVP/EigenvalueProblem: global solver factorization failed; using per-subproblem solve" exception=err
        nothing
    end

    solver = BoundaryValueSolver(base, problem, state, L_sparse, M_sparse, F_vec, Float64(tolerance), max_iterations,
                                 nothing, perf_stats, global_solver, (), (), nothing)

    # Configure matrix coupling so build_subsystems creates PER-FOURIER-MODE
    # subproblems (Fourier separable, Chebyshev/Jacobi coupled), exactly like the
    # InitialValueProblem path (_try_build_subproblems!). Without this the BVP builds one global
    # multi-mode subsystem, incompatible with the single-mode per-mode operator
    # matrices (lift/derivative) → DimensionMismatch. Pick a full-domain field
    # (one carrying a coupled, i.e. non-Fourier, basis) to define the coupling.
    let coupling_field = nothing
        for f in state
            if any(b -> !is_fourier_axis(b), f.bases)
                coupling_field = f
                break
            end
        end
        if coupling_field !== nothing
            solver.base.matrix_coupling =
                Bool[!is_fourier_axis(b) for b in coupling_field.bases]
        end
    end

    subsystems = build_subsystems(solver)
    subproblems = build_subproblems(solver, subsystems; build_matrices=["L", "M"])
    coeff_system = CoeffSystem(subproblems, eltype(L_sparse))
    setfield!(solver, :subsystems, subsystems)
    setfield!(solver, :subproblems, subproblems)
    setfield!(solver, :coeff_system, coeff_system)
    set_compiled_subproblems!(problem, subproblems; subsystems, coeff_system)

    _prepare_boundary_values!(problem, 0.0)

    return solver
end

const _BoundaryValueSolver_constructor = _build_boundary_value_solver

function InitialValueSolver(problem::InitialValueProblem, timestepper; kwargs...)
    return multiclass_new(InitialValueSolver, problem, timestepper; kwargs...)
end

# Note: BoundaryValueSolver and EigenvalueSolver convenience constructors are defined after the struct definitions below

mutable struct BoundaryValueSolver <: Solver
    base::SolverBaseData
    problem::Union{LinearBoundaryValueProblem, NonlinearBoundaryValueProblem}

    # Solution state
    state::Vector{<:ScalarField}

    # Linear algebra objects
    L_matrix::SparseMatrixCSC{ComplexF64, Int}
    M_matrix::SparseMatrixCSC{ComplexF64, Int}
    F_vector::Vector{ComplexF64}

    # Solver parameters
    tolerance::Float64
    max_iterations::Int

    factorization::Union{Nothing, Factorization}
    performance_stats::SolverPerformanceStats
    global_solver::Any
    subsystems::Tuple{Vararg{Subsystem}}
    subproblems::Tuple{Vararg{Subproblem}}
    coeff_system::Union{Nothing, CoeffSystem}
end

mutable struct EigenvalueSolver <: Solver
    base::SolverBaseData
    problem::EigenvalueProblem

    # Solution state
    eigenvalues::Vector{ComplexF64}
    eigenvectors::Matrix{ComplexF64}

    # Linear algebra objects
    L_matrix::SparseMatrixCSC{ComplexF64, Int}
    M_matrix::SparseMatrixCSC{ComplexF64, Int}

    # Solver parameters
    nev::Int
    which::Symbol
    target::Union{Nothing, ComplexF64}

    performance_stats::SolverPerformanceStats
    global_solver::Any
    subsystems::Tuple{Vararg{Subsystem}}
    subproblems::Tuple{Vararg{Subproblem}}
    coeff_system::Union{Nothing, CoeffSystem}
end

# Convenience constructors (must be after struct definitions)
function BoundaryValueSolver(problem::Union{LinearBoundaryValueProblem, NonlinearBoundaryValueProblem}; kwargs...)
    return multiclass_new(BoundaryValueSolver, problem; kwargs...)
end

function EigenvalueSolver(problem::EigenvalueProblem; kwargs...)
    return multiclass_new(EigenvalueSolver, problem; kwargs...)
end

function _build_eigenvalue_solver(problem::EigenvalueProblem;
                                  nev::Int=10,
                                  which::Union{String,Symbol}=:LM,
                                  target::Union{Nothing, ComplexF64}=nothing,
                                  matsolver::Union{String,Symbol,Type}=:sparse,
                                  batched_modes::Union{Nothing, Bool}=nothing,
                                  batched_modes_max_bytes::Int=1 << 30)
    reset_compiled_problem!(problem)
    setup_domain!(problem)
    # Merge add_bc! boundary conditions into the equation set before validating
    # (same fix as the BVP build): without this the BC rows are missing and the
    # equation/variable counts mismatch for multi-variable tau systems.
    _merge_boundary_conditions!(problem)
    validate_problem(problem)

    base = SolverBaseData(problem; matsolver=matsolver,
                          batched_modes, batched_modes_max_bytes)
    L, M, _ = build_matrices(problem)
    apply_entry_cutoff!(L, base.entry_cutoff)
    # For EigenvalueProblem, applying entry_cutoff to M can zero out intentionally small
    # entries from tau-method boundary conditions, corrupting eigenvalues.
    M_rank_before = rank(sparse(M))
    apply_entry_cutoff!(M, base.entry_cutoff)
    L_sparse = sparse(L)
    M_sparse = sparse(M)
    M_rank_after = rank(M_sparse)
    if M_rank_after < M_rank_before
        @warn "entry_cutoff=$(base.entry_cutoff) reduced M matrix rank from $M_rank_before to $M_rank_after. " *
              "This may corrupt eigenvalues from tau-method BCs. Consider setting entry_cutoff=0." maxlog=1
    end

    set_compiled_matrices!(problem, L_sparse, M_sparse)

    perf_stats = SolverPerformanceStats()
    # The global L can be rank-deficient for multi-variable tau systems, which
    # would make a direct (LU) factorization throw. Build the global solver
    # tolerantly: on failure `global_solver` is left `nothing` and the solve
    # falls back to the robust per-subproblem path.
    global_solver = try
        MatSolvers.solver_instance(_solver_type(base.matsolver), L_sparse)
    catch err
        @debug "BVP/EigenvalueProblem: global solver factorization failed; using per-subproblem solve" exception=err
        nothing
    end
    which_symbol = Symbol(uppercase(String(which)))
    solver = EigenvalueSolver(base, problem, ComplexF64[], zeros(ComplexF64, 0, 0),
                              L_sparse, M_sparse, nev, which_symbol, target,
                              perf_stats, global_solver, (), (), nothing)

    # Configure matrix coupling so build_subsystems creates PER-FOURIER-MODE
    # subproblems (Fourier separable, Chebyshev/Jacobi coupled), exactly like the
    # BVP/InitialValueProblem path. The per-subproblem L/M matrices are the SQUARE, full-rank tau
    # systems; the global L is rank-deficient for multi-variable tau systems and
    # makes Arpack's shift-invert factorization throw SingularException.
    let coupling_field = nothing
        for f in problem.variables
            bs = hasproperty(f, :bases) ? f.bases : ()
            if any(b -> !is_fourier_axis(b), bs)
                coupling_field = f
                break
            end
        end
        if coupling_field !== nothing
            solver.base.matrix_coupling =
                Bool[!is_fourier_axis(b) for b in coupling_field.bases]
        end
    end

    subsystems = build_subsystems(solver)
    subproblems = build_subproblems(solver, subsystems; build_matrices=["L", "M"])
    coeff_system = CoeffSystem(subproblems, eltype(L_sparse))

    setfield!(solver, :subsystems, subsystems)
    setfield!(solver, :subproblems, subproblems)
    setfield!(solver, :coeff_system, coeff_system)
    set_compiled_subproblems!(problem, subproblems; subsystems, coeff_system)

    return solver
end

const _EigenvalueSolver_constructor = _build_eigenvalue_solver

function dispatch_check(::Type{InitialValueSolver}, args::Tuple, kwargs::NamedTuple)
    if length(args) < 2
        throw(ArgumentError("InitialValueSolver requires (problem, timestepper) arguments"))
    end
    problem = args[1]
    if !(problem isa InitialValueProblem)
        throw(ArgumentError("InitialValueSolver requires an InitialValueProblem problem"))
    end
    return true
end

function dispatch_check(::Type{BoundaryValueSolver}, args::Tuple, kwargs::NamedTuple)
    if isempty(args)
        throw(ArgumentError("BoundaryValueSolver requires a problem argument"))
    end
    problem = args[1]
    if !(problem isa LinearBoundaryValueProblem || problem isa NonlinearBoundaryValueProblem)
        throw(ArgumentError("BoundaryValueSolver requires an LinearBoundaryValueProblem or NonlinearBoundaryValueProblem problem"))
    end
    return true
end

function dispatch_check(::Type{EigenvalueSolver}, args::Tuple, kwargs::NamedTuple)
    if isempty(args)
        throw(ArgumentError("EigenvalueSolver requires a problem argument"))
    end
    problem = args[1]
    if !(problem isa EigenvalueProblem)
        throw(ArgumentError("EigenvalueSolver requires an EigenvalueProblem problem"))
    end
    return true
end

function invoke_constructor(::Type{InitialValueSolver}, args::Tuple, kwargs::NamedTuple)
    problem, timestepper = args
    return _InitialValueSolver_constructor(problem, timestepper; kwargs...)
end

function invoke_constructor(::Type{BoundaryValueSolver}, args::Tuple, kwargs::NamedTuple)
    problem = args[1]
    return _BoundaryValueSolver_constructor(problem; kwargs...)
end

function invoke_constructor(::Type{EigenvalueSolver}, args::Tuple, kwargs::NamedTuple)
    problem = args[1]
    return _EigenvalueSolver_constructor(problem; kwargs...)
end

# Solver building functions
"""Build matrices for initial value solver"""
function build_solver_matrices!(solver::InitialValueSolver)
    L, M, F = build_matrices(solver.problem)
    # Timestepping scales M and L differently. An absolute cutoff applied
    # before that scaling would change the equation under a change of units.
    set_compiled_matrices!(solver.problem, sparse(L), sparse(M), F)
end

function apply_entry_cutoff!(A::AbstractMatrix, cutoff::Real)
    cutoff <= 0 && return A
    if A isa SparseMatrixCSC
        mask = abs.(A.nzval) .< cutoff
        A.nzval[mask] .= 0
        dropzeros!(A)
    else
        A[abs.(A) .< cutoff] .= 0
    end
    return A
end

function apply_entry_cutoff!(v::AbstractVector, cutoff::Real)
    cutoff <= 0 && return v
    v[abs.(v) .< cutoff] .= 0
    return v
end

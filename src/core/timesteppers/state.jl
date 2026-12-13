# ============================================================================
# Timestepper State Management
# ============================================================================

# ---------------------------------------------------------------------------
# History rotation helpers — avoid while-loop + popfirst!/pop! overhead
# ---------------------------------------------------------------------------

"""
    _push_trim!(vec, item, max_len)

Append `item` to `vec` and remove oldest (first) entries to keep length ≤ `max_len`.
Used for state.history where newest is last.
"""
@inline function _push_trim!(vec::Vector, item, max_len::Int)
    push!(vec, item)
    while length(vec) > max_len
        popfirst!(vec)
    end
    return vec
end

"""
    _prepend_trim!(vec, item, max_len)

Prepend `item` to `vec` and remove oldest (last) entries to keep length ≤ `max_len`.
Used for MX/LX/F histories in multistep methods where newest is first.
"""
@inline function _prepend_trim!(vec::Vector, item, max_len::Int)
    pushfirst!(vec, item)
    while length(vec) > max_len
        pop!(vec)
    end
    return vec
end

"""
Timestepper state management with workspace optimization.

Holds the current state, history, and workspace fields for time-stepping.
"""
@inline _empty_workspace_fields(initial_state::Vector{F}) where {F<:ScalarField{<:Any, <:SerialFieldStorage}} =
    similar(initial_state, 0)

@inline _empty_workspace_fields(::Vector{<:ScalarField}) = ScalarField[]

mutable struct TimestepperState{TS<:TimeStepper, V<:Vector{<:ScalarField}, W<:Vector{<:ScalarField}} <: AbstractTimestepperState
    timestepper::TS
    dt::Float64
    history::Vector{V}
    dt_history::Vector{Float64}  # Track timestep history for variable timesteps
    stage::Int
    timestepper_data::Dict{Symbol, Any}  # Additional data for specific timesteppers

    # Owned scratch fields, retained after their first use.
    workspace_fields::W  # Reusable scratch fields
    workspace_allocated::Bool

    # Stochastic forcing support (following GeophysicalFlows.jl pattern)
    # Forcing is computed ONCE at the beginning of each timestep and stays constant
    # across all substeps (important for Stratonovich calculus correctness)
    forcing::Union{Nothing, Forcing}  # StochasticForcing or DeterministicForcing
    current_substep::Int  # Track which substep we're in (1-indexed)
    forcing_generated::Bool  # Flag to track if forcing was generated this timestep

    function TimestepperState(timestepper::TS, dt::Float64, initial_state::V;
                              forcing=nothing, owned_history=nothing,
                              workspace_sets::Int=_workspace_count(timestepper)) where {TS<:TimeStepper, V<:Vector{<:ScalarField}}
        workspace_sets >= 0 || throw(ArgumentError("workspace_sets must be nonnegative"))
        dt_history = [dt]
        timestepper_data = Dict{Symbol, Any}()

        # Direct construction retains the existing reservation API. Solvers
        # request zero sets: global and subproblem steppers use other buffers,
        # while field-native steppers acquire and retain just the slots they use.
        workspace_fields = _empty_workspace_fields(initial_state)

        for _ in 1:workspace_sets
            for field in initial_state
                ws_field = _new_workspace_field(field, field.name)
                push!(workspace_fields, ws_field)
            end
        end

        # History owns its numerical buffers independently of scratch fields.
        history = isnothing(owned_history) ? [copy_state(initial_state)] : owned_history
        new{TS, eltype(history), typeof(workspace_fields)}(
            timestepper, dt, history, dt_history, 0, timestepper_data,
            workspace_fields, !isempty(workspace_fields), forcing, 1, false)
    end
end

"""
    _timestep_vector_buffer!(state, key, n)

Return a reusable `Vector{ComplexF64}` scratch buffer of length `n` from
`state.timestepper_data`, replacing stale or incorrectly-sized entries.
"""
function _timestep_vector_buffer!(state::TimestepperState, key::Symbol, n::Integer)
    cache = state.timestepper_data
    cached = get(cache, key, nothing)
    if cached isa Vector{ComplexF64} && length(cached) == n
        return cached
    end

    buffer = Vector{ComplexF64}(undef, n)
    cache[key] = buffer
    return buffer
end

"""
    _timestep_stage_vectors!(state, key, stages, n)

Return `stages` reusable `Vector{ComplexF64}` buffers, each of length `n`.
Used for RK stage data that must remain valid until the final update.
"""
function _timestep_stage_vectors!(state::TimestepperState, key::Symbol,
                                  stages::Integer, n::Integer)
    cache = state.timestepper_data
    cached = get(cache, key, nothing)
    if cached isa Vector{Vector{ComplexF64}} && length(cached) == stages
        reusable = true
        for buffer in cached
            if length(buffer) != n
                reusable = false
                break
            end
        end
        reusable && return cached
    end

    buffers = [Vector{ComplexF64}(undef, n) for _ in 1:stages]
    cache[key] = buffers
    return buffers
end

"""
    set_forcing!(state::TimestepperState, forcing)

Set the stochastic forcing configuration for the timestepper.
The forcing will be generated once per timestep and held constant across substeps.
"""
function set_forcing!(state::TimestepperState, forcing)
    state.forcing = forcing
    state.forcing_generated = false
end

"""
    update_forcing!(state::TimestepperState, sim_time::Float64)

Generate new forcing realization at the beginning of a timestep.
This should be called ONCE at the start of step!, not at each substep.

Following GeophysicalFlows.jl pattern:
- Forcing is white in time but spatially correlated
- For Stratonovich calculus, forcing must be constant within each timestep
"""
function update_forcing!(state::TimestepperState, sim_time::Float64)
    if state.forcing !== nothing && !state.forcing_generated
        # Update dt in forcing if it changed
        if hasfield(typeof(state.forcing), :dt) && state.forcing.dt != state.dt
            set_dt!(state.forcing, state.dt)
        end
        # Generate new forcing realization
        generate_forcing!(state.forcing, sim_time)
        state.forcing_generated = true
    end
end

"""
    reset_forcing_flag!(state::TimestepperState)

Reset the forcing generation flag. Call this at the END of each timestep
to prepare for the next forcing generation.
"""
function reset_forcing_flag!(state::TimestepperState)
    state.forcing_generated = false
    state.current_substep = 1
end

# ============================================================================
# Mass-matrix and linear-operator helpers
#
# Sign convention for L_matrix throughout Tarang.jl
# -------------------------------------------------
# The problem is formulated in LHS form (LHS convention):
#
#     M * dX/dt + L * X = F(X, t)          ... (LHS form)
#
# where M is the mass matrix, L is the linear (stiffness) operator, and F is
# the explicit/nonlinear right-hand side returned by evaluate_rhs().
#
# IMEX multistep methods (CNAB, SBDF) and IMEX-RK solve the LHS form directly:
#   - They build  (a*M + b*L) * X_new = RHS  with L appearing with a POSITIVE
#     sign, matching the LHS convention.
#
# ETD (exponential time differencing) methods need the ODE in RHS form:
#
#     dX/dt = -M^{-1} * L * X + M^{-1} * F  = L_rhs * X + N(X)
#
# where L_rhs = -M^{-1} * L.  The function _get_linear_operator_eff!() returns
# this NEGATED, mass-inverse-applied operator for use by ETD methods.
#
# Summary:
#   _get_linear_operator_eff!  -->  returns  -M^{-1}*L   (RHS form, for ETD)
#   _get_linear_operator_lhs!  -->  returns  +M^{-1}*L   (LHS form, for IMEX-RK)
#   CNAB/SBDF use L_matrix directly (no mass inversion, they build M+L system)
# ============================================================================

# A row permutation can make an invertible mass/stage matrix Hermitian with a
# zero diagonal. Sparse factorize chooses unpivoted LDL in that case and fails
# on a zero pivot. These matrices are general systems; use pivoted sparse LU.
_factorize_timestep_matrix(A::AbstractMatrix) = factorize(A)
_factorize_timestep_matrix(A::SparseMatrixCSC) = isdiag(A) ? factorize(A) : lu(A)

"""
Return a cached factorization of the mass matrix, or `nothing` if M is
singular (DAE system with non-evolution equations that have zero M rows).
Callers must decide whether their scheme supports a singular mass matrix.
"""
function _get_mass_factor!(state::TimestepperState, M_matrix::AbstractMatrix)
    cache = state.timestepper_data
    if !haskey(cache, :M_factor) || get(cache, :M_factor_source, nothing) !== M_matrix
        if !isempty(_global_zero_mass_rows!(state, M_matrix))
            cache[:M_factor] = nothing
        else
            cache[:M_factor] = _factorize_timestep_matrix(M_matrix)
        end
        cache[:M_factor_source] = M_matrix
        cache[:L_eff] = nothing
        cache[:L_eff_source] = nothing
    end
    return cache[:M_factor]
end

_zero_mass_rows(M::AbstractMatrix) = findall(row -> all(iszero, row), eachrow(M))

function _zero_mass_rows(M::SparseMatrixCSC)
    has_mass = falses(size(M, 1))
    for (row, value) in zip(rowvals(M), nonzeros(M))
        iszero(value) || (has_mass[row] = true)
    end
    return findall(!, has_mass)
end

function _global_zero_mass_rows!(state::TimestepperState, M_matrix::AbstractMatrix)
    cached = get(state.timestepper_data, :global_zero_mass_rows, nothing)
    if cached === nothing || cached[1] !== M_matrix
        cached = (M_matrix, _zero_mass_rows(M_matrix))
        state.timestepper_data[:global_zero_mass_rows] = cached
    end
    return cached[2]::Vector{Int}
end

# Keep ETD's DAE rejection outside its numerical fallback paths.
function _get_etd_mass_factor!(state::TimestepperState, M_matrix)
    M_matrix === nothing && return nothing
    M_factor = _get_mass_factor!(state, M_matrix)
    M_factor === nothing && throw(ArgumentError(
        "ETD timesteppers do not support a singular mass matrix (DAE system). " *
        "Use a DAE-aware implicit timestepper for this formulation.",
    ))
    return M_factor
end

"""
    _get_linear_operator_eff!(state, L_matrix, M_matrix) -> (L_rhs, M_factor)

Compute the **RHS-form** linear operator for ETD methods:

    L_rhs = -M^{-1} * L_matrix

This negates L_matrix to convert from the LHS convention (`M*dX/dt + L*X = F`)
to the RHS convention (`dX/dt = L_rhs*X + N(X)`) required by exponential
integrators (ETD-RK, ETD-CNAB, ETD-SBDF).

When `M_matrix === nothing`, the mass matrix is treated as identity and
the result is simply `-L_matrix`.

Returns `(L_rhs, M_factor)` where `M_factor` is the factorized mass matrix
(or `nothing` if no mass matrix).

See also: [`_get_linear_operator_lhs!`](@ref) for the non-negated version.
"""
function _get_linear_operator_eff!(state::TimestepperState, L_matrix::AbstractMatrix,
                                   M_matrix::Union{Nothing, AbstractMatrix})
    if M_matrix === nothing
        # No mass matrix: L_rhs = -L_matrix  (negate for RHS form, cached)
        cache = state.timestepper_data
        if !haskey(cache, :L_neg) || get(cache, :L_neg_source, nothing) !== L_matrix
            cache[:L_neg] = -L_matrix
            cache[:L_neg_source] = L_matrix
        end
        return cache[:L_neg]::AbstractMatrix, nothing
    end

    M_factor = _get_etd_mass_factor!(state, M_matrix)

    cache = state.timestepper_data
    if !haskey(cache, :L_eff) || get(cache, :L_eff_source, nothing) !== L_matrix
        # Sparse LU supports dense RHS blocks. ETD already requires dense matrix
        # functions; enforce its size bound before materializing this block.
        size(L_matrix, 1) <= _ETD_DENSE_MAX_SIZE || throw(ArgumentError(
            "ETD matrix exponential requires dense O(n²) storage; use RK222/SBDF2 " *
            "for systems larger than $_ETD_DENSE_MAX_SIZE coefficients."))
        cache[:L_eff] = M_factor \ Matrix(L_matrix)   # M^{-1} * L (cached, positive)
        cache[:L_eff_neg] = -cache[:L_eff]    # Negated version (cached)
        cache[:L_eff_source] = L_matrix
    end

    # Negate to convert from LHS form (M*dX/dt + L*X = F)
    # to RHS form (dX/dt = -M^{-1}*L*X + M^{-1}*F)
    return cache[:L_eff_neg]::AbstractMatrix, M_factor
end

"""
    _get_linear_operator_lhs!(state, L_matrix, M_matrix) -> (L_lhs, M_factor)

Compute the **LHS-form** mass-inverse-applied linear operator for IMEX-RK methods:

    L_lhs = +M^{-1} * L_matrix

This preserves the sign of L_matrix (LHS convention: `M*dX/dt + L*X = F`),
applying only the mass-matrix inverse.  IMEX-RK methods can then form
`(I + dt*a*L_lhs)` for the implicit solve, consistent with the standard
IMEX-RK formulation where L appears with a positive sign on the LHS.

When `M_matrix === nothing`, the mass matrix is treated as identity and
the result is simply `+L_matrix`.

Returns `(L_lhs, M_factor)` where `M_factor` is the factorized mass matrix
(or `nothing` if no mass matrix).

See also: [`_get_linear_operator_eff!`](@ref) for the negated (RHS-form) version.
"""
function _get_linear_operator_lhs!(state::TimestepperState, L_matrix::AbstractMatrix,
                                    M_matrix::Union{Nothing, AbstractMatrix})
    if M_matrix === nothing
        # No mass matrix: L_lhs = +L_matrix  (preserve LHS sign)
        return L_matrix, nothing
    end

    M_factor = _get_mass_factor!(state, M_matrix)
    if M_factor === nothing
        # Singular mass (DAE system) — treat M as identity
        return L_matrix, nothing
    end

    cache = state.timestepper_data
    if !haskey(cache, :L_eff) || get(cache, :L_eff_source, nothing) !== L_matrix
        cache[:L_eff] = M_factor \ L_matrix   # M^{-1} * L (cached, positive)
        cache[:L_eff_source] = L_matrix
    end

    # Return positive M^{-1}*L (LHS convention)
    return cache[:L_eff]::AbstractMatrix, M_factor
end

function _apply_mass_inverse!(dest::AbstractVector, ::Nothing, vec::AbstractVector)
    dest === vec || copyto!(dest, vec)
    return dest
end

function _apply_mass_inverse!(dest::AbstractVector, M_factor::F, vec::AbstractVector) where {F}
    ldiv!(dest, M_factor, vec)
    return dest
end

"""
    _get_problem_matrix(problem, key)

Fetch a matrix from `problem.compiled` ensuring it resides on CPU memory.
If a compiled configuration matrix is a GPU array, it is copied back once and
the canonical compiled slot plus compatibility mirror are updated in place.
"""
function _get_problem_matrix(problem::Problem, key::AbstractString)::Union{Nothing, AbstractMatrix}
    key_str = key isa String ? key : String(key)
    compiled = compiled_problem(problem)
    matrix = if key_str == "L_matrix"
        compiled.linear_matrix
    elseif key_str == "M_matrix"
        compiled.mass_matrix
    else
        throw(ArgumentError("Unknown compiled problem matrix key: $key_str"))
    end
    matrix === nothing && return nothing
    _warn_identity_approximated_matrix(problem, key_str)
    result = _ensure_cpu_matrix!(problem, key_str, matrix)
    return result isa AbstractMatrix ? result : nothing
end

"""Warn when a global matrix that folded an operator in as identity is handed out.

The spectral builder has no matrix for several operators (`Lift`, `Laplacian`,
`Gradient`, `Divergence`, …) and approximates them as identity-on-operand, which makes
the global L/M wrong for those terms. It used to warn while BUILDING — but the global
matrices are built for every problem and then discarded whenever per-mode subproblems
exist, which is the usual case for anything with a Chebyshev direction. Users running a
perfectly correct subproblem solve were told, once per operator per rank, that "the
implicit solve will be wrong".

Warning here instead means it fires only when a caller actually takes the matrix."""
function _warn_identity_approximated_matrix(problem::Problem, key_str::AbstractString)
    ops = compiled_problem(problem).identity_approx_ops
    isempty(ops) && return nothing
    @warn "Implicit global matrix ($key_str) folded in operator(s) $(join(ops, ", ")) as " *
          "IDENTITY-on-operand, because the spectral builder has no matrix for them. Any " *
          "implicit solve using this matrix is wrong for those terms. The per-subproblem " *
          "path does not use this matrix and is unaffected; reaching here means the solve " *
          "fell back to the global path." maxlog=3
    return nothing
end

function _ensure_cpu_matrix!(problem::Problem, key::String, matrix)
    if matrix isa AbstractArray && is_gpu_array(matrix)
        # Config-matrix normalization (L/M operator matrices are consumed by
        # host-side factorization), not field-state staging — but say so loudly:
        # a user who built the matrix on device should know it now lives on host.
        @warn "Timestepper parameter \"$key\" was provided as a GPU array; " *
              "downloading it to CPU for host-side factorization (one-time, " *
              "config only — field state is never staged through CPU)." maxlog=1
        cpu_matrix = Array(matrix)
        compiled = compiled_problem(problem)
        key == "L_matrix" ? (compiled.linear_matrix = cpu_matrix) :
                            (compiled.mass_matrix = cpu_matrix)
        problem.parameters[key] = cpu_matrix  # compatibility mirror
        return cpu_matrix
    end
    return matrix
end

"""
    get_cached_forcing(state::TimestepperState)

Get the cached forcing array. Returns nothing if no forcing is configured.
"""
function get_cached_forcing(state::TimestepperState)
    if state.forcing !== nothing
        return state.forcing.cached_forcing
    end
    return nothing
end

"""
    _update_registered_forcings!(solver::InitialValueSolver, sim_time::Float64, dt::Float64,
                                 forcing_type=Forcing)

Update registered forcings belonging to `forcing_type`. Stochastic forcings are
updated once at the beginning of each timestep; deterministic forcings are
evaluated at the time requested by each RHS evaluation. The default updates all
registered forcings for callers explicitly requesting a complete refresh.
"""
function _update_registered_forcings!(solver::InitialValueSolver, sim_time::Float64,
                                      dt::Float64, ::Type{F}=Forcing) where {F<:Forcing}
    problem = solver.problem

    # Check if problem has stochastic_forcings field (only InitialValueProblem does)
    if !hasfield(typeof(problem), :stochastic_forcings)
        return
    end

    # Generate forcing for each registered forcing
    for (var_idx, forcing) in problem.stochastic_forcings
        forcing isa F || continue
        var_idx <= length(solver.state) || throw(ArgumentError(
            "Registered forcing targets state index $var_idx, but the solver has " *
            "only $(length(solver.state)) state fields.",
        ))
        _generate_one_forcing!(forcing, sim_time, dt, solver.state[var_idx])
    end
end

# Keep the last accepted draw available until the step succeeds. These buffers
# follow the forcing's backend and are reused at every timestep.
_forcing_step_arrays(f::StochasticForcing) = (f.cached_forcing, f.random_phases)
_forcing_step_arrays(f::SeparableStochasticForcing) =
    (f.cached_forcing, f.random_phases, f.fourier_realization)

mutable struct ForcingStepSnapshot{R,A,T}
    rng::R
    arrays::A
    dt::T
    last_update_time::Float64
end

function _save_forcing_step!(state, problem)
    snapshots = nothing
    for forcing in values(problem.stochastic_forcings)
        forcing isa Union{StochasticForcing,SeparableStochasticForcing} || continue
        if snapshots === nothing
            snapshots = get!(IdDict, state.timestepper_data, :forcing_step_snapshots)
        end
        buffers = _forcing_step_arrays(forcing)
        snapshot = get!(snapshots, forcing) do
            ForcingStepSnapshot(copy(forcing.rng), map(similar, buffers),
                                forcing.dt, forcing.last_update_time)
        end
        copy!(snapshot.rng, forcing.rng)
        foreach(copyto!, snapshot.arrays, buffers)
        snapshot.dt = forcing.dt
        snapshot.last_update_time = forcing.last_update_time
    end
    return snapshots
end

function _restore_forcing_step!(snapshots, problem)
    snapshots === nothing && return
    for forcing in values(problem.stochastic_forcings)
        snapshot = get(snapshots, forcing, nothing)
        snapshot === nothing && continue
        copy!(forcing.rng, snapshot.rng)
        foreach(copyto!, _forcing_step_arrays(forcing), snapshot.arrays)
        forcing.dt = snapshot.dt
        forcing.last_update_time = snapshot.last_update_time
    end
end

# Function barrier: `forcing` is abstract in the dict, but here dispatch
# specializes on its concrete type, so the dt check and generation compile
# without runtime reflection overhead.
function _generate_one_forcing!(forcing, sim_time::Float64, dt::Float64,
                                target_field=nothing)
    # Update dt if it changed
    if hasfield(typeof(forcing), :dt) && forcing.dt != dt
        set_dt!(forcing, dt)
    end

    # Generate new forcing realization
    # Substep=1 ensures forcing is actually regenerated (not just cached)
    generate_forcing!(forcing, sim_time, 1)
end

function _generate_one_forcing!(forcing::DeterministicForcing,
                                sim_time::Float64, dt::Float64,
                                target_field::ScalarField)
    # A deterministic forcing is a pure function of (grid, t), so a second RHS
    # evaluation at the same stage time would regenerate identical values and
    # pay another forward transform — a collective PencilFFT on a distributed
    # field. The memo lives only inside one `step!`, so an edited parameter is
    # always picked up on the next step.
    scratch_current = forcing.spectral_scratch
    if forcing.staged_time == sim_time && scratch_current !== nothing &&
       scratch_current.dist === target_field.dist &&
       scratch_current.bases === target_field.bases &&
       scratch_current.scales == target_field.scales &&
       scratch_current.dtype === target_field.dtype
        return nothing
    end

    n_dims = length(forcing.field_size)
    length(target_field.bases) == n_dims || throw(ArgumentError(
        "DeterministicForcing has $n_dims dimensions, but target field " *
        "'$(target_field.name)' has $(length(target_field.bases)) bases.",
    ))

    # User forcing functions are ordinary Julia code with Float64 constants and a
    # Float64 `sim_time`. Evaluate them on device grids where the device runs
    # Float64; on a device without it (Metal) evaluate on the host —
    # `generate_forcing!` converts the values and uploads them.
    raw_grids = local_grids(target_field.dist, target_field.bases...;
                            scales=target_field.scales,
                            move_to_arch=_device_supports_float64(target_field.dist.architecture))
    local_shape = ntuple(axis -> length(raw_grids[axis]), n_dims)
    local_shape == forcing.field_size || throw(ArgumentError(
        "DeterministicForcing field_size $(forcing.field_size) does not match " *
        "the target field's local grid size $local_shape.",
    ))
    shaped_grids = ntuple(n_dims) do axis
        shape = ntuple(dim -> dim == axis ? local_shape[axis] : 1, n_dims)
        reshape(raw_grids[axis], shape)
    end
    generate_forcing!(forcing, shaped_grids, sim_time)

    # The RHS is assembled in COEFFICIENT space (`_add_registered_forcings_to_lazy_rhs!`),
    # but a deterministic forcing is evaluated on the physical grid. Transform it
    # with the target field's own transform so the coefficient image has the
    # target's exact layout (rfft half-grid, PencilArray decomposition, device).
    # Before this existed, the untyped `_matched_forcing_view` fallback sliced
    # the GRID values into the coefficient array: a registered
    # `DeterministicForcing` was applied as if its physical values were spectral
    # coefficients, and `dt(u) = 0` forced by `cos(x)` came out at half amplitude
    # with the wrong shape, without any error.
    scratch = forcing.spectral_scratch
    if scratch === nothing || scratch.dist !== target_field.dist ||
       scratch.bases !== target_field.bases || scratch.dtype !== target_field.dtype ||
       scratch.scales != target_field.scales
        scratch = _new_workspace_field(target_field, "_deterministic_forcing_scratch")
        forcing.spectral_scratch = scratch
    end
    scratch.current_layout = :g
    set_local_data!(get_grid_data(scratch), forcing.cached_forcing)
    coeff_data!(scratch)      # transform to :c; the view reads the coefficient buffer
    forcing.staged_time = sim_time
    return nothing
end

"""Drop every registered deterministic forcing's within-step memo.

Called once per `step!`, before any stage runs. Keeping the memo strictly inside
one step is what makes it safe: a parameter the user edits between steps cannot
be served from the previous step's realization.
"""
_invalidate_deterministic_forcing_memo!(solver::InitialValueSolver) =
    _invalidate_deterministic_forcing_memo!(solver.problem)

# `InitialValueSolver.problem` is typed by the abstract `Problem`, so which
# problem types carry `stochastic_forcings` is a dispatch question, not a
# `hasfield` question.
_invalidate_deterministic_forcing_memo!(::Problem) = nothing

function _invalidate_deterministic_forcing_memo!(problem::InitialValueProblem)
    for (_, forcing) in problem.stochastic_forcings
        forcing isa DeterministicForcing && (forcing.staged_time = NaN)
    end
    return nothing
end

"""
    _update_temporal_filters!(solver::InitialValueSolver, dt::Float64)

Update all temporal filters registered via `add_temporal_filter!`.
Called at the END of each timestep after the solution has been advanced.
"""
function _update_temporal_filters!(solver::InitialValueSolver, dt::Float64)
    problem = solver.problem

    # Check if problem has temporal_filters field (only InitialValueProblem does)
    if !hasfield(typeof(problem), :temporal_filters)
        return
    end

    # Skip if no filters registered
    if isempty(problem.temporal_filters)
        return
    end

    # Update each registered filter. The source field was resolved at
    # registration time (TemporalFilterRegistration), so no per-step name
    # lookup is needed.
    for (filter_name, reg) in problem.temporal_filters
        _update_one_filter!(filter_name, reg, dt)
    end
end

# Function barrier: specializes on the registration's concrete filter and
# field types, keeping the per-step update allocation-free.
function _update_one_filter!(filter_name::Symbol, reg::TemporalFilterRegistration, dt::Float64)
    source_var = reg.source_field

    # Get the physical space data from the variable
    if source_var isa ScalarField
        data = grid_data!(source_var)
    elseif source_var isa VectorField
        # For vector fields, use first component's grid data
        data = grid_data!(source_var.components[1])
    elseif hasproperty(source_var, :data)
        data = getfield(source_var, :data)
    else
        @warn "Cannot find data for variable $(reg.source)"
        return nothing
    end

    update!(reg.filter, data, dt)
    return nothing
end

"""
    _workspace_count(timestepper)

Return the number of workspace field sets needed for a timestepper.
"""
# Field-native explicit RK keeps one mutable stage state plus one retained RHS
# state per stage. The global/subproblem paths keep their own storage, and the
# distributed diagonal path needs only one state per stage, so this is the
# tight upper bound shared by all RK dispatches.
#
# This reservation is used for direct TimestepperState construction. Solver
# states start empty and grow on demand, so a matrix-based stepper need not
# reserve the field-native stepper's full-volume scratch.
_workspace_count(ts::Union{RK111, RK222, RK443, RKGFY, RKSMR}) = ts.stages + 1
_workspace_count(::Union{CNAB1, CNAB2, SBDF1, SBDF2, SBDF3, SBDF4}) = 2
_workspace_count(::Union{ETD_RK222, ETD_CNAB2, ETD_SBDF2}) = 3

# Diagonal-IMEX RK pools one Y set AND one F set per stage (the F sets used to
# be per-step `copy_state` allocations).
_workspace_count(ts::Union{DiagonalIMEX_RK222, DiagonalIMEX_RK443}) = 2 * ts.stages

_workspace_count(::DiagonalIMEX_SBDF2) = 4  # Stage storage for diagonal IMEX multistep
_workspace_count(::TimeStepper) = 2  # Default fallback

"""
    get_workspace_field!(state::TimestepperState, template::ScalarField, idx::Int)

Get an owned workspace field, allocating and retaining missing slots on demand.
"""
function get_workspace_field!(state::TimestepperState, template::ScalarField, idx::Int)
    idx >= 1 || throw(ArgumentError("workspace index must be positive"))
    if idx > length(state.workspace_fields)
        current = state.history[end]
        for slot in (length(state.workspace_fields) + 1):idx
            # Fill skipped slots in the canonical flattened state order. The
            # requested slot keeps its caller's template, including its name.
            source = slot == idx || isempty(current) ? template : current[mod1(slot, length(current))]
            push!(state.workspace_fields,
                  _new_workspace_field(source, source.name))
        end
        state.workspace_allocated = true
    end
    ws = state.workspace_fields[idx]
    # Never rename an existing slot: diagonal operand matching uses field names.
    ws.current_layout = :g
    return ws
end

"""
    _workspace_field_state!(state, key, template, set_index)

Return a cached state-vector container whose fields refer to one reusable
workspace set. `set_index` is one-based; only the small host container is cached
here, while the field storage remains owned by `state.workspace_fields`.
"""
function _workspace_field_state!(state::TimestepperState, key::Symbol,
                                 template::Vector{F}, set_index::Int) where {F<:ScalarField}
    cached = get(state.timestepper_data, key, nothing)
    if cached isa Vector{F} && length(cached) == length(template)
        return cached
    end

    n_fields = length(template)
    fields = Vector{F}(undef, n_fields)
    offset = (set_index - 1) * n_fields
    @inbounds for i in 1:n_fields
        fields[i] = get_workspace_field!(state, template[i], offset + i)
    end
    state.timestepper_data[key] = fields
    return fields
end

"""Return cached containers for `stages` distinct workspace-backed field sets."""
function _workspace_stage_states!(state::TimestepperState, key::Symbol,
                                  template::Vector{F}, stages::Int,
                                  first_set::Int) where {F<:ScalarField}
    cached = get(state.timestepper_data, key, nothing)
    if cached isa Vector{Vector{F}} && length(cached) == stages &&
       all(fields -> length(fields) == length(template), cached)
        return cached
    end

    fields = Vector{Vector{F}}(undef, stages)
    for s in 1:stages
        n_fields = length(template)
        stage = Vector{F}(undef, n_fields)
        offset = (first_set + s - 2) * n_fields
        @inbounds for i in 1:n_fields
            stage[i] = get_workspace_field!(state, template[i], offset + i)
        end
        fields[s] = stage
    end
    state.timestepper_data[key] = fields
    return fields
end

"""Copy one field-state into another without allocating field storage.
`preserve_layout=true` copies coefficient buffers directly for `:c` sources
(no transforms) — see `copy_field_data!`."""
function _copy_field_state!(dest::Vector{<:ScalarField}, src::Vector{<:ScalarField};
                            preserve_layout::Bool=false)
    @inbounds for i in eachindex(dest, src)
        copy_field_data!(dest[i], src[i]; preserve_layout)
    end
    return dest
end

"""Acquire the state dropped from the previous one-entry history rotation."""
function _acquire_recycled_history_state!(state::TimestepperState, key::Symbol,
                                          current::V;
                                          preserve_layout::Bool=false,
                                          copy_current::Bool=true) where {V<:Vector{<:ScalarField}}
    recycled = get(state.timestepper_data, key, nothing)
    if recycled isa Vector{<:ScalarField} && length(recycled) == length(current)
        # History containers may widen to `Vector{ScalarField}` even though the
        # fields they hold retain the exact same concrete storage type as
        # `current`. Compare the realized element types instead of rejecting
        # reusable storage solely because the outer vector types differ.
        compatible = true
        @inbounds for i in eachindex(recycled, current)
            if typeof(recycled[i]) !== typeof(current[i])
                compatible = false
                break
            end
        end
        if compatible
            state.timestepper_data[key] = nothing
            return copy_current ? _copy_field_state!(recycled, current; preserve_layout) : recycled
        end
    end

    state.timestepper_data[key] = nothing
    return copy_state(current)
end

"""Push a state into a one-entry history and retain the dropped storage."""
function _push_recycled_history_state!(state::TimestepperState, key::Symbol, new_state)
    return _push_trim_recycle!(state.history, new_state, 1, state, key)
end

"""Push into a bounded history vector and stash the dropped storage under `key`
for `_acquire_recycled_history_state!` to reuse — the depth-N generalization of
`_push_recycled_history_state!` (which is hard-wired to `state.history` at
depth 1)."""
@inline function _push_trim_recycle!(vec::Vector, item, max_len::Int,
                                     state::TimestepperState, key::Symbol)
    push!(vec, item)
    while length(vec) > max_len
        state.timestepper_data[key] = popfirst!(vec)
    end
    return vec
end

"""
    copy_field_data!(dest::ScalarField, src::ScalarField; preserve_layout=false)

Copy field data in-place without allocation.

By default both fields are normalized to `:g` first — which BACKWARD-transforms
a `:c` source and costs the caller a forward transform if it needs `:c` again
(a full FFT round-trip per copy in a coefficient-space stepper).
`preserve_layout=true` instead copies the coefficient buffer directly when the
source sits in `:c` and the buffers line up, leaving `dest` in `:c` with zero
transforms; it falls back to the grid path when they don't.

GPU-aware: Uses copyto!() which works on both CPU and GPU arrays.
Both source and destination should be on the same architecture.
"""
function copy_field_data!(dest::ScalarField, src::ScalarField; preserve_layout::Bool=false)
    # Skip 0D fields (tau variables) which have no spatial data
    if isempty(src.bases) || isempty(dest.bases)
        return
    end

    # Ensure source has data before trying to copy
    if get_grid_data(src) === nothing && get_coeff_data(src) === nothing
        # Source has no data - nothing to copy
        @debug "copy_field_data!: source $(src.name) has no data, skipping"
        return
    end

    # Ensure destination has data allocated
    if get_grid_data(dest) === nothing && get_coeff_data(dest) === nothing
        # Try to allocate data for destination using same pattern as source
        if dest.domain !== nothing
            allocate_data!(dest)
        end
    end

    if preserve_layout && src.current_layout == :c
        src_coeff = get_coeff_data(src)
        dest_coeff = get_coeff_data(dest)
        if src_coeff !== nothing && dest_coeff !== nothing &&
           size(dest_coeff) == size(src_coeff) && eltype(dest_coeff) == eltype(src_coeff)
            copyto!(dest_coeff, src_coeff)
            dest.current_layout = :c
            return
        end
        # Buffers don't line up — fall through to the grid-normalizing path.
    end

    # Now do the actual copy
    ensure_layout!(src, :g)
    ensure_layout!(dest, :g)

    src_data = get_grid_data(src)
    dest_data = get_grid_data(dest)

    if src_data === nothing || dest_data === nothing
        @debug "copy_field_data!: cannot copy - src data=$(src_data !== nothing), dest data=$(dest_data !== nothing)"
        return
    end

    size(dest_data) == size(src_data) || throw(DimensionMismatch(
        "Cannot copy grid of size $(size(src_data)) into $(size(dest_data)) for $(dest.name)"))
    copyto!(dest_data, src_data)
    dest.current_layout = src.current_layout
end

"""
    get_previous_timestep(state::TimestepperState)

Get the previous timestep from the history (for variable timestep methods).
Returns current dt if history is empty.
"""
function get_previous_timestep(state::TimestepperState)
    if length(state.dt_history) >= 2
        return state.dt_history[end-1]
    end
    return state.dt  # Fallback to current timestep
end

"""
    update_timestep_history!(state::TimestepperState, dt::Float64)

Update the timestep history with the new timestep.
"""
function update_timestep_history!(state::TimestepperState, dt::Float64)
    # Update the current timestep so all step functions see the correct dt
    state.dt = dt

    max_history = get_max_timestep_history(state.timestepper)
    history = state.dt_history
    if length(history) < max_history
        push!(history, dt)
    else
        @inbounds for i in 1:(length(history) - 1)
            history[i] = history[i + 1]
        end
        history[end] = dt
    end
    return nothing
end

function _restore_timestep_history!(state::TimestepperState, previous_dt::Float64,
                                    previous_length::Int, oldest_dt::Float64)
    state.dt = previous_dt
    history = state.dt_history
    if length(history) > previous_length
        resize!(history, previous_length)
    elseif previous_length > 0
        @inbounds for i in previous_length:-1:2
            history[i] = history[i - 1]
        end
        history[1] = oldest_dt
    end
    return nothing
end

"""
    get_max_timestep_history(timestepper)

Return the maximum timestep history length needed for a timestepper.
"""
get_max_timestep_history(::Union{SBDF3, SBDF4}) = 4
get_max_timestep_history(::Union{SBDF2, CNAB2, ETD_CNAB2, ETD_SBDF2, DiagonalIMEX_SBDF2}) = 3
get_max_timestep_history(::TimeStepper) = 2

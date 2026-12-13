# -----------------------------------------------------------------------------
# InitialValueSolver runtime orchestration helpers.
#
# These helpers keep `step!(solver)` as a short lifecycle coordinator:
# refresh mutable problem inputs, ensure timestepper state, run the timestepper,
# sync public variables, then advance solver clocks/statistics.
# -----------------------------------------------------------------------------

"""Return a timestep that advances the Float64 simulation clock to a finite time."""
@inline function _checked_timestep(dt::Real, t::Float64)
    h = Float64(dt)
    isfinite(h) && h > 0 || throw(ArgumentError("dt must be finite and positive, got $dt"))
    target = t + h
    isfinite(target) && target > t ||
        throw(ArgumentError("dt=$h cannot advance the simulation clock from t=$t to a finite later time"))
    return h
end

"""Reassemble grid-dependent operators and seed new history after a live resize."""
function _sync_ivp_geometry!(solver::InitialValueSolver)
    for (i, (public_field, scales)) in enumerate(solver.state_geometry)
        (public_field.scales == scales && solver.state[i].scales == scales) && continue
        return _rebuild_resized_ivp!(solver)
    end
    return nothing
end

function _rebuild_resized_ivp!(solver::InitialValueSolver)
    problem = solver.problem
    public_state = collect_state_fields(problem.variables)
    for (i, (field, scales)) in enumerate(solver.state_geometry)
        live = solver.state[i]
        field.scales == scales && live.scales == scales && continue
        if (!isempty(field.bases) && _get_spectral_linear_operator(solver) !== nothing) ||
           haskey(problem.stochastic_forcings, i) ||
           any(reg -> field in scalar_components(reg.source_field), values(problem.temporal_filters))
            throw(ArgumentError("Field $(field.name) has a grid-dependent operator, forcing, or " *
                                "filter. Construct the solver and its attachment at the new resolution."))
        end
        if field.scales == scales
            field.scales = live.scales
        elseif live.scales != scales && live.scales != field.scales
            throw(ArgumentError("Conflicting grid scales for field $(field.name)"))
        end
    end

    old_state, old_plan, old_rhs = solver.state, solver.execution_plan, solver.rhs_plan
    try
        _reassemble_problem!(problem) do
            solver.state = public_state
            _assemble_ivp_geometry!(solver)
        end
    catch
        solver.state, solver.execution_plan, solver.rhs_plan = old_state, old_plan, old_rhs
        rethrow()
    end
    solver.timestepper_state = nothing
    for (i, field) in enumerate(public_state)
        solver.state_geometry[i] = (field, field.scales)
    end
    solver.geometry_version += UInt(1)
    return nothing
end

"""Keep the previous compiled equations and matrix mirrors if reassembly fails."""
function _reassemble_problem!(assemble, problem)
    old_compiled, old_equations = problem.compiled, problem.equation_data
    mirror_keys = ("L_matrix", "M_matrix", "F_vector", "subproblems")
    old_mirrors = Dict(k => problem.parameters[k] for k in mirror_keys if haskey(problem.parameters, k))
    try
        problem.compiled, problem.equation_data = CompiledProblem(), EquationIR[]
        reset_compiled_problem!(problem)
        return assemble()
    catch
        problem.compiled, problem.equation_data = old_compiled, old_equations
        foreach(k -> pop!(problem.parameters, k, nothing), mirror_keys)
        merge!(problem.parameters, old_mirrors)
        rethrow()
    end
end

"""Rebuild even when a real Fourier resize preserves the half-spectrum length."""
function _sync_bvp_geometry!(solver::BoundaryValueSolver)
    all(i -> solver.state[i].scales == solver.state_scales[i], eachindex(solver.state)) && return
    L, M, F, global_solver = _reassemble_problem!(solver.problem) do
        matrices = _bvp_matrices(solver.problem, solver.base)
        _build_bvp_subproblems!(solver)
        return matrices
    end
    solver.L_matrix, solver.M_matrix, solver.F_vector = L, M, F
    solver.global_solver = global_solver
    solver.factorization = nothing
    for (i, field) in enumerate(solver.state)
        solver.state_scales[i] = field.scales
    end
    return nothing
end

"""
    _refresh_step_boundary_conditions!(solver, dt)

Refresh time-dependent boundary conditions for the target time of the next
step. Pure space-only boundary conditions are populated at solver-build time
and are intentionally skipped here.
"""
function _refresh_step_boundary_conditions!(solver::InitialValueSolver, dt::Real)
    bcm = solver.problem.bc_manager
    if has_time_dependent_bcs(bcm)
        target_time = solver.sim_time + Float64(dt)
        update_time_dependent_bcs!(bcm, target_time)
        _apply_bc_values_to_equations!(solver, target_time)
        @debug "Refreshed BCs at t=$target_time"
    end
    return nothing
end

"""
    _ensure_timestepper_state!(solver, dt) -> TimestepperState

Create or update the timestepper state used by scheme-specific stepping code.
The solver's `dt` is updated here so all later runtime helpers observe one
authoritative timestep value.
"""
function _ensure_timestepper_state!(solver::InitialValueSolver, dt::Real)
    dt64 = Float64(dt)
    solver.dt = dt64
    _invalidate_deterministic_forcing_memo!(solver)
    if solver.timestepper_state === nothing
        # The selected stepping path acquires only the field scratch it uses.
        # Global/subproblem paths keep their own vector and mode workspaces.
        solver.timestepper_state = TimestepperState(solver.timestepper, dt64, solver.state;
                                                    workspace_sets=0)
    else
        update_timestep_history!(solver.timestepper_state, dt64)
    end
    return solver.timestepper_state
end

"""
    _sync_solver_from_timestepper!(solver)

Point `solver.state` at the newest timestepper history buffer, then bind the
user's `problem.variables` handles to the same storage. Storage includes the
authoritative layout, so changing either handle's grid or coefficient data is
immediately visible through the other handle without a per-step array copy.
"""
function _sync_solver_from_timestepper!(solver::InitialValueSolver)
    ts_state = solver.timestepper_state
    if ts_state !== nothing && !isempty(ts_state.history)
        solver.state = ts_state.history[end]
    end
    _alias_state_to_problem!(solver.problem, solver.state)
    return solver.state
end

"""Bind problem variables to live state or stage storage in flattened field order.

Share the complete storage object, including its layout flag, so transformations
and buffer replacements through either handle cannot leave the other stale.
Rebinding also leaves the previous storage independent for retained history.
"""
function _alias_state_to_problem!(problem::Problem, state::Vector{<:ScalarField})
    idx = 1
    @inline function bind!(comp)
        idx > length(state) && return
        s = state[idx]
        if comp !== s
            comp.storage = s.storage
            comp.layout = s.layout
            comp.scales = s.scales
            comp.transform_bundle = s.transform_bundle
            comp.fft_mode = s.fft_mode
        end
        idx += 1
        return
    end

    for var in problem.variables
        if isa(var, ScalarField)
            bind!(var)
        elseif isa(var, VectorField)
            for comp in var.components
                bind!(comp)
            end
        elseif isa(var, TensorField)
            for comp in vec(var.components)
                bind!(comp)
            end
        end
    end
    return problem
end

"""
    _advance_solver_clock!(solver, dt, step_time)

Advance simulation time, iteration count, and lightweight performance stats
after a successful step.
"""
function _advance_solver_clock!(solver::InitialValueSolver, dt::Real, step_time::Real)
    solver.sim_time += Float64(dt)
    solver.iteration += 1
    solver.performance_stats.total_time += Float64(step_time)
    solver.performance_stats.total_steps += 1
    return solver
end

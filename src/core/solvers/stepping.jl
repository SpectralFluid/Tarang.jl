# -----------------------------------------------------------------------------
# InitialValueProblem runtime entry point.
#
# Read this file first when tracing one solver step:
# 1. refresh time-dependent boundary conditions for the new step time
# 2. create or update `TimestepperState`
# 3. hand off to `timesteppers/dispatch.jl`
# 4. sync the final state back into `problem.variables`
#
# Scheme-specific stage logic lives in `src/core/timesteppers/step_*.jl`.
# -----------------------------------------------------------------------------

"""Advance solution by one time step using existing timestepper infrastructure

No `FieldPool` is installed for the step. `Future.evaluate` returns every
intermediate to the pool once `operate` has run (`future.jl`), which is only
sound if no one else still holds that intermediate — and dot product, cross
product and the RHS all keep several live at once. Installing a pool here made
those reissue the same buffer for different live values, silently. The recycling
that survived is the rotating result pools, whose contract is documented in
`src/core/module_contracts.jl`; `checkout_or_alloc` consequently always
allocates, which is the intended behaviour, not a fallback.
"""
function step!(solver::InitialValueSolver, dt::Real=solver.dt)
    _advance_step!(solver, dt)
    _write_scheduled_checkpoints!(solver)
    return solver
end

function _advance_step!(solver::InitialValueSolver, dt::Real)
    dt = _checked_timestep(dt, solver.sim_time)
    start_time = time()

    _sync_ivp_geometry!(solver)
    _refresh_step_boundary_conditions!(solver, dt)
    previous_state = solver.timestepper_state
    previous_dt = solver.dt
    previous_state_dt = previous_state === nothing ? previous_dt : previous_state.dt
    previous_length = previous_state === nothing ? 0 : length(previous_state.dt_history)
    oldest_dt = previous_length == 0 ? previous_dt : first(previous_state.dt_history)
    ts_state = _ensure_timestepper_state!(solver, dt)
    accepted_state = last(ts_state.history)

    try
        step!(ts_state, solver)
    catch step_error
        # The current step is recorded before dispatch so multistep formulas
        # can read it alongside accepted steps. Remove it if dispatch fails.
        solver.dt = previous_dt
        if previous_state === nothing
            solver.timestepper_state = nothing
        else
            _restore_timestep_history!(previous_state, previous_state_dt, previous_length, oldest_dt)
        end
        # An interpreted RHS can bind the public field handles to its predictor.
        # On the first step those handles also belong to the original solver.state.
        solver.state = accepted_state
        _alias_state_to_problem!(solver.problem, accepted_state)
        rethrow(step_error)
    end

    step_time = time() - start_time
    _sync_solver_from_timestepper!(solver)
    _advance_solver_clock!(solver, dt, step_time)

    # Filters read public field handles; commit the state and clock first so
    # they see the completed solution even if a filter update then throws.
    _update_temporal_filters!(solver, dt)
    return solver
end

function _write_scheduled_checkpoints!(solver::InitialValueSolver)
    for writer in solver.checkpointers
        if solver.iteration % writer.interval == 0
            _write_checkpoint!(solver, writer)
        end
    end
    return nothing
end

# Ordinals keep simulation-time callbacks anchored to the run's starting clock.
# Allow a few ulps of clock error at an interval boundary.
function _callback_period(interval::AbstractFloat, time, origin)
    interval > 0 || throw(ArgumentError("simulation-time callback interval must be positive"))
    elapsed = (time - origin) / interval
    return floor(elapsed + 8eps(max(abs(time), abs(origin), interval)) / interval)
end

# Wall-time stop is checked (and Bcast for rank agreement) only every
# `_WALL_CHECK_CADENCE` iterations rather than every step. The wall-clock budget
# is inherently soft, so the bounded ≤(cadence-1)-step overshoot is acceptable,
# and it cuts the per-step latency-bound Bcast by ~cadence×. `solver.iteration`
# is rank-lockstep, so the gate is rank-uniform (no deadlock from divergence).
const _WALL_CHECK_CADENCE = 16

# A controller provided by the caller may carry its own restart policy.
_resume_cfl_clock!(controller, solver) = nothing
_begin_output_run!(handler, pickup) = nothing

# Solver execution control
"""Check if solver should continue"""
function proceed(solver::InitialValueSolver)
    if solver.sim_time >= solver.stop_sim_time
        return false
    end

    if solver.iteration >= solver.stop_iteration
        return false
    end

    if isfinite(solver.stop_wall_time) && (solver.iteration % _WALL_CHECK_CADENCE == 0)
        wall_stop = (time() - solver.wall_time_start) >= solver.stop_wall_time
        # Wall-clock time differs per rank, so ranks could otherwise decide to stop on
        # DIFFERENT iterations and deadlock the next collective step!. Agree on rank 0's
        # decision (broadcast) so every rank exits the loop together.
        comm = solver_comm(solver.problem)
        if comm !== nothing && MPI.Initialized() && MPI.Comm_size(comm) > 1
            ref = Ref(wall_stop)
            MPI.Bcast!(ref, 0, comm)
            wall_stop = ref[]
        end
        wall_stop && return false
    end

    return true
end

"""
    run!(solver; stop_time=Inf, stop_iteration=typemax(Int), stop_wall_time=Inf,
         callbacks=[], log_interval=100, progress=true, pickup=false, checkpoint_at_end=false)

Run a simulation loop to completion with optional callbacks and progress reporting.

This eliminates the standard simulation boilerplate. Instead of:
```julia
while proceed(solver)
    step!(solver)
    if solver.iteration % 100 == 0
        @info "Step \$(solver.iteration), t=\$(solver.sim_time)"
    end
end
```

Use:
```julia
run!(solver; stop_time=10.0, log_interval=100)
```

# Checkpoint restart

Register a `Checkpointer` with `add_checkpointer!`. Pass `pickup=true` to
restore the writer's latest checkpoint, or `pickup=N` for a
specific saved iteration. A checkpoint path can also be passed directly as
`pickup=path`. Recreate the problem and its forcing before pickup. Stop times
and iterations are absolute. A picked-up run begins output on its next step.
Set `checkpoint_at_end=true` to save the final iteration, including when it
falls between scheduled writes. With no registered writer this replaces
`checkpoint.nc` (the `checkpoint/` directory under MPI).

# Callbacks

Callbacks are `(interval, function)` tuples. The function receives the solver:
```julia
run!(solver; stop_time=10.0, callbacks=[
    (10,  s -> @info "Energy: \$(energy(s))"),
    (100, s -> @info "Reached iteration \$(s.iteration)")
])
```

`interval` can be:
- `Int`: execute every N iterations
- `Float64`: execute every T simulation time units
"""
function run!(solver::InitialValueSolver;
              stop_time::Real=Inf,
              stop_iteration::Integer=typemax(Int),
              stop_wall_time::Real=Inf,
              cfl=nothing,
              outputs::AbstractVector=Any[],
              callbacks::Vector=Pair[],
              log_interval::Integer=0,
              progress::Bool=true,
              pickup::Union{Bool,Integer,AbstractString}=false,
              checkpoint_at_end::Bool=false)

    if pickup !== false
        if pickup isa AbstractString
            load_state!(solver, pickup)
        else
            length(solver.checkpointers) == 1 || throw(ArgumentError(
                "pickup by iteration requires exactly one registered Checkpointer; " *
                "use add_checkpointer! or pass a checkpoint path to pickup"))
            iteration = pickup === true ? :latest : pickup
            restart!(solver, only(solver.checkpointers); iteration)
        end
        _resume_cfl_clock!(cfl, solver)
        if progress
            @info "Resuming from checkpoint at iteration $(solver.iteration), t=$(solver.sim_time)"
        end
    end
    start_iteration = solver.iteration

    solver.stop_sim_time = Float64(stop_time)
    solver.stop_iteration = Int(stop_iteration)
    solver.stop_wall_time = Float64(stop_wall_time)
    solver.wall_time_start = time()

    # Output handlers to process each step: those passed via `outputs=` plus any
    # auto-registered on the solver by `add_file_handler(path, solver, vars)`.
    all_outputs = collect(Any, outputs)
    if solver.evaluator !== nothing && hasproperty(solver.evaluator, :output_handlers)
        for h in solver.evaluator.output_handlers
            (h in all_outputs) || push!(all_outputs, h)
        end
    end

    foreach(h -> _begin_output_run!(h, pickup), all_outputs)

    # Track last callback times for time-based intervals
    callback_origin = solver.sim_time
    callback_periods = zeros(Float64, length(callbacks))

    if progress
        @info "Starting simulation: dt=$(solver.dt), stop_time=$stop_time, stop_iteration=$stop_iteration"
    end

    wall_start = time()

    # Write an initial snapshot (iteration 0) so the first frame is captured,
    # matching the typical manual `process!(h)` placed before the loop.
    if pickup === false
        for h in all_outputs
            process!(h)
        end
    end

    while proceed(solver)
        # Adaptive timestep from a CFL controller, if supplied — lets CFL-driven
        # runs use run! too (no manual while-loop just to call compute_timestep).
        _advance_step!(solver, cfl === nothing ? solver.dt : compute_timestep(cfl))

        # Auto-process registered output handlers. Each handler gates its own
        # cadence (sim_dt/iter/wall_dt) via should_write, so this is a no-op on
        # non-output steps — the user no longer needs a manual process!(h) call
        # in the step loop (easy to forget / silently drops output).
        for h in all_outputs
            process!(h)
        end

        # Log progress
        if log_interval > 0 && solver.iteration % log_interval == 0
            elapsed = time() - wall_start
            rate = (solver.iteration - start_iteration) / max(elapsed, 1e-10)
            @info "Step $(solver.iteration), t=$(round(solver.sim_time; digits=6)), " *
                  "wall=$(round(elapsed; digits=1))s, rate=$(round(rate; digits=1)) steps/s"
        end

        # Execute callbacks
        for (idx, cb) in enumerate(callbacks)
            interval, func = cb
            if interval isa Integer
                solver.iteration % interval == 0 && func(solver)
            else
                period = _callback_period(interval, solver.sim_time, callback_origin)
                if period > callback_periods[idx]
                    func(solver)
                    callback_periods[idx] = period
                end
            end
        end
        _write_scheduled_checkpoints!(solver)
    end

    if checkpoint_at_end
        if isempty(solver.checkpointers)
            _write_checkpoint!(solver, Checkpointer("checkpoint"))
        else
            for writer in solver.checkpointers
                # A step on the writer's cadence already published this generation.
                if solver.iteration == start_iteration || solver.iteration % writer.interval != 0
                    _write_checkpoint!(solver, writer)
                end
            end
        end
    end

    # Finalize output handlers (stamp final metadata; data is already flushed
    # per write). Guarded so a misbehaving close! cannot abort a finished run.
    for h in all_outputs
        try
            close!(h)
        catch e
            @warn "Failed to close output handler" exception=e
        end
    end

    elapsed = time() - wall_start
    if progress
        @info "Simulation complete: $(solver.iteration - start_iteration) steps, iteration=$(solver.iteration), " *
              "t=$(round(solver.sim_time; digits=6)), wall=$(round(elapsed; digits=1))s"
    end

    return solver
end

# Boundary value solver
"""Solve boundary value problem"""
function solve!(solver::BoundaryValueSolver)
    start_time = time()
    _solve_bvp!(solver, solver.problem)
    solve_time = time() - start_time
    solver.performance_stats.total_time += solve_time
    solver.performance_stats.total_solves += 1
    return solver
end

function _solve_bvp!(solver::BoundaryValueSolver, ::LinearBoundaryValueProblem)
    solution = solve_linear!(solver; collect_scattered=false)
    solution === nothing || copy_solution_to_fields!(solver.state, solution)
end

function _solve_bvp!(solver::BoundaryValueSolver, ::NonlinearBoundaryValueProblem)
    any(_field_uses_gpu, solver.state) && error(
        "GPU nonlinear boundary-value solves are not device-native; CPU fallback is disabled.")
    solve_nonlinear!(solver)
end

"""Solve linear boundary value problem.

Preferred path: solve PER-FOURIER-MODE subproblem (`L_sp x = F_sp`, scatter back),
reusing the same machinery as the InitialValueProblem timestepper. Each subproblem is a small
square tau system over the coupled (Chebyshev) dimension for one separable mode,
so the single-mode operator matrices are correct. Falls back to the (legacy)
global `L \\ F` solve only when no per-mode subproblems are available.
"""
function solve_linear!(solver::BoundaryValueSolver; collect_scattered::Bool=true)
    _sync_bvp_geometry!(solver)
    sps = solver.subproblems
    gpu_state = any(_field_uses_gpu, solver.state)
    if !isempty(sps) && any(sp -> sp.L_min !== nothing, sps)
        _solve_bvp_per_subproblem!(solver)
        # The state is already updated. Only a direct CPU caller requesting
        # the legacy solution vector needs to pack all the fields again.
        return collect_scattered && !gpu_state ? fields_to_vector(solver.state) : nothing
    end
    gpu_state && error(
        "GPU linear boundary-value solve has no device-native subproblem path; " *
        "CPU fallback is disabled.")

    # From here the solve consumes the GLOBAL forcing vector, which can only carry a
    # scalar per equation block: `build_forcing_vector` writes zero for any RHS that
    # is not a bare constant. Solving with that vector returns an answer wrong by
    # exactly the dropped forcing, and a zero looks like a legitimate result — so
    # refuse rather than return it.
    dropped = _global_forcing_dropped_equations(solver.problem)
    isempty(dropped) || error(
        "Linear BVP: the right-hand side of equation(s) $(join(dropped, ", ")) is not a " *
        "constant, and this solve has no per-mode subproblems, so it would use the " *
        "global forcing vector — which carries only constants and writes every other " *
        "RHS as zero. The result would be wrong by exactly that forcing, with no " *
        "error. A field- or expression-valued RHS needs the per-subproblem path, " *
        "which requires a coupled (non-Fourier) direction such as a Chebyshev axis.")

    if solver.global_solver !== nothing
        return MatSolvers.solve(solver.global_solver, solver.F_vector)
    end
    return solver.L_matrix \ solver.F_vector
end

# Build a solver for a subproblem's L_min, with SPQR → dense fallbacks for
# rank-revealing / awkward tau systems (mirrors the InitialValueProblem `_get_or_build_lhs!`).
function _factor_bvp_matrix(sp::Subproblem, choice)
    st = _subproblem_solver_type(choice)
    kwargs = _subproblem_solver_kwargs(choice)
    try
        return MatSolvers.solver_instance(st, sp.L_min; kwargs...), false
    catch err
        if _gpu_subproblem_execution(sp)
            pinned = _gpu_singular_factorization(sp, st, sp.L_min, kwargs, "boundary-value system")
            pinned !== nothing && return (pinned, true)
            error("GPU BVP factorization with $(st) failed; CPU SPQR/dense fallback is disabled. " *
                  "Original error: $(sprint(showerror, err))")
        end
        try
            return MatSolvers.solver_instance(MatSolvers.SPQRSolver, sp.L_min), false
        catch qr_err
            # Dense `A \ b` is the documented last tier, but record WHY both sparse
            # factorizations declined — otherwise the drop to dense is invisible.
            @warn "BVP: $(st) and sparse QR both failed to factor L_min; falling back to a " *
                  "dense solve for group=$(sp.group)" maxlog = 1 exception = qr_err
            return Matrix(sp.L_min), false
        end
    end
end

function _same_bvp_entries(A::SparseMatrixCSC, saved::SparseMatrixCSC)
    return A.colptr == saved.colptr && rowvals(A) == rowvals(saved) &&
           isequal(nonzeros(A), nonzeros(saved))
end

function _bvp_lhs_solver(sp::Subproblem)
    choice = sp.solver.base.matsolver
    # A Newton step builds a fresh Jacobian on every iteration.
    sp.problem isa NonlinearBoundaryValueProblem && return first(_factor_bvp_matrix(sp, choice))
    L = sp.L_min
    cached = sp.runtime.bvp_solver
    if cached !== nothing && cached.matrix === L && cached.choice === choice &&
       _same_bvp_entries(L, cached.snapshot)
        return cached.factor
    end
    factor, pinned = _factor_bvp_matrix(sp, choice)
    sp.runtime.L_backend = nothing
    # L_min is publicly mutable. Equality with an independent snapshot also
    # detects in-place edits, including changes to its sparsity pattern.
    sp.runtime.bvp_solver = _BVPFactorization(L, copy(L), choice, factor, pinned)
    return factor
end

# Per-Fourier-mode steady solve: assemble each subproblem RHS (PDE forcing via
# gather_eqn_F!, BC rows via gather_alg_F!/apply_bc_override!), solve, scatter.
# A separate slot per RHS component keeps vector and scalar equation blocks
# independent of state-variable order (including auxiliary tau variables).
function _bulk_forcing_fields(problem, state, equations, rhs_key)
    fields = ScalarField[]
    targets = [Int[] for _ in problem.equation_data]
    slots = IdDict{Any,Int}()
    for i in equations
        eq = problem.equation_data[i]
        expr = get(eq, rhs_key, nothing)
        rhs_key == "F_expr" && expr === nothing && (expr = get(eq, "F", nothing))
        _is_zero_F_expr(expr) && continue
        template = _equation_forcing_template(eq, state)
        value = evaluate_solver_expression(expr, problem.variables; layout=:g, template)
        components = scalar_components(value)
        for component in components
            _check_solver_grid(template, component, "Equation forcing")
        end
        n = sum(_coeff_space_dofs, components)
        repetitions = value isa ScalarField && n > 0 ? div(eq.equation_size, n) : 1
        n * repetitions == eq.equation_size || throw(DimensionMismatch(
            "equation $i has $(eq.equation_size) rows, but its forcing has $n coefficients"))
        for _ in 1:repetitions, component in components
            slot = get!(slots, component) do
                push!(fields, component)
                length(fields)
            end
            push!(targets[i], slot)
        end
    end
    return fields, targets
end

function _bulk_equation_indices(sp)
    cheb = _subproblem_cheb_basis_from_sp(sp)
    sizes = _subproblem_eqn_sizes(sp)
    return findall(eachindex(sizes)) do i
        cheb === nothing ? _equation_output_dofs(sp.problem.equation_data[i].lhs) > 1 :
                           _is_bulk_eqn_size(sizes[i], cheb.meta.size)
    end
end

function _solve_bvp_per_subproblem!(solver::BoundaryValueSolver)
    problem = solver.problem
    state = solver.state
    sps = solver.subproblems
    pde_F, bvp_targets = _bulk_forcing_fields(problem, state,
                                               _bulk_equation_indices(first(sps)), "F_expr")

    # Distributed Cheb-Fourier: the per-mode gather/scatter needs each rank to own
    # a subset of Fourier modes with FULL Chebyshev-COEFF columns, but the coeff
    # data lives in the PencilFFT-output pencil (Chebyshev axis DECOMPOSED, kept in
    # grid space). Transpose state AND the forcing into the Chebyshev-local solve
    # pencil ONCE, OUTSIDE the loop (one collective per field, identical on every
    # rank), then undo afterwards — mirroring the InitialValueProblem subproblem steppers
    # (step_subproblem_rk.jl). No-op for serial / non-mixed fields. Without this
    # the gather indexes the wrong pencil → DimensionMismatch or wrong solution at
    # np>=2.
    dist = isempty(sps) ? nothing : sps[1].dist
    _state_stash = to_solve_layout!(state, dist)
    _F_stash = to_solve_layout!(pde_F, dist)
    try
        local_rhs_norm = _collectively(dist, "assemble boundary-value forcing") do
            largest = 0.0
            for sp in sps
                sp.L_min === nothing && continue
                sp.runtime.eqn_targets = bvp_targets
                n_eq = size(sp.L_min, 1)
                rhs = _sp_stage_vector!(sp, :bvp_rhs, n_eq)
                gather_eqn_F!(rhs, sp, solver, pde_F, state)
                alg_f = _sp_stage_vector!(sp, :bvp_algebraic_rhs, n_eq)
                gather_alg_F!(alg_f, sp)
                apply_bc_override!(rhs, alg_f, sp, 1.0)
                largest = max(largest, norm(rhs))
            end
            largest
        end
        # A theoretically zero mode can contain FFT roundoff from the forcing
        # in another mode, including one owned by a different rank.
        rhs_norm = dist.size > 1 ? MPI.Allreduce(local_rhs_norm, MPI.MAX, dist.comm) : local_rhs_norm
        _collectively(dist, "boundary-value solve") do
            for sp in sps
                sp.L_min === nothing && continue
                n_eq = size(sp.L_min, 1)
                rhs = _sp_stage_vector!(sp, :bvp_rhs, n_eq)
                x = _sp_stage_vector!(sp, :bvp_solution, size(sp.L_min, 2))
                factor = _bvp_lhs_solver(sp)
                if factor isa MatSolvers.SPQRSolver
                    MatSolvers.solve!(x, factor, rhs; require_consistent=true,
                                      system="boundary-value", rhs_norm)
                else
                    _solve_cached_system!(x, factor, rhs)
                    if sp.runtime.bvp_solver.pinned
                        # A singular device factor can have a gauge row pinned.
                        # Verify the solution against the original equations.
                        residual = _sp_stage_vector!(sp, :bvp_residual, n_eq)
                        _apply_subproblem_operator!(residual, _subproblem_operator(sp, :L, x), x)
                        residual .-= rhs
                        tol = 32 * max(size(sp.L_min)...) * eps(real(eltype(x))) *
                              (norm(sp.L_min) * norm(x) + rhs_norm)
                        norm(residual) <= tol || throw(ArgumentError("Inconsistent boundary-value system in group $(sp.group)"))
                    end
                end
            end
        end
        for sp in sps
            sp.L_min === nothing && continue
            scatter_inputs(sp, _sp_stage_vector!(sp, :bvp_solution, size(sp.L_min, 2)), state)
        end
    finally
        from_solve_layout!(_state_stash, dist)
        for (f, fft_pa) in _F_stash
            set_coeff_data!(f, fft_pa)
        end
    end
    return solver
end

"""Solve nonlinear boundary value problem using Newton iteration"""
# Solve nonlinear boundary value problem via PER-FOURIER-MODE Newton iteration,
# using a Newton iteration (per-subproblem dF Jacobian
# rebuilt each iteration, per-subproblem residual, per-subproblem solve).
#
# Each iteration, per subproblem:
#   residual  F_sp = L_lin_sp*x_sp - RHS_sp   (linear operator + nonlinear forcing)
#   Jacobian  dF_sp = build of (orig_L - frechet(rhs))   (full-rank per mode)
#   step      x_sp <- x_sp - dF_sp_inv * F_sp ;  scatter
#
# Falls back to the legacy global Newton when no per-mode subproblems are present.
function solve_nonlinear!(solver::BoundaryValueSolver)
    _sync_bvp_geometry!(solver)
    sps = solver.subproblems
    if isempty(sps) || all(sp -> sp.L_min === nothing, sps)
        return _solve_nonlinear_global!(solver)
    end
    problem = solver.problem
    state = solver.state
    eqd = problem.equation_data
    # Distributed Cheb-Fourier solve-layout transpose (see _solve_bvp_per_subproblem!).
    dist = isempty(sps) ? nothing : sps[1].dist

    # Per-equation operators: original linear LHS, and the Frechet Jacobian
    # operator dF = orig_L − frechet(rhs). dF carries the current-state NCCs
    # (e.g. ∂(u²)/∂u = 2u), so build_matrices! rebuilds it fresh each iteration.
    origL = [get(ed, "L", nothing) for ed in eqd]
    base_state = [copy(f) for f in state]
    state_names = Set(f.name for f in state)
    for f in base_state
        name = string(gensym(:newton_base))
        while name in state_names
            name = string(gensym(:newton_base))
        end
        f.name = name
        push!(state_names, name)
    end
    snapshots = IdDict{Any, Any}(f => base for (f, base) in zip(state, base_state))
    dF_expr = Vector{Any}(undef, length(eqd))
    for (i, ed) in enumerate(eqd)
        rhs_expr = get(ed, "rhs", nothing)
        fr = (rhs_expr === nothing) ? 0 :
             frechet_differential(_newton_snapshot_expression(rhs_expr, snapshots),
                                  base_state, state)
        dF_expr[i] = (origL[i] === nothing) ? origL[i] :
                     ((fr === 0 || fr === nothing) ? origL[i] : origL[i] - fr)
    end

    bulk_equations = _bulk_equation_indices(first(sps))

    x = fields_to_vector(state)
    converged = false
    resnorm = Inf
    for iter in 1:solver.max_iterations
        copy_solution_to_fields!(state, x)

        # --- Residual F_sp (sp.L_min holds the LINEAR operator here) ---
        # nonlinear RHS forcing fields (e.g. u²+g) evaluated at the current state
        pde_F, bvp_targets = _bulk_forcing_fields(problem, state,
                                                   bulk_equations, "rhs")
        resnorm = 0.0
        # Distributed: state + forcing into the Cheb-local solve pencil, ONCE,
        # OUTSIDE the loop. State is read-only in this residual pass, so restore
        # its FFT-pencil storage pointer afterwards (no transpose back / no extra
        # collective); same for the discarded forcing fields.
        _res_state = to_solve_layout!(state, dist)
        _res_F = to_solve_layout!(pde_F, dist)
        for sp in sps
            sp.L_min === nothing && continue
            n_eq = size(sp.L_min, 1)
            x_sp = _sp_stage_vector!(sp, :bvp_state, size(sp.L_min, 2))
            gather_inputs!(x_sp, sp, state)
            residual = _sp_stage_vector!(sp, :bvp_residual, n_eq)
            _apply_subproblem_operator!(residual, _subproblem_operator(sp, :L, x_sp), x_sp)
            rhs = _sp_stage_vector!(sp, :bvp_rhs, n_eq)
            sp.runtime.eqn_targets = bvp_targets
            gather_eqn_F!(rhs, sp, solver, pde_F, state)
            alg = _sp_stage_vector!(sp, :bvp_algebraic_rhs, n_eq)
            gather_alg_F!(alg, sp)
            apply_bc_override!(rhs, alg, sp, 1.0)
            _sp_axpy!(residual, -1.0, rhs)
            resnorm = max(resnorm, norm(residual))
        end
        for (f, fft_pa) in _res_state; set_coeff_data!(f, fft_pa); end
        for (f, fft_pa) in _res_F; set_coeff_data!(f, fft_pa); end
        # Each rank's `resnorm` only covers its LOCAL Fourier modes. Reduce across
        # ranks so all agree on convergence and break on the SAME iteration —
        # otherwise ranks issue a different number of solve-layout collectives and
        # deadlock.
        if dist !== nothing && dist.size > 1
            resnorm = MPI.Allreduce(resnorm, max, dist.comm)
        end
        if resnorm < solver.tolerance
            converged = true
            break
        end

        # --- Rebuild dF per subproblem (Jacobian at current state) ---
        copy_solution_to_fields!(base_state, x)
        # The state (and hence any state-dependent NCC coefficient) changed since
        # the last build: clear the cross-subproblem implicit-NCC memo so each
        # rank recomputes it exactly once this pass (rank-uniform collectives).
        _invalidate_implicit_ncc_memo!()
        for (i, ed) in enumerate(eqd)
            ed["L"] = _newton_materialize_coefficients(dF_expr[i], state)
        end
        for sp in sps; sp.L_min === nothing || build_matrices!(sp, ["L"], solver); end

        # --- Newton step: dF_sp δ = F_sp ; x_sp ← x_sp − δ ; scatter ---
        # State is gathered AND scattered (modified) here, so transpose into the
        # solve pencil before and back after (the scatter wrote the new coeffs).
        _step_state = to_solve_layout!(state, dist)
        for sp in sps
            sp.L_min === nothing && continue
            n_var = size(sp.L_min, 2)
            x_sp = _sp_stage_vector!(sp, :bvp_state, n_var)
            gather_inputs!(x_sp, sp, state)
            δ = _sp_stage_vector!(sp, :bvp_correction, n_var)
            _solve_cached_system!(δ, _bvp_lhs_solver(sp), sp.runtime.rk_buffers[(:bvp_residual, 0)])
            _sp_axpy!(x_sp, -1.0, δ)
            scatter_inputs(sp, x_sp, state)
        end
        from_solve_layout!(_step_state, dist)

        # --- Restore the linear operator for the next residual ---
        _invalidate_implicit_ncc_memo!()
        for (i, ed) in enumerate(eqd); ed["L"] = origL[i]; end
        for sp in sps; sp.L_min === nothing || build_matrices!(sp, ["L"], solver); end

        x = fields_to_vector(state)
    end

    copy_solution_to_fields!(solver.state, x)
    if !converged
        @warn "NonlinearBoundaryValueProblem per-mode Newton did not reach tolerance $(solver.tolerance) in \
               $(solver.max_iterations) iters (final |F|=$resnorm)"
    end
    return solver
end

# Solve one global Newton correction. Symbolic Jacobians use a doubled-real
# representation because RealFourier nonlinear maps are real-linear rather than
# complex-linear. Sparse QR tolerates the zero rows/columns belonging to the
# nonphysical imaginary DC/Nyquist RFFT slots and returns their minimum-norm
# (zero) correction.
function _solve_newton_correction(jacobian::AbstractMatrix,
                                  residual::AbstractVector{<:Complex})
    n = length(residual)
    if size(jacobian) == (n, n)
        return -(jacobian \ residual)
    elseif size(jacobian) == (2n, 2n)
        doubled_residual = vcat(real.(residual), imag.(residual))
        doubled_correction = -(qr(jacobian) \ doubled_residual)
        return complex.(@view(doubled_correction[1:n]),
                        @view(doubled_correction[n + 1:2n]))
    end
    doubled_n = 2n
    throw(DimensionMismatch(
        "Newton Jacobian has size $(size(jacobian)); expected ($n, $n) or " *
        "($doubled_n, $doubled_n)"))
end

# Legacy global Newton (fallback when no per-mode subproblems are available).
function _solve_nonlinear_global!(solver::BoundaryValueSolver)
    x = fields_to_vector(solver.state)
    converged = false
    last_dx_norm = Inf
    for iter in 1:solver.max_iterations
        residual, jacobian = evaluate_residual_and_jacobian(solver.problem, x)
        dx = _solve_newton_correction(jacobian, residual)
        x += dx
        last_dx_norm = norm(dx)
        if last_dx_norm < solver.tolerance
            converged = true
            break
        end
    end
    if !converged
        error("Nonlinear solver did not converge after $(solver.max_iterations) iterations " *
              "(tolerance=$(solver.tolerance), final |dx|=$(last_dx_norm)).")
    end
    copy_solution_to_fields!(solver.state, x)
end

# Eigenvalue solver
# Order eigenvalues per the ARPACK-style `which` selector (and optional target,
# which selects by proximity instead of the default ordering).
function _eig_order(λ::AbstractVector, which::Symbol, target)
    if target !== nothing
        return sortperm(λ; by = x -> abs(x - target))
    end
    key = which === :LM ? (x -> -abs(x)) :
          which === :SM ? (x ->  abs(x)) :
          which === :LR ? (x -> -real(x)) :
          which === :SR ? (x ->  real(x)) :
          which === :LI ? (x -> -imag(x)) :
          which === :SI ? (x ->  imag(x)) :
          (x -> abs(x))
    return sortperm(λ; by = key)
end

"""Solve the generalized eigenvalue problem `-L v = λ M v`.

Solves PER-FOURIER-MODE on the square per-subproblem tau matrices (`sp.L_min`,
`sp.M_min`), mirroring the BVP solver. The GLOBAL `L`/`M` are
rank-deficient for multi-variable tau systems, so the dense per-subproblem solve
is both correct and robust (Arpack on the global matrices throws
`SingularException`). Spurious eigenvalues from the singular mass matrix (the
algebraic BC/tau rows have zero `M`) come back as non-finite and are filtered
out. Finite eigenvalues are retained regardless of their dimensional magnitude.
Falls back to global Arpack only when no per-mode
subproblems are available.
"""
function solve!(solver::EigenvalueSolver; nev::Int=solver.nev,
                which::Union{String,Symbol}=solver.which,
                target::Union{Nothing, ComplexF64}=solver.target)
    any(f -> hasproperty(f, :bases) && _field_uses_gpu(f),
        solver.problem.variables) && error(
        "GPU eigenvalue solves are not device-native; CPU eigensolver fallback is disabled.")
    start_time = time()
    which_symbol = Symbol(uppercase(String(which)))
    sps = solver.subproblems
    use_persp = !isempty(sps) && any(sp -> sp.L_min !== nothing, sps)

    local λ, v
    if use_persp
        all_λ = ComplexF64[]
        single_vecs = nothing          # eigenvectors only when there is one subproblem
        n_active = count(sp -> sp.L_min !== nothing, sps)
        for sp in sps
            sp.L_min === nothing && continue
            Lm = Matrix{ComplexF64}(sp.L_min)
            Mm = Matrix{ComplexF64}(sp.M_min)
            # The system assembles as  σ·M·X + L·X = 0  (the eigenvalue σ replaces ∂t),
            # so the generalized problem is L·X = -σ·M·X and `eigen(L, M)` returns -σ.
            # Negate L so F.values ARE the growth rates σ directly — and so the `which`/
            # `target` selection below operates in σ-space. Without this, a purely
            # diffusive (always-decaying, σ<0) problem was reported with σ>0, inverting
            # every stability conclusion. Eigenvectors are unchanged by the negation.
            F = eigen(-Lm, Mm)
            # Infinite modes from algebraic constraints are non-finite. A fixed
            # magnitude cutoff also drops physical modes when rates or units change.
            keep = findall(isfinite, F.values)
            append!(all_λ, F.values[keep])
            if n_active == 1
                single_vecs = F.vectors[:, keep]
            end
        end
        # Distributed: each rank built subproblems for only its LOCAL Fourier
        # modes, so `all_λ` is a SUBSET of the global spectrum. Gather every rank's
        # eigenvalues so the global which/nev selection sees the full set —
        # otherwise each rank returns its local-subset extrema, which differ from
        # the serial result. Per-mode eigenVECTORS span
        # multiple ranks, so none is returned in the distributed case.
        dist = isempty(sps) ? nothing : sps[1].dist
        if dist !== nothing && dist.size > 1
            all_λ = _allgather_complex(all_λ, dist.comm)
            single_vecs = nothing
        end
        order = _eig_order(all_λ, which_symbol, target)
        k = min(nev, length(order))
        sel = order[1:k]
        λ = all_λ[sel]
        v = single_vecs === nothing ? zeros(ComplexF64, 0, 0) : single_vecs[:, sel]
    else
        # Legacy global path (no per-mode subproblems available). Same σ·M + L = 0
        # convention: negate L so the returned eigenvalues are the growth rates σ
        # (not -σ), consistent with the per-mode path above.
        if target === nothing
            λ, v = Arpack.eigs(-solver.L_matrix, solver.M_matrix; nev=nev, which=which_symbol)
        else
            λ, v = Arpack.eigs(-solver.L_matrix, solver.M_matrix; nev=nev, sigma=target)
        end
    end

    solver.nev = nev
    solver.which = which_symbol
    solver.target = target
    solver.eigenvalues = λ
    solver.eigenvectors = v

    solve_time = time() - start_time
    solver.performance_stats.total_time += solve_time
    solver.performance_stats.total_solves += 1

    return λ, v
end

# Gather variable-length per-rank eigenvalue vectors into the FULL global set on
# every rank. Each rank's EigenvalueProblem subproblems cover only its local Fourier modes, so
# the global `which`/`nev` selection must see every rank's eigenvalues.
function _allgather_complex(local_vals::Vector{ComplexF64}, comm)
    counts = MPI.Allgather(Cint(length(local_vals)), comm)
    recvbuf = Vector{ComplexF64}(undef, sum(counts))
    MPI.Allgatherv!(local_vals, MPI.VBuffer(recvbuf, counts), comm)
    return recvbuf
end


# Utility functions
"""
    Convert field array to solution vector following gather pattern.

    CPU-only legacy helper. GPU fields are rejected by `fields_to_vector`; GPU
    runtime paths use device-native field or subproblem vectors.
    """

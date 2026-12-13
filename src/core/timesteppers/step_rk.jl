# ============================================================================
# Top-level IMEX Runge-Kutta stepping.
#
# This file decides which RK runtime path is taken:
# - preferred path: per-subproblem sparse solves in `step_subproblem_rk.jl`
# - fallback path: explicit treatment when GPU/MPI lacks subproblems
# - legacy path: global-matrix factorization when no subproblems are present
#
# Sign convention: `L_matrix` uses the LHS form `M*dX/dt + L*X = F`, so the
# stage solve is `(M + dt*a*L) * X_s = RHS` and the implicit contribution
# `L*X` is subtracted on the RHS accumulation.
#
# This matches the multistep IMEX methods. ETD methods instead work with the
# RHS-form operator `-M^{-1}L`.
# ============================================================================

# Function barrier: recover concrete factorization type F from Dict{...,Any} so
# ldiv! inside is statically dispatched. Eliminates allocation from lhs \ rhs.
@inline function _rk_ldiv!(dest::AbstractVector, lhs::F, rhs::AbstractVector) where {F}
    ldiv!(dest, lhs, rhs)
    return dest
end

@noinline function _throw_imex_singular_stage(ts::TimeStepper, stage::Int)
    throw(ArgumentError(
        "IMEX RK ($(nameof(typeof(ts)))) implicit stage $stage has a singular " *
        "system matrix; refusing to fall back to explicit RK because that would " *
        "drop the linear operator, mass matrix, and algebraic constraints.",
    ))
end

@inline function _rk_imex_ldiv!(dest::AbstractVector, lhs, rhs::AbstractVector,
                                ts::TimeStepper, stage::Int)
    try
        return _rk_ldiv!(dest, lhs, rhs)
    catch err
        err isa SingularException && _throw_imex_singular_stage(ts, stage)
        rethrow()
    end
end

"""
    _explicit_rk_final_stage_unused(A, b, s, stages) -> Bool

Is stage `s` the last stage of an explicit tableau whose `k_s` no later
computation reads? True when `b[end]` is zero and the last column of `A` is
empty, which is the shape of every built-in tableau's explicit part (they are
all stiffly accurate, so the final row carries the weights and the final stage
feeds nothing). The raw-tableau form is needed because `_step_explicit_rk!`
receives `(A, b, c)` rather than a timestepper — the typed sibling is
`_rk_final_stage_rhs_unused`.
"""
@inline function _explicit_rk_final_stage_unused(A::AbstractMatrix, b::AbstractVector,
                                                 s::Int, stages::Int)
    s == stages || return false
    return iszero(b[stages]) && all(iszero, view(A, :, stages))
end

@inline function _axpy_complex_vector!(y::AbstractVector{ComplexF64},
                                       scale,
                                       x::AbstractVector{ComplexF64})
    @inbounds for i in eachindex(y, x)
        y[i] += scale * x[i]
    end
    return y
end

"""
    step_rk_imex!(state, solver; ts=state.timestepper) -> nothing

Advance the solution one step with an IMEX Runge-Kutta scheme: the explicit
tableau `(A_explicit, b_explicit)` treats `F(X)` (advection, forcing) while the
implicit tableau `(A_implicit, b_implicit)` treats `L*X` (stiff diffusion).

Picks a runtime path in priority order (see the file header):
per-subproblem sparse solves → explicit fallback (GPU/MPI without subproblems,
or no `L_matrix`) → global-matrix factorization. Each stage `s` solves
`(M + dt*a_ss*L) X_s = M*X_n + dt Σ_{j<s}(a^E_{sj} F_j - a^I_{sj} L X_j)`; the
new state is then recovered from a final mass-matrix solve. Handles the three
mass-matrix regimes — absent (`I + dt a L`), regular, and singular/DAE (where
`L` fills the constraint rows). Mutates `state` in place (pushes the new state
onto `state.history`).
"""
function step_rk_imex!(state::TimestepperState, solver::InitialValueSolver; ts::TimeStepper=state.timestepper)
    current_state = state.history[end]
    dt = state.dt
    t = solver.sim_time
    stages = ts.stages

    # Extract Butcher tableaux
    A_exp = ts.A_explicit
    A_imp = ts.A_implicit
    b_exp = ts.b_explicit
    b_imp = ts.b_implicit
    c = ts.c_explicit  # Stage times (same for both tableaux)

    # Take the per-subproblem path BEFORE touching the global matrices. It does not use
    # them, and fetching them first is not free of consequence: the accessor warns when a
    # global matrix folded an operator in as identity, so fetching-then-discarding told
    # users on a perfectly correct subproblem solve that their implicit solve was wrong.
    sps = _timestepper_subproblems(solver)
    if sps !== nothing
        step_subproblem_rk!(state, solver, sps; ts=ts)
        return nothing
    end

    if _serial_diagonal_imex_applicable(solver, ts)
        _check_identity_mass_operator!(state, solver)
        Lmap = _serial_diagonal_imex_Lmap!(state, solver, string(nameof(typeof(ts))))
        if isempty(Lmap)
            _step_explicit_rk!(state, solver, ts.A_explicit, ts.b_explicit, ts.c_explicit)
        else
            _step_diagonal_imex_rk_impl!(state, solver, ts, Lmap)
        end
        return nothing
    end

    # Matrix-free MPI construction intentionally leaves L_matrix absent. Select
    # the diagonal solve before absence can be interpreted as explicit-only.
    if !solver.execution_plan.assembled_global_matrices &&
       _distributed_diagonal_imex_applicable(solver)
        step_distributed_diagonal_imex_rk!(state, solver, ts)
        return nothing
    end

    # Check if L_matrix is available for implicit treatment
    L_matrix = _get_problem_matrix(solver.problem, "L_matrix")
    M_matrix = _get_problem_matrix(solver.problem, "M_matrix")

    fallback_reason = _imex_rk_explicit_fallback_reason(state, solver, current_state, L_matrix)
    if fallback_reason !== nothing
        if fallback_reason === :gpu_without_subproblems ||
           fallback_reason === :mpi_without_subproblems
            # Nonzero implicit operator, but no subproblem/global-matrix path on
            # this architecture. MPI pure-Fourier can still treat L per-mode
            # (diagonal in Fourier space) instead of degrading to a fully
            # explicit step (which blows up on stiff νΔ⁴/μ → high-wavenumber noise).
            if _distributed_diagonal_imex_applicable(solver)
                step_distributed_diagonal_imex_rk!(state, solver, ts)
                return nothing
            end
            # No implicit-capable path left. Refusing loudly: the explicit
            # fallback would integrate the equations WITHOUT their implicit
            # linear terms (e.g. run without viscosity) and only ever @debug'd.
            error("IMEX RK ($(nameof(typeof(ts)))): the equations have a nonzero implicit " *
                  "linear operator, but no implicit-capable path exists for this " *
                  "configuration ($(fallback_reason)). Refusing to silently drop it. " *
                  "Options: on a single GPU use RK111, RK222, RK443, RKSMR, RKGFY, " *
                  "or SBDF2 (per-mode diagonal solve), move the linear terms to the " *
                  "RHS for explicit treatment, or run on CPU.")
        end
        _log_imex_rk_explicit_fallback(fallback_reason)
        _step_rk_imex_explicit_fallback!(state, solver, ts)
        return nothing
    end

    # Mass matrix handling: distinguish "no M" from "singular M (DAE)".
    # For DAE systems (constraint equations with zero M rows), we must still
    # use M in the stage factorizations so that (M + dt*a*L) correctly enforces
    # algebraic constraints (e.g., div(u) = 0, BCs, gauge conditions).
    # _get_mass_factor! returns nothing for singular M (cached after first call).
    has_mass = M_matrix !== nothing
    M_factor = has_mass ? _get_mass_factor!(state, M_matrix) : nothing
    M_is_singular = has_mass && M_factor === nothing
    zero_mass_rows = if M_is_singular
        _global_zero_mass_rows!(state, M_matrix)
    else
        Int[]
    end

    _ensure_coeff_layout!(current_state)
    vector_size = _fields_vector_size(current_state)
    X_n_vec = _timestep_vector_buffer!(state, :imex_rk_X_n_vec, vector_size)
    fields_to_vector!(X_n_vec, current_state)

    if has_mass
        MX_n_vec = _timestep_vector_buffer!(state, :imex_rk_MX_n_vec, vector_size)
        mul!(MX_n_vec, M_matrix, X_n_vec)
    else
        MX_n_vec = X_n_vec
    end

    F_exp_vecs = _timestep_stage_vectors!(state, :imex_rk_F_exp_vecs, stages, vector_size)
    F_imp_vecs = _timestep_stage_vectors!(state, :imex_rk_F_imp_vecs, stages, vector_size)
    rhs_vec = _timestep_vector_buffer!(state, :imex_rk_rhs_vec, vector_size)
    Xs_vec = _timestep_vector_buffer!(state, :imex_rk_Xs_vec, vector_size)
    # Keep only the current step size and matrix pair. Stages with the same
    # diagonal coefficient can share a factorization until a matrix is rebuilt.
    lhs_cache = get!(state.timestepper_data, :imex_rk_lhs_cache) do
        Dict{Tuple{Float64, Float64}, Any}()
    end::Dict{Tuple{Float64, Float64}, Any}
    source = (dt, M_matrix, L_matrix)
    if get(state.timestepper_data, :imex_rk_lhs_source, nothing) !== source
        empty!(lhs_cache)
        state.timestepper_data[:imex_rk_lhs_source] = source
    end

    skip_final_rhs = _rk_final_stage_rhs_unused(ts)

    # Loop over stages
    # Each stage solves: (M + dt*a_ss*L) * X_s = M*X_n + dt*Σ_{j<s}(a^E*F - a^I*L*X)
    @inbounds for s in 1:stages
        state.current_substep = s

        copyto!(rhs_vec, MX_n_vec)

        # Accumulate explicit and implicit contributions from previous stages
        # Butcher entries are exact tableau constants, so test them for exact
        # zero rather than against a tolerance: the skip exists to avoid a
        # pointless pass over the data (ESDIRK's empty first implicit column is
        # 4 of RK443's 10 sub-diagonal entries, 2 of RK222's 3), not to decide
        # that a small coefficient is negligible. The old cutoff tested dt*A,
        # which can be tiny while its product with a large RHS/operator remains
        # significant. Testing the unscaled entries also makes built-in schemes
        # invariant under a change of time units; see test_rk_time_scaling.jl.
        for j in 1:(s-1)
            if !iszero(A_exp[s, j])
                @. rhs_vec += (dt * A_exp[s, j]) * F_exp_vecs[j]
            end
            # Subtract implicit contributions (L on LHS)
            if !iszero(A_imp[s, j])
                @. rhs_vec -= (dt * A_imp[s, j]) * F_imp_vecs[j]
            end
        end

        # Implicit solve: (M + dt*a*L) * X = rhs
        # When M is absent, uses (I + dt*a*L). When M is singular (DAE),
        # (M + dt*a*L) is still non-singular because L fills constraint rows.
        a_ii = A_imp[s, s]
        samples = if M_is_singular && abs(a_ii) >= 1e-14
            _refresh_bcs_for_stage!(solver, t + ts.c_implicit[s] * dt)
            _apply_global_algebraic_rhs!(rhs_vec, state, solver.problem, zero_mass_rows, dt * a_ii)
        else
            nothing
        end
        if !has_mass
            if abs(a_ii) < 1e-14
                copyto!(Xs_vec, rhs_vec)
            else
                lhs = get!(lhs_cache, (dt, a_ii)) do
                    try
                        _factorize_timestep_matrix(I + dt * a_ii * L_matrix)
                    catch e
                        isa(e, SingularException) || rethrow(e)
                        _throw_imex_singular_stage(ts, s)
                    end
                end
                _rk_imex_ldiv!(Xs_vec, lhs, rhs_vec, ts, s)
            end
        else
            if abs(a_ii) < 1e-14
                if M_factor !== nothing
                    _apply_mass_inverse!(Xs_vec, M_factor, rhs_vec)
                else
                    # Singular M with a_ii=0 (ESDIRK first stage):
                    # M*X_s = M*X_n is under-determined for constraint rows (zero M rows).
                    # Use X_n directly so constraint variable values are preserved.
                    copyto!(Xs_vec, X_n_vec)
                end
            else
                # (M + dt*a*L) * X = rhs — works for both regular and singular M
                lhs = get!(lhs_cache, (dt, a_ii)) do
                    try
                        _factorize_timestep_matrix(M_matrix + dt * a_ii * L_matrix)
                    catch e
                        isa(e, SingularException) || rethrow(e)
                        _throw_imex_singular_stage(ts, s)
                    end
                end
                _rk_imex_ldiv!(Xs_vec, lhs, rhs_vec, ts, s)
                _complete_global_samples!(Xs_vec, lhs, state, samples, dt * a_ii)
            end
        end

        # The last stage's F and L*X are read by nothing when the tableau retires
        # the weighted update — see `_rk_final_stage_rhs_unused`. `Xs_vec`, the
        # value this path actually returns, comes from the solve above.
        if s < stages || !skip_final_rhs
            Xs_fields = _timestep_field_state!(state, :imex_rk_stage_state, current_state)
            vector_to_fields!(Xs_fields, Xs_vec, current_state)
            _evaluate_global_rhs!(F_exp_vecs[s], state, solver, Xs_fields, t + c[s] * dt)
            # The explicit first stage of a DAE inherits the initial fields.
            # Its RHS evaluation also materializes any algebraic diagnostics.
            M_is_singular && iszero(a_ii) && fields_to_vector!(Xs_vec, Xs_fields)
            mul!(F_imp_vecs[s], L_matrix, Xs_vec)
        end
    end

    if _rk_stiffly_accurate(ts)
        _push_vector_state!(state.history, Xs_vec, current_state, 1)
        return nothing
    end

    # Final update for alternative, non-stiffly-accurate tableaux.
    copyto!(rhs_vec, MX_n_vec)
    @inbounds for s in 1:stages
        if !iszero(b_exp[s])
            @. rhs_vec += (dt * b_exp[s]) * F_exp_vecs[s]
        end
        if !iszero(b_imp[s])
            @. rhs_vec -= (dt * b_imp[s]) * F_imp_vecs[s]
        end
    end

    X_new_vec = _timestep_vector_buffer!(state, :imex_rk_X_new_vec, vector_size)
    if M_is_singular
        _solve_constrained_mass_update!(X_new_vec, state, solver, M_matrix, L_matrix, rhs_vec)
    else
        _apply_mass_inverse!(X_new_vec, M_factor, rhs_vec)
    end

    _push_vector_state!(state.history, X_new_vec, current_state, 1)
    return nothing
end

# ----------------------------------------------------------------------------
# DAE / singular-mass final update.
#
# When M has all-zero rows, those rows are algebraic constraints (div(u)=0,
# boundary conditions, gauge), not evolution equations, so `M X_{n+1} = rhs`
# is singular and cannot be solved directly. Replace each zero M row with the
# corresponding L row, turning the constraint into an enforceable linear
# equation, then solve the patched system. The patched matrix and its
# factorization are cached and rebuilt only when M or L change identity.
# ----------------------------------------------------------------------------

"""
    _solve_constrained_mass_update!(dest, state, solver, M_matrix, L_matrix, rhs) -> dest

Final-stage update for DAE systems (singular `M`). Solves the row-patched system
(zero `M` rows swapped for `L` rows) and writes the algebraic constraint targets
into the corresponding RHS entries before solving. See the block comment above.
"""
function _solve_constrained_mass_update!(dest::AbstractVector{ComplexF64},
                                         state::TimestepperState,
                                         solver::InitialValueSolver,
                                         M_matrix::AbstractMatrix,
                                         L_matrix::AbstractMatrix,
                                         rhs::AbstractVector{ComplexF64})
    lhs_solver, zero_rows = _get_constrained_mass_solver!(state, M_matrix, L_matrix)
    constrained_rhs = _timestep_vector_buffer!(state, :imex_rk_constrained_rhs, length(rhs))
    copyto!(constrained_rhs, rhs)
    samples = _apply_global_algebraic_rhs!(constrained_rhs, state, solver.problem, zero_rows, 1.0)
    _rk_ldiv!(dest, lhs_solver, constrained_rhs)
    _complete_global_samples!(dest, lhs_solver, state, samples, 1.0)
    return dest
end

function _get_constrained_mass_solver!(state::TimestepperState,
                                       M_matrix::AbstractMatrix,
                                       L_matrix::AbstractMatrix)
    cache = state.timestepper_data
    if get(cache, :imex_rk_constrained_M_source, nothing) !== M_matrix ||
       get(cache, :imex_rk_constrained_L_source, nothing) !== L_matrix
        zero_rows = _global_zero_mass_rows!(state, M_matrix)
        constrained_mass = _constrained_mass_matrix(M_matrix, L_matrix, zero_rows)
        cache[:imex_rk_constrained_mass_solver] = _factorize_timestep_matrix(constrained_mass)
        cache[:imex_rk_constrained_mass_rows] = zero_rows
        cache[:imex_rk_constrained_M_source] = M_matrix
        cache[:imex_rk_constrained_L_source] = L_matrix
    end
    return cache[:imex_rk_constrained_mass_solver], cache[:imex_rk_constrained_mass_rows]::Vector{Int}
end

function _zero_mass_columns(M::AbstractMatrix)
    columns = Int[]
    for j in axes(M, 2)
        column_max = zero(real(eltype(M)))
        for i in axes(M, 1)
            column_max = max(column_max, abs(M[i, j]))
            column_max > 1e-14 && break
        end
        column_max <= 1e-14 && push!(columns, j)
    end
    return columns
end

function _zero_mass_columns(M::SparseMatrixCSC)
    columns = Int[]
    values = nonzeros(M)
    for j in axes(M, 2)
        column_max = zero(real(eltype(M)))
        for ptr in nzrange(M, j)
            column_max = max(column_max, abs(values[ptr]))
            column_max > 1e-14 && break
        end
        column_max <= 1e-14 && push!(columns, j)
    end
    return columns
end

function _constrained_mass_matrix(M::AbstractMatrix, L::AbstractMatrix, zero_rows::Vector{Int})
    constrained = sparse(M)
    for row in zero_rows
        constrained[row, :] = L[row, :]
    end
    return constrained
end

"""
Restore unresolved algebraic columns after replacing constraint rows.

This augmented form is used only by the GPU subproblem final update, whose
device solver needs a square nonsingular system. The legacy global CPU path
keeps its original row-replacement semantics; rank-deficient Chebyshev/tau
systems are handled by the normal per-subproblem CPU projector instead.
"""
function _augmented_constrained_mass_matrix(M::AbstractMatrix,
                                            L::AbstractMatrix,
                                            zero_rows::Vector{Int})
    constrained = _constrained_mass_matrix(M, L, zero_rows)
    # A zero-M column that gained an entry from a replacement row is a directly
    # determined algebraic variable. Keep its differential rows zero: importing
    # the full L column would change the RK mass update (e.g. [u' + v; v = g]).
    # A column that is STILL zero after row replacement is instead an unresolved
    # tau/pressure multiplier, so restore its L couplings. This structural test
    # is O(nnz) and avoids one rank factorization per global pressure column.
    # A GPU factorization will reject any genuinely rank-deficient augmented
    # system rather than silently staging a least-squares solve on the CPU.
    for column in _zero_mass_columns(constrained)
        constrained[:, column] = L[:, column]
    end
    return constrained
end

# The implicit matrix has scale*L on its zero-M rows. Replace the stage or
# multistep history there with the constraint target at the new state.
function _apply_global_algebraic_rhs!(rhs::AbstractVector{ComplexF64},
                                      state::TimestepperState,
                                      problem::Problem,
                                      zero_rows::Vector{Int},
                                      scale::Float64)
    isempty(zero_rows) && return nothing
    for row in zero_rows
        rhs[row] = 0
    end

    samples = nothing
    offset = 0
    for equation in problem.equation_data
        n = equation.equation_size
        if n > 0 && _is_zero_m_term(equation.mass)
            value = _global_algebraic_rhs_value(equation, problem.variables)
            if value isa IndexOperator
                samples === nothing && (samples = _GlobalGridSample[])
                push!(samples, _global_grid_sample(state, problem, equation, value, zero_rows, offset))
            elseif value isa ScalarField || !iszero(value)
                coefficients = if value isa ScalarField
                    data = vec(coeff_data!(value))
                    length(data) == n || throw(DimensionMismatch("Algebraic RHS has $(length(data)) coefficients for $n rows"))
                    data
                else
                    n == 1 ? (1.0,) : _global_algebraic_rhs_unit!(state, equation)
                end
                weight = value isa ScalarField ? scale : scale * value
                first_row = searchsortedfirst(zero_rows, offset + 1)
                last_row = searchsortedlast(zero_rows, offset + n)
                for i in first_row:last_row
                    row = zero_rows[i]
                    rhs[row] = weight * coefficients[row - offset]
                end
            end
        end
        offset += n
    end
    return samples
end

function _global_algebraic_rhs_unit!(state::TimestepperState, equation::EquationIR)
    units = get!(() -> IdDict{EquationIR,Vector{ComplexF64}}(),
                 state.timestepper_data, :global_algebraic_rhs_units)
    return get!(units, equation) do
        n = equation.equation_size
        for variable in get(equation, "equation_variables", ())
            components = scalar_components(variable)
            if _coeff_space_dofs(variable) == n
                return ComplexF64.(vcat((vec(_unit_constant_coefficients(c)) for c in components)...))
            end
            for component in components
                if _coeff_space_dofs(component) == n
                    return ComplexF64.(vec(_unit_constant_coefficients(component)))
                end
            end
        end
        throw(ArgumentError("Global IMEX cannot project a nonzero algebraic right-hand side " *
                            "onto the $n coefficient rows of `$(get(equation, "equation_string", ""))`. " *
                            "Use a per-subproblem solve or a constraint with a supported row layout."))
    end
end

struct _GlobalGridSample
    field::Int
    indices::Tuple{Vararg{Int}}
    rows::Vector{Int}
    unit::Vector{ComplexF64}
end

Base.:(==)(a::_GlobalGridSample, b::_GlobalGridSample) =
    a.field == b.field && a.indices == b.indices && a.rows == b.rows && a.unit == b.unit

function _global_grid_sample(state, problem, equation, expr, zero_rows, offset)
    slot = _find_state_index_for_operand(expr.array, last(state.history), problem.variables)
    if !(expr.array isa ScalarField) || slot === nothing || any(i -> has(i, problem.variables...), expr.indices)
        throw(ArgumentError("A global implicit grid sample requires a scalar state field and fixed grid indices"))
    end
    inds = Tuple(Int(evaluate_solver_expression(i, problem.variables)) for i in expr.indices)
    n = equation.equation_size
    rows = filter(r -> offset < r <= offset + n, zero_rows)
    unit = n == 1 ? ComplexF64[1] : _global_algebraic_rhs_unit!(state, equation)
    return _GlobalGridSample(slot, inds, rows, unit[rows .- offset])
end

function _read_global_samples!(values, samples, fields, coefficients, template)
    vector_to_fields!(fields, coefficients, template)
    for (i, sample) in enumerate(samples)
        value = _field_grid_sample(fields[sample.field], sample.indices)
        values[2i-1], values[2i] = real(value), imag(value)
    end
    return values
end

# For A*x = b + B*y with grid samples y = S*x, solve the small system
# (I - S*A⁻¹*B)*y = S*A⁻¹*b. RFFT samples are real-linear, so each
# complex sample has separate real and imaginary response columns.
function _complete_global_samples!(solution, lhs, state, samples, scale)
    samples === nothing && return solution
    template = last(state.history)
    fields = _timestep_field_state!(state, :global_sample_fields, template)
    m = 2 * length(samples)
    values = zeros(m)
    key = (lhs, scale)
    if get(state.timestepper_data, :sample_response_source, nothing) !== key ||
       get(state.timestepper_data, :global_grid_samples, nothing) != samples
        responses = Matrix{ComplexF64}(undef, length(solution), m)
        feedback = Matrix{Float64}(I, m, m)
        rhs = similar(solution)
        for j in 1:m
            sample = samples[cld(j, 2)]
            fill!(rhs, 0)
            rhs[sample.rows] .= (isodd(j) ? scale : im * scale) .* sample.unit
            column = view(responses, :, j)
            _rk_ldiv!(column, lhs, rhs)
            _read_global_samples!(values, samples, fields, column, template)
            feedback[:, j] .-= values
        end
        state.timestepper_data[:sample_response] = (responses, lu(feedback))
        state.timestepper_data[:sample_response_source] = key
        state.timestepper_data[:global_grid_samples] = samples
    end
    responses, factor = state.timestepper_data[:sample_response]
    _read_global_samples!(values, samples, fields, solution, template)
    ldiv!(factor, values)
    mul!(solution, responses, values, 1, 1)
    return solution
end

function _global_algebraic_rhs_value(eq_data, variables)
    F_expr = get(eq_data, "F_expr", nothing)
    F_expr === nothing && (F_expr = get(eq_data, "F", nothing))
    if F_expr === nothing || F_expr isa ZeroOperator
        return ComplexF64(0)
    elseif F_expr isa ConstantOperator
        return ComplexF64(F_expr.value)
    elseif F_expr isa Number
        return ComplexF64(F_expr)
    elseif F_expr isa IndexOperator
        # A sample of the stage itself is imposed after the base linear solve.
        has(F_expr, variables...) && return F_expr
        return ComplexF64(evaluate_solver_expression(F_expr, variables; layout=:g))
    elseif F_expr isa Union{ArrayOperator,AbstractArray}
        template = _equation_forcing_template(eq_data, variables)
        return evaluate_solver_expression(F_expr, variables; layout=:c, template)
    elseif _is_const_or_param(F_expr)
        return ComplexF64(_extract_scalar(F_expr))
    else
        throw(ArgumentError(
            "Global IMEX cannot evaluate algebraic right-hand side " *
            "$(repr(F_expr)). Use a homogeneous constraint, a numeric scalar " *
            "row, or the per-subproblem path; refusing to enforce it as zero."))
    end
end

"""
    _apply_linear_operator(L_matrix, state)

Apply the linear operator L to a state (collection of fields).
Returns F_imp = L * X as a vector of fields.
"""
function _apply_linear_operator(L_matrix::AbstractMatrix, state::Vector{<:ScalarField})
    X_vector = fields_to_vector(state)
    LX_vector = L_matrix * X_vector
    return vector_to_fields(LX_vector, state)
end

"""Is `M` the identity, to roundoff? A one-time check — `M` is a property of the
assembled problem, not of the step."""
function _mass_matrix_is_identity(M::AbstractMatrix)
    n, m = size(M)
    n == m || return false
    return norm(M - I, Inf) < 1e-14
end

"""
    _check_explicit_rk_mass_matrix!(state, solver, M_matrix)

Refuse — loudly — to silently drop a non-identity mass operator on the
distributed/GPU field path.

`_step_explicit_rk_gpu!` integrates `X' = F(X)`: it has no mass solve, because
there is no distributed sparse solver behind it. Fourier bases do not imply
`M = I`: coefficients and operators on time derivatives also enter M. For a problem
where `M ≠ I` it means the equations are integrated as though the mass operator
were the identity — a plausible, wrong trajectory with no error and no warning.

This is the same silent-drop shape that `_check_gpu_implicit_compatibility!`
already guards for the implicit operator `L`. `L` had a guard; `M` did not.
Memoized on `timestepper_data` once the check PASSES (never on the failing
path, so a retry re-reports rather than sailing through).
"""
function _check_explicit_rk_mass_matrix!(state::TimestepperState,
                                         solver::InitialValueSolver, M_matrix)
    _check_identity_mass_operator!(state, solver)
    M_matrix === nothing && return nothing
    get(state.timestepper_data, :_explicit_rk_mass_ok, false) && return nothing
    if _mass_matrix_is_identity(M_matrix)
        state.timestepper_data[:_explicit_rk_mass_ok] = true
        return nothing
    end
    error("Explicit RK on the distributed/GPU field path cannot apply a non-identity " *
          "mass operator: that path integrates X' = F(X) with no mass solve, so M " *
          "would be silently treated as the identity and the trajectory would be " *
          "wrong with no error. Options: use the per-subproblem timestepper (which " *
          "solves M per mode on device), run on a single CPU process where the " *
          "global-matrix path applies M, or reformulate so the mass operator is the " *
          "identity. Refusing to drop it silently.")
end

"""
    _step_explicit_rk!(state, solver, A, b, c)

Generic explicit Runge-Kutta step for X' = M^-1 F(X).

GPU-aware: When no mass matrix is present (M_matrix === nothing), uses a
GPU-optimized path that keeps all field data on the GPU and avoids CPU transfers.
GPU/MPI fields always use that field path; a non-trivial mass operator must be
handled by the device-native per-subproblem timestepper and is never sent to a
CPU linear solve.
"""
function _step_explicit_rk!(state::TimestepperState, solver::InitialValueSolver,
                            A::AbstractMatrix, b::AbstractVector, c::AbstractVector)
    current_state = state.history[end]
    dt = state.dt
    t = solver.sim_time
    stages = length(b)

    M_matrix = _get_problem_matrix(solver.problem, "M_matrix")

    if _distributed_field_path_required(current_state)
        # The GPU/MPI field path has no mass solve. Validate the parsed mass
        # operator even when global matrix assembly was skipped.
        _check_explicit_rk_mass_matrix!(state, solver, M_matrix)
        _step_explicit_rk_gpu!(state, solver, A, b, c)  # Works for both GPU and MPI
    else
        _step_explicit_rk_cpu!(state, solver, A, b, c, M_matrix)
    end
end

# One fused broadcast per field, retaining the tableau's sequential addition
# order. A zero weight must not propagate NaNs from an unused stage, and each
# addition converts back to the field type just as the former AXPY passes did.
@inline _rk_weighted_value(x, ::Tuple{}, ::Tuple{}) = x
@inline function _rk_weighted_value(x, weights::Tuple, values::Tuple)
    w = first(weights)
    y = iszero(w) ? x : oftype(x, x + w * first(values))
    return _rk_weighted_value(y, Base.tail(weights), Base.tail(values))
end

function _rk_combine_arrays!(dest, base, terms::Tuple, weights::Tuple)
    length(terms) == length(weights) || throw(DimensionMismatch("RK weights and stages"))
    native_weights = map(real(eltype(dest)), weights)
    dest .= ((x, values...) -> _rk_weighted_value(x, native_weights, values)).(base, terms...)
    return dest
end

function _rk_combine_arrays_divide!(dest, base, terms::Tuple, weights::Tuple, denominator)
    length(terms) == length(weights) || throw(DimensionMismatch("RK weights and stages"))
    native_weights = map(real(eltype(dest)), weights)
    dest .= ((x, d, values...) -> _rk_weighted_value(x, native_weights, values) / d).(base, denominator, terms...)
    return dest
end

function _rk_combine_fields!(dest, base, stages::Tuple, weights::Tuple)
    for i in eachindex(dest, base)
        isempty(base[i].bases) && continue
        fields = map(stage -> stage[i], stages)
        # Unused stages can still hold an old layout. Do not transform them.
        active = filter(k -> !iszero(weights[k]), ntuple(identity, length(weights)))
        used = map(k -> fields[k], active)
        coeffs = map(k -> weights[k], active)
        layout = _arith_layout((base[i], used...))
        for field in (base[i], used...)
            ensure_layout!(field, layout)
        end
        # The destination is fully overwritten: reuse compatible coefficient
        # storage without transforming its stale previous stage value.
        if layout === :c && get_coeff_data(dest[i]) !== nothing &&
           size(get_coeff_data(dest[i])) == size(get_coeff_data(base[i]))
            dest[i].current_layout = :c
        elseif layout === :g && get_grid_data(dest[i]) !== nothing &&
               size(get_grid_data(dest[i])) == size(get_grid_data(base[i]))
            dest[i].current_layout = :g
        else
            ensure_layout!(dest[i], layout)
        end
        if layout === :c
            _rk_combine_arrays!(get_coeff_data(dest[i]), get_coeff_data(base[i]),
                                map(get_coeff_data, used), coeffs)
        else
            _rk_combine_arrays!(get_grid_data(dest[i]), get_grid_data(base[i]),
                                map(get_grid_data, used), coeffs)
        end
    end
    return dest
end

"""
    _step_explicit_rk_gpu!(state, solver, A, b, c)

GPU-optimized explicit RK step. Keeps all data on GPU, no CPU transfers.
Only used when M_matrix === nothing (no mass matrix inversion needed).
"""
function _step_explicit_rk_gpu!(state::TimestepperState, solver::InitialValueSolver,
                                A::AbstractMatrix, b::AbstractVector, c::AbstractVector)
    current_state = state.history[end]
    dt = state.dt
    t = solver.sim_time
    stages = length(b)

    # One workspace set holds the mutable stage state. Each derivative needs a
    # distinct retained set because the compiled lazy RHS reuses one output
    # buffer and overwrites it at the next stage.
    stage_state = _workspace_field_state!(
        state, :explicit_field_rk_stage_state, current_state, 1)
    k_stages = _workspace_stage_states!(
        state, :explicit_field_rk_k_stages, current_state, stages, 2)

    # The fused combination follows the operands' common coefficient layout,
    # or uses grid layout when they disagree. Retained RHS copies preserve
    # their layout and remain independent of the evaluator's reusable output.
    @inbounds for s in 1:stages
        state.current_substep = s

        # A final stage with zero weight everywhere (`b[end] == 0` and an empty
        # last column) feeds nothing — neither its stage value nor its RHS is
        # read — so skip it whole. `new_state` below runs its own
        # `_refresh_algebraic_state!`, the other side effect this call had.
        _explicit_rk_final_stage_unused(A, b, s, stages) && continue

        # Assemble every active contribution in one pass over each field.
        _rk_combine_fields!(stage_state, current_state,
                            Tuple(k_stages[j] for j in 1:(s-1)),
                            Tuple(dt * A[s, j] for j in 1:(s-1)))

        # Evaluate RHS: k_s = F(t + c[s]*dt, Y_s)
        F_stage = evaluate_rhs(solver, stage_state, t + c[s] * dt)
        _copy_field_state!(k_stages[s], F_stage; preserve_layout=true)
        _release_rhs_buffer!(F_stage, solver)
    end

    # Compute final update: X_{n+1} = X_n + dt * sum_s b[s] * k_s
    new_state = _acquire_recycled_history_state!(
        state, :explicit_field_rk_recycle, current_state; preserve_layout=true,
        copy_current=false)
    _rk_combine_fields!(new_state, current_state, Tuple(k_stages),
                        Tuple(dt * b[s] for s in 1:stages))

    _refresh_algebraic_state!(solver.problem, new_state)
    _push_recycled_history_state!(state, :explicit_field_rk_recycle, new_state)
end

"""
    _step_explicit_rk_cpu!(state, solver, A, b, c, M_matrix)

CPU-based explicit RK step. Used when mass matrix inversion is needed,
which requires sparse linear solves on CPU.

Uses cached LU factorization of M_matrix for efficiency.

No stage solve imposes the algebraic equations here: their rows carry
`k = F = 0`, so the pushed state kept the diagnostic variables (a
streamfunction, a velocity) at their initial values while the evolved field
advanced, and output and CFL read them stale. They are refreshed exactly where
the field sibling `_step_explicit_rk_gpu!` refreshes them — inside each stage's
RHS evaluation and, authoritatively, on the new state.
"""
function _step_explicit_rk_cpu!(state::TimestepperState, solver::InitialValueSolver,
                                A::AbstractMatrix, b::AbstractVector, c::AbstractVector,
                                M_matrix)
    current_state = state.history[end]
    dt = state.dt
    t = solver.sim_time
    stages = length(b)

    # Get cached mass matrix factorization (returns nothing for singular M)
    M_factor = M_matrix === nothing ? nothing : _get_mass_factor!(state, M_matrix)
    # Without a factorization the update below takes `k = F`, which is right only
    # for identity mass: validate the parsed operator, as the field path does,
    # instead of integrating `2*dt(u) = f` as `dt(u) = f` next to a constraint.
    M_factor === nothing && _check_identity_mass_operator!(state, solver)
    # The history below holds one entry, so the push overwrites the current state
    # in place: refuse an algebraic equation the final refresh cannot solve before
    # any field is touched, not after.
    _require_refreshable_constraints!(solver.problem, current_state)

    _ensure_coeff_layout!(current_state)
    vector_size = _fields_vector_size(current_state)
    X_n_vec = _timestep_vector_buffer!(state, :explicit_rk_X_n_vec, vector_size)
    fields_to_vector!(X_n_vec, current_state)
    k_vecs = _timestep_stage_vectors!(state, :explicit_rk_k_vecs, stages, vector_size)
    Y_vec = _timestep_vector_buffer!(state, :explicit_rk_Y_vec, vector_size)
    F_vec = _timestep_vector_buffer!(state, :explicit_rk_F_vec, vector_size)
    stage_state = _timestep_field_state!(state, :explicit_rk_stage_state, current_state)

    @inbounds for s in 1:stages
        state.current_substep = s

        # Zero-weight final stage: nothing reads `k_vecs[end]`, so skip the stage
        # value and its RHS evaluation alike (see `_explicit_rk_final_stage_unused`).
        _explicit_rk_final_stage_unused(A, b, s, stages) && continue

        copyto!(Y_vec, X_n_vec)
        for j in 1:(s-1)
            if !iszero(A[s, j])
                _axpy_complex_vector!(Y_vec, dt * A[s, j], k_vecs[j])
            end
        end

        vector_to_fields!(stage_state, Y_vec, current_state)
        _evaluate_global_rhs!(F_vec, state, solver, stage_state, t + c[s] * dt)
        if M_factor === nothing
            copyto!(k_vecs[s], F_vec)
        else
            _apply_mass_inverse!(k_vecs[s], M_factor, F_vec)
        end
    end

    # Compute final update (reuse Y_vec buffer)
    copyto!(Y_vec, X_n_vec)
    @inbounds for s in 1:stages
        if !iszero(b[s])
            _axpy_complex_vector!(Y_vec, dt * b[s], k_vecs[s])
        end
    end

    new_state = _push_vector_state!(state.history, Y_vec, current_state, 1)
    _refresh_algebraic_state!(solver.problem, new_state)
    return nothing
end

"""
    _step_rk_imex_explicit_fallback!(state, solver, ts=state.timestepper)

Fallback to fully explicit RK when no L_matrix is provided. Uses only `ts`'s
explicit tableau coefficients.

`ts` must be the RK tableau actually in use. A fallback can supply a different
tableau from `state.timestepper`, which may not have Butcher-tableau fields.
"""
function _step_rk_imex_explicit_fallback!(state::TimestepperState, solver::InitialValueSolver,
                                          ts::TimeStepper=state.timestepper)
    _step_explicit_rk!(state, solver, ts.A_explicit, ts.b_explicit, ts.c_explicit)
end

# Singleton instances for explicit RK fallbacks (avoid allocation per call)
const _RK111_SINGLETON = RK111()
const _RK222_SINGLETON = RK222()
const _RK443_SINGLETON = RK443()

# Explicit RK fallbacks used by other timesteppers
function step_rk111!(state::TimestepperState, solver::InitialValueSolver)
    ts = _RK111_SINGLETON
    _step_explicit_rk!(state, solver, ts.A_explicit, ts.b_explicit, ts.c_explicit)
end

function step_rk222!(state::TimestepperState, solver::InitialValueSolver)
    ts = _RK222_SINGLETON
    _step_explicit_rk!(state, solver, ts.A_explicit, ts.b_explicit, ts.c_explicit)
end

function step_rk443!(state::TimestepperState, solver::InitialValueSolver)
    ts = _RK443_SINGLETON
    _step_explicit_rk!(state, solver, ts.A_explicit, ts.b_explicit, ts.c_explicit)
end

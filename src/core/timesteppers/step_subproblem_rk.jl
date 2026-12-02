# ── Per-subproblem IMEX Runge-Kutta hot path ─────────────────────────────────
#
# This is the main modern timestepper path for mixed Fourier / Chebyshev
# problems. `step_rk.jl` lands here after it finds pre-built subproblems in
# `problem.compiled.subproblems`.
#
# Runtime shape:
# - gather one Fourier-mode-sized state vector per subproblem
# - rebuild algebraic/BC forcing at each RK stage time when needed
# - apply the BC-row override in equation space
# - solve cached sparse stage systems
# - scatter the stage solution back to fields and evaluate the next stage RHS
#
# Sign convention (same as `step_rk.jl`):
#   LHS form: `M * dX/dt + L * X = F`
#   Stage solve: `(M + dt*a_ii*L) * X_i =
#                 M*X_n + dt*Σ_{j<i}(A^E_{ij}*F_j - A^I_{ij}*L*X_j)`
#
# `F_j` and `L*X_j` are evaluated after solving for `X_j`, matching the
# standard IMEX RK formulation.
# ──────────────────────────────────────────────────────────────────────────────

# Concrete-typed AXPY barrier for the IMEX history accumulation `rhs ± a*src`.
# The per-subproblem history buffers (RK `F[j]`/`LX[j]`, multistep ring entries)
# are stored as abstract `AbstractVector{ComplexF64}` so a CuArray fits the same
# slot. A bare `rhs .+= a .* src` broadcast over that abstract eltype
# dynamic-dispatches getindex/setindex! every element → boxes a ComplexF64 per
# element (profiled ~MB/step under MPI). Narrow to the concrete CPU
# `Vector{ComplexF64}` once via a union split so the hot branch compiles
# statically (zero-alloc); any other array type (CuArray, views) keeps the
# generic broadcast — still correct. Mirrors `_select_copy!` in subproblem_io.jl.
# For a `-=` site, pass `-a`: dest[i] += (-a)*src[i] is IEEE-identical to
# dest[i] -= a*src[i] (negation and the sign of the product are exact).
@inline function _sp_axpy!(dest::AbstractVector, a::Number, src::AbstractVector)
    if dest isa Vector{ComplexF64} && src isa Vector{ComplexF64}
        @inbounds @simd for i in eachindex(dest, src)
            dest[i] += a * src[i]
        end
    else
        weight = a isa Real ? real(eltype(dest))(a) : eltype(dest)(a)
        dest .+= weight .* src
    end
    return dest
end

_subproblem_vector_slots(n::Int, ::Type{T}=ComplexF64) where T = Vector{AbstractVector{T}}(undef, n)

function _subproblem_stage_vector_slots(stages::Int, n_sp::Int)
    return [_subproblem_vector_slots(n_sp) for _ in 1:stages]
end

# ── Per-step working-set reuse (cached in `state.timestepper_data`) ──────────
# The slot *containers* (MX0/RHS/ALG_F/F/LX) and the flat state-field list are
# step-INVARIANT in size (n_sp/stages fixed per solver; problem.variables fixed)
# yet were rebuilt every step. Cache + reuse them; every entry is fully
# reassigned before any read each step, so reusing the container is safe (no
# stale reference is ever read). `get!`/identity-key mirror the multistep ring
# cache idiom. The per-subproblem DATA vectors are already cached via
# `_sp_stage_vector!`; only the outer reference vectors are reused here.

"""
    _cached_state_fields!(state, problem) -> Vector{<:ScalarField}

Return the flat `collect_state_fields(problem.variables)` list, memoized on
`state.timestepper_data` keyed by the identity of `problem.variables` (fixed for
a solver's lifetime). Avoids rebuilding + reconcretizing two vectors every step.
Read-only by callers (fields are mutated, the list is not), so sharing is safe.
"""
function _cached_state_fields!(state::TimestepperState, problem)
    vars = problem.variables
    cached = get(state.timestepper_data, :_sp_state_fields, nothing)
    if cached !== nothing && cached[1] === vars
        return cached[2]
    end
    sf = collect_state_fields(vars)
    state.timestepper_data[:_sp_state_fields] = (vars, sf)
    return sf
end

"""Reusable length-`n` slot container cached under `key`; rebuilt only if `n` changed."""
function _sp_slots!(state::TimestepperState, key::Symbol, n::Int,
                    ::Type{T}=_subproblem_eltype(first(last(state.history)).dist.architecture)) where T
    v = get!(() -> _subproblem_vector_slots(n, T),
             state.timestepper_data, key)::Vector{AbstractVector{T}}
    length(v) == n || resize!(v, n)
    return v
end

"""Reusable `stages × n` nested slot container cached under `key`."""
function _sp_stage_slots!(state::TimestepperState, key::Symbol, stages::Int, n::Int,
                          ::Type{T}=_subproblem_eltype(first(last(state.history)).dist.architecture)) where T
    v = get!(() -> [_subproblem_vector_slots(n, T) for _ in 1:stages],
             state.timestepper_data, key)::Vector{Vector{AbstractVector{T}}}
    length(v) == stages || resize!(v, stages)
    @inbounds for s in 1:stages
        if !isassigned(v, s)
            v[s] = _subproblem_vector_slots(n, T)
        elseif length(v[s]) != n
            resize!(v[s], n)
        end
    end
    return v
end

# Parameter fields and BC arrays can change without a time-dependent BC flag.
# Reuse static forcing only when this exact destination already holds it.
function _ensure_alg_F!(alg_f, sp, bc_dynamic::Bool)
    if bc_dynamic || !alg_F_is_static(sp) || sp.runtime.alg_F_gathered_into !== alg_f
        gather_alg_F!(alg_f, sp)
    end
    return alg_f
end

# RHS values in the solve pencil are read-only and discarded. Restore their FFT
# storage without a collective, then release the buffer's coefficient layout:
# its grid still holds the RHS, so the next evaluation can overwrite it directly.
function _restore_subproblem_rhs!(fields, stash, solver)
    for (field, fft_data) in stash
        set_coeff_data!(field, fft_data)
    end
    _release_rhs_buffer!(fields, solver)
    return nothing
end

"""
    WoodburySolver

Block-LU solver using the Woodbury (Schur complement) approach.
Partitions the LHS matrix as:
    [A B]
    [C D]
where A is the large "bulk" block (PDE equations × PDE variables) and
D is the small "BC" block (boundary conditions × tau variables).
B and C are the off-diagonal couplings.

Factorization:
    A = bulk_lu (sparse LU)
    AinvB = A⁻¹ · B (dense, n_bulk × n_bc)
    S = D - C · AinvB (Schur complement, n_bc × n_bc dense)
    S_lu = LU of S (dense)

Block solve for (LHS · x = rhs):
    1. y1 = A⁻¹ · rhs_bulk            (sparse solve)
    2. r_bc = rhs_bc - C · y1          (sparse matvec)
    3. x_bc = S⁻¹ · r_bc               (small dense solve)
    4. x_bulk = y1 - AinvB · x_bc      (dense matvec)
"""
mutable struct WoodburySolver{BulkLU, SchurLU}
    bulk_lu::BulkLU                          # sparse LU of bulk block A
    C::SparseMatrixCSC{ComplexF64, Int}      # BC rows × bulk cols
    AinvB::Matrix{ComplexF64}                # precomputed A⁻¹ · B
    S_lu::SchurLU                            # LU of Schur complement (dense)
    bulk_rows::Vector{Int}
    bc_rows::Vector{Int}
    bulk_cols::Vector{Int}
    bc_cols::Vector{Int}
    rhs_bulk::Vector{ComplexF64}
    rhs_bc::Vector{ComplexF64}
    y1::Vector{ComplexF64}
    r_bc::Vector{ComplexF64}
    x_bc::Vector{ComplexF64}
    x_bulk::Vector{ComplexF64}
end

function WoodburySolver(bulk_lu, C::SparseMatrixCSC, AinvB::Matrix{ComplexF64}, S_lu,
                        bulk_rows::Vector{Int}, bc_rows::Vector{Int},
                        bulk_cols::Vector{Int}, bc_cols::Vector{Int})
    n_bulk = length(bulk_rows)
    n_bc = length(bc_rows)
    return WoodburySolver{typeof(bulk_lu), typeof(S_lu)}(
        bulk_lu, SparseMatrixCSC{ComplexF64, Int}(C), AinvB, S_lu,
        bulk_rows, bc_rows, bulk_cols, bc_cols,
        Vector{ComplexF64}(undef, n_bulk),
        Vector{ComplexF64}(undef, n_bc),
        Vector{ComplexF64}(undef, n_bulk),
        Vector{ComplexF64}(undef, n_bc),
        Vector{ComplexF64}(undef, n_bc),
        Vector{ComplexF64}(undef, n_bulk),
    )
end

"""Build a Woodbury solver for `LHS = a0*M_exp + b0*L_exp` given bulk/BC partition."""
function _build_woodbury(LHS::SparseMatrixCSC, sp::Subproblem)
    bulk_rows = sp.bulk_rows
    bc_rows = sp.bc_rows
    bulk_cols = sp.bulk_cols
    bc_cols = sp.bc_cols

    # Require non-empty bulk AND bc, and square bulk/bc sub-blocks
    if isempty(bulk_rows) || isempty(bc_rows)
        return nothing
    end
    if length(bulk_rows) != length(bulk_cols) || length(bc_rows) != length(bc_cols)
        return nothing
    end

    A = LHS[bulk_rows, bulk_cols]
    B = LHS[bulk_rows, bc_cols]
    C = LHS[bc_rows, bulk_cols]
    D = LHS[bc_rows, bc_cols]

    bulk_lu = lu(A; check=false)
    if !issuccess(bulk_lu)
        return nothing
    end

    # Precompute A⁻¹ · B as a dense matrix (n_bulk × n_bc)
    B_dense = Matrix{ComplexF64}(B)
    AinvB = Matrix{ComplexF64}(bulk_lu \ B_dense)

    # Schur complement: S = D - C · AinvB (dense, n_bc × n_bc)
    S = Matrix{ComplexF64}(D) - Matrix{ComplexF64}(C) * AinvB
    S_lu = lu(S; check=false)
    if !issuccess(S_lu)
        return nothing
    end

    return WoodburySolver(bulk_lu, C, AinvB, S_lu, bulk_rows, bc_rows, bulk_cols, bc_cols)
end

"""Solve `LHS · x = rhs` using a Woodbury block solver."""
function _woodbury_solve(w::WoodburySolver, rhs::AbstractVector{ComplexF64})
    n_total = length(w.bulk_cols) + length(w.bc_cols)
    x = Vector{ComplexF64}(undef, n_total)
    return _woodbury_solve!(x, w, rhs)
end

"""In-place Woodbury solve using the solver's cached work vectors."""
function _woodbury_solve!(dest::AbstractVector{ComplexF64}, w::WoodburySolver,
                          rhs::AbstractVector{ComplexF64})
    @inbounds for (i, row) in enumerate(w.bulk_rows)
        w.rhs_bulk[i] = rhs[row]
    end
    @inbounds for (i, row) in enumerate(w.bc_rows)
        w.rhs_bc[i] = rhs[row]
    end

    # 1. y1 = A⁻¹ · rhs_bulk
    ldiv!(w.y1, w.bulk_lu, w.rhs_bulk)

    # 2. r_bc = rhs_bc - C · y1
    mul!(w.r_bc, w.C, w.y1)
    @. w.r_bc = w.rhs_bc - w.r_bc

    # 3. x_bc = S⁻¹ · r_bc
    ldiv!(w.x_bc, w.S_lu, w.r_bc)

    # 4. x_bulk = y1 - AinvB · x_bc
    mul!(w.x_bulk, w.AinvB, w.x_bc)
    @. w.x_bulk = w.y1 - w.x_bulk

    # Reassemble full solution vector using the original row ordering
    for (i, col) in enumerate(w.bulk_cols)
        dest[col] = w.x_bulk[i]
    end
    for (i, col) in enumerate(w.bc_cols)
        dest[col] = w.x_bc[i]
    end
    return dest
end
# ──────────────────────────────────────────────────────────────────────────────

"""
    _refresh_bcs_for_stage!(solver, stage_time) -> Bool

Re-evaluate time-dependent BCs at `stage_time` and rewrite the
`equation_data["F"]` / `["F_expr"]` slots. Returns `true` if any BC was
actually refreshed (so the caller can re-gather the algebraic F vector),
`false` otherwise.

Only runs for time-dependent (including space+time) BCs. Pure
space-dependent BCs are already populated at solver-build time and don't
change between stages, so we skip them to avoid redundant FFT work.

For time-varying BCs this is called at every RK stage with
`t + c_implicit[i]*dt`
so multi-stage methods keep their formal order of accuracy on rapidly
varying BCs.
"""
function _refresh_bcs_for_stage!(solver::InitialValueSolver, stage_time::Real)
    bcm = solver.problem.bc_manager
    has_time_dependent_bcs(bcm) || return false
    update_time_dependent_bcs!(bcm, stage_time)
    _apply_bc_values_to_equations!(solver, stage_time)
    return true
end

_subproblem_solver_type(choice) = choice isa Tuple ? choice[1] : choice

function _subproblem_solver_kwargs(choice)
    choice isa Tuple || return ()
    kwargs = Pair{Symbol, Any}[]
    for item in choice[2:end]
        item isa Pair || continue
        key = item.first
        key isa Symbol || continue
        push!(kwargs, key => item.second)
    end
    return kwargs
end

# Uniform solve interface over the three LHS-solver backends a subproblem may
# hold: a `WoodburySolver` (block Schur), a `MatSolvers.AbstractMatSolver`
# (sparse LU/QR, CPU or GPU), or a bare factorization object (`\`). Dispatch on
# the solver type keeps the stage loop backend-agnostic. The `!` variants write
# into a caller-provided buffer to avoid per-solve allocation.
_solve_cached_system(lhs_solver::WoodburySolver, rhs::AbstractVector{ComplexF64}) =
    _woodbury_solve(lhs_solver, rhs)
_solve_cached_system(lhs_solver::MatSolvers.AbstractMatSolver, rhs::_SubproblemVector) =
    MatSolvers.solve(lhs_solver, rhs)
_solve_cached_system(lhs_solver, rhs::_SubproblemVector) = lhs_solver \ rhs

function _solve_cached_system!(dest::AbstractVector{ComplexF64}, lhs_solver::WoodburySolver,
                               rhs::AbstractVector{ComplexF64})
    _woodbury_solve!(dest, lhs_solver, rhs)
    return dest
end
function _solve_cached_system!(dest::_SubproblemVector,
                               lhs_solver::MatSolvers.AbstractMatSolver,
                               rhs::_SubproblemVector)
    MatSolvers.solve!(dest, lhs_solver, rhs)
    return dest
end
function _solve_cached_system!(dest::_SubproblemVector, lhs_solver, rhs::_SubproblemVector)
    _assign_to_buffer!(dest, lhs_solver \ rhs)
    return dest
end

_solve_implicit_stage!(dest, factor, rhs, sp) = _solve_cached_system!(dest, factor, rhs)

# A stage matrix that is singular only at this step size (dt·λ = 1 for some mode)
# has no solution for a generic right-hand side, so an inconsistent one rejects
# the step. One that is singular at every step size is a gauge or degenerate tau
# mode the formulation leaves undetermined (the RealFourier Nyquist pressure mode,
# a too-coarse first-order tau system); its least-squares solution is the
# intended one, so an inconsistency there is reported once instead. A per-mode
# residual cannot draw this line itself: a negligible residual in a nearly empty
# mode (~1e-21 absolute) is ~1e-6 of that mode's own scale.
function _solve_implicit_stage!(dest, factor::MatSolvers.SPQRSolver, rhs, sp)
    _structurally_rank_deficient(sp) &&
        return MatSolvers.solve!(dest, factor, rhs; warn_inconsistent=true)
    return MatSolvers.solve!(dest, factor, rhs; require_consistent=true)
end

function _subproblem_operator(sp::Subproblem, which::Symbol, data::AbstractVector)
    matrix = which === :M ? sp.M_min : sp.L_min
    matrix === nothing && return nothing
    return _subproblem_backend_matrix!(sp, matrix, which, data)
end

"""
    _sp_stage_vector!(sp, kind, [stage,] n, [like]) -> Vector{ComplexF64}

Fetch a reusable length-`n` work buffer cached on the subproblem under the key
`(kind, stage)` (e.g. `:rhs`, `:F_stage`, `:sol_final`). Reusing these across
timesteps is what keeps the RK hot path allocation-light. A cached buffer is
reused only when its length matches AND its device matches `like` (so a GPU run
never accidentally hands back a host buffer); otherwise a fresh zeroed buffer is
allocated on the subproblem's architecture. The `stage`-less and `like`-less
methods default to `stage = 0` and a CPU/arch-default allocation respectively.
"""
function _sp_stage_vector!(sp::Subproblem, kind::Symbol, stage::Int, n::Int,
                           like::AbstractVector)
    key = (kind, stage)
    cached = get(sp.runtime.rk_buffers, key, nothing)
    if cached !== nothing && length(cached) == n && is_gpu_array(cached) == is_gpu_array(like)
        return cached
    end
    buffer = similar_zeros(like, _subproblem_eltype(sp.dist.architecture), n)
    sp.runtime.rk_buffers[key] = buffer
    return buffer
end

function _sp_stage_vector!(sp::Subproblem, kind::Symbol, stage::Int, n::Int)
    key = (kind, stage)
    cached = get(sp.runtime.rk_buffers, key, nothing)
    if cached !== nothing && length(cached) == n
        return cached
    end
    buffer = zeros(sp.dist.architecture, _subproblem_eltype(sp.dist.architecture), n)
    sp.runtime.rk_buffers[key] = buffer
    return buffer
end

function _sp_stage_vector!(sp::Subproblem, kind::Symbol, n::Int, like::AbstractVector)
    return _sp_stage_vector!(sp, kind, 0, n, like)
end

function _sp_stage_vector!(sp::Subproblem, kind::Symbol, n::Int)
    return _sp_stage_vector!(sp, kind, 0, n)
end

# An explicit-first RK stage is the identity stage `X_1 = X_n`.  Solving
# `M * X_1 = M * X_n` is not equivalent when `M` is singular: the
# least-squares mass solve discards null-space/tau components that are part of
# the current DAE state.  Both the per-mode and batched drivers use this guard
# to leave the already-gathered state untouched for that one stage.
@inline _is_explicit_first_stage(stage::Int, a_ii::Real) =
    stage == 1 && abs(a_ii) < 1e-14

# Stage scatters write into the public fields. Keep X_n in solve-layout order
# so a failure in a later stage can undo every earlier scatter on every rank.
function _gather_rk_start!(dest, sp, fields)
    # Compression can remove columns (for example inactive tau coefficients).
    # Retain the original entries even when a successful solve would discard them.
    nraw = sp.pre_right_pinv === nothing ? length(dest) : size(sp.pre_right_pinv, 2)
    raw = _sp_stage_vector!(sp, :rk_start_raw, nraw, dest)
    _gather_subproblem_raw!(raw, sp, fields)
    return compress_variable_space!(dest, sp, raw)
end

function _rk_stage_transaction!(solve_stage!, fields, subproblems, stash, dist, batch_plan=nothing)
    try
        _collectively(solve_stage!, dist, "implicit Runge–Kutta stage")
    catch err
        if batch_plan !== nothing
            for ws in batch_plan.workspaces
                _batched_scatter_raw!(ws, fields, ws.X0_raw)
            end
        end
        modes = batch_plan === nothing ? eachindex(subproblems) : batch_plan.leftovers
        for idx in modes
            sp = subproblems[idx]
            sp.M_min === nothing && continue
            _scatter_subproblem_raw(sp, sp.runtime.rk_buffers[(:rk_start_raw, 0)], fields)
        end
        from_solve_layout!(stash, dist)
        rethrow(err)
    end
    return nothing
end

# Pure per-mode arithmetic; every mutable buffer/factor belongs to this mode.
function _solve_rk_local_mode!(sp, rhs, mx0, F, LX, alg_f, solution, factor,
                               sp_idx, stage, dt, A_exp, A_imp)
    _assign_to_buffer!(rhs, mx0)
    for j in 1:(stage - 1)
        if !iszero(A_exp[stage, j])
            _sp_axpy!(rhs, dt * A_exp[stage, j], F[j][sp_idx])
        end
        if !iszero(A_imp[stage, j])
            _sp_axpy!(rhs, -dt * A_imp[stage, j], LX[j][sp_idx])
        end
    end
    a_ii = A_imp[stage, stage]
    if abs(a_ii) > 1e-14
        apply_bc_override!(rhs, alg_f, sp, dt * a_ii)
        _solve_implicit_stage!(solution, factor, rhs, sp)
    elseif factor === nothing
        _assign_to_buffer!(solution, rhs)
    else
        _solve_cached_system!(solution, factor, rhs)
    end
    return nothing
end

"""
    step_subproblem_rk!(state::TimestepperState, solver::InitialValueSolver,
                         subproblems::Tuple)

IMEX RK step using per-Fourier-mode subproblems.

For each subproblem (Fourier mode), assembles and solves:

    (M_min + dt*A^I_{ii}*L_min) * X_i = M_min*X_n
        + dt * Σ_{j<i}( A^E_{ij}*F_j - A^I_{ij}*L_min*X_j )

where `A^E` is the explicit Butcher tableau, `A^I` is the implicit Butcher tableau,
`M_min` and `L_min` are the preconditioned sparse matrices from `build_matrices!`,
`F_j = F(X_j, t+c_j*dt)` is the explicit RHS evaluated at stage solution `X_j`,
and `L*X_j` is the implicit contribution at stage solution `X_j`.

LHS factorizations are cached in `sp.LHS_solvers` keyed by `a_ii`
(ESDIRK methods share a single factorization across all stages) and
invalidated lazily when `dt` changes via the dirty-flag path in
`_get_or_build_lhs!`.
"""
# `ts` is threaded in (default state.timestepper) so callers like step_rk_imex! can
# run a specific RK tableau for a fallback even when
# state.timestepper is a multistep type with no Butcher-tableau fields. Reading
# state.timestepper unconditionally here would FieldError on `ts.stages` in that case.
function step_subproblem_rk!(state::TimestepperState, solver::InitialValueSolver,
                              subproblems::Tuple; ts::TimeStepper=state.timestepper)
    dt = state.dt
    t  = solver.sim_time
    problem = solver.problem
    stages = ts.stages

    # Butcher tableaux (1-indexed)
    A_exp = ts.A_explicit   # explicit tableau
    A_imp = ts.A_implicit   # implicit tableau
    c_exp = ts.c_explicit   # explicit RHS evaluation times
    c_imp = ts.c_implicit   # implicit constraint-solve times

    # Collect the flat list of ScalarFields that represent the state (memoized;
    # step-invariant for a solver, so rebuilt only on the first step).
    state_fields = _cached_state_fields!(state, problem)
    _prepare_bulk_constraint_rhs!(state, solver, subproblems, state_fields)

    # Distributor handle for the mixed Fourier–Chebyshev solve-layout transpose.
    # Obtain the communicator from the fields so even a rank with no local
    # modes participates in the stage decision and solve-layout transposes.
    dist = first(state_fields).dist

    # Ensure all state fields are in coefficient space
    for f in state_fields
        ensure_layout!(f, :c)
    end

    # ── Batched per-mode plan (opt-in / GPU default) ──────────────────────
    # `nothing` unless every gate in `should_batch_modes` passed AND a working
    # set could be built, so the per-mode path below is untouched by default.
    # Built here, before the dt-change handler, because that handler must also
    # invalidate the batch factorizations. Requires the `:c` layout above (the
    # gather plan measures each mode's strided run in the coefficient array).
    batch_plan = _sp_rk_batch_plan!(state, solver, subproblems, state_fields)

    # ── LHS cache invalidation (symbolic-reuse aware) ─────────────────────
    # When `dt` changes, the LHS matrix `(M + dt*a_ii*L)` has new numeric
    # values but the same sparsity pattern (assuming the expanded-pattern
    # fast path is active — which it is by default). Rather than dumping
    # the cached LU and triggering a full symbolic + numeric rebuild, we
    # mark each cached `a_ii` entry as "needs refactor" and
    # `_get_or_build_lhs!` calls `MatSolvers.refactor!` which reuses the
    # cached symbolic factor and runs only the numeric phase. Saves
    # 30–60% of the LU cost under adaptive CFL.
    prev_dt = get(state.timestepper_data, :_sp_rk_dt, NaN)
    if prev_dt != dt
        for sp in subproblems
            sp.M_min === nothing && continue
            # Mark all cached entries dirty; _get_or_build_lhs! will
            # refactor in place on the next call.
            for a_ii_key in keys(sp.LHS_solvers)
                sp.runtime.lhs_dirty[a_ii_key] = true
            end
        end
        # The batched path's dense LHS is `M_exp + dt*a_ii*L_exp` too, so a dt
        # change invalidates it identically. Mark it dirty here rather than
        # relying on the `(dt, a_ii)` key alone: the key and the flag together
        # are what make a stale factorization impossible to serve.
        if batch_plan !== nothing
            for batch in batch_plan.batches
                batch.dirty[] = true
            end
        end
        state.timestepper_data[:_sp_rk_dt] = dt
    end

    # Batched buckets exist: the whole step runs there, leftovers included.
    if batch_plan !== nothing
        return step_subproblem_rk_batched!(solver, state, dt, t, batch_plan,
                                           subproblems, state_fields, dist, ts)
    end

    # ── Pre-stage: compute M*X_n per subproblem ──────────────────────────
    n_sp = length(subproblems)

    # Reused slot containers (cached on state.timestepper_data; every entry is
    # reassigned below before any read, so reuse introduces no stale reference).
    MX0 = _sp_slots!(state, :_sp_rk_MX0, n_sp)
    # F[j][sp_idx] = F(X_j) gathered per subproblem (evaluated AFTER stage j solve)
    F   = _sp_stage_slots!(state, :_sp_rk_F, stages, n_sp)
    # LX[j][sp_idx] = L*X_j per subproblem (evaluated AFTER stage j solve)
    LX  = _sp_stage_slots!(state, :_sp_rk_LX, stages, n_sp)
    RHS = _sp_slots!(state, :_sp_rk_RHS, n_sp)
    # Algebraic-constraint F (from BC / no-M equations), packed in equation
    # space with zeros at PDE rows. Computed ONCE per step because BC values
    # are stage-independent. Used to override BC rows in the stage RHS with
    # `dt*a_ii*F_alg`, yielding `L_row*X = F_alg` at each stage (correct DAE
    # enforcement). Without this override, the accumulated IMEX-RK formula
    # scales BC F by `A^E[i,j]/a_ii` (= 1/γ for RK222 stage 2 = 2+√2 ≈ 3.414)
    # and inhomogeneous BCs would be enforced at the wrong value.
    ALG_F = _sp_slots!(state, :_sp_rk_ALG_F, n_sp)
    solutions = _sp_slots!(state, :_sp_rk_solutions, n_sp)
    factors = _local_mode_factor_slots!(state, n_sp)
    threaded_modes = _thread_local_modes(solver.base.threaded_modes, subproblems,
                                         solver.base.matsolver)

    # ── Solve-layout bracketing (mixed Fourier–Chebyshev distributed only) ──
    # The state needs the FFT pencil ONLY at `evaluate_rhs_buffered` (which reads
    # grid space via the PencilFFT); every per-mode gather/scatter needs the solve
    # pencil. So we enter the solve pencil ONCE here and stay there for the whole
    # step, popping back to the FFT pencil only around each `evaluate_rhs` call
    # (and once at the end before pushing to history). `solve_stash` threads the
    # active solve→fft restore pairs. This collapses the old per-region
    # to_solve/from_solve round-trips (which transposed solve→fft→solve with
    # nothing reading the FFT layout in between). No-op outside distributed
    # mixed-basis runs. One collective transpose for the whole field list.
    # `fuse_from_grid=true`: state may be in grid space (first step, or after an
    # evaluate_rhs pulled it to :g), so fuse the coupled DCT into the single
    # fft→solve transpose. Safe because state is restored by `from_solve_layout!`
    # (a real transpose back), not a pointer swap. F fields keep the default.
    # Whether this problem has any time-dependent BCs. If so, ALG_F is
    # re-gathered every step here AND the stage loop below refreshes it at each
    # implicit stage time `t + c_imp[i]*dt` to retain full stage-order accuracy on
    # rapidly-varying BCs. STATIC BCs are populated at solver build time and
    # never change — their ALG_F is gathered exactly once into the cached stage
    # vector (identity-checked via `alg_F_gathered_into`), not rebuilt on the
    # host and re-uploaded once per subproblem per step.
    bc_dynamic = has_time_dependent_bcs(problem.bc_manager)

    solve_stash = to_solve_layout!(state_fields, dist; fuse_from_grid=true)
    for (sp_idx, sp) in enumerate(subproblems)
        if sp.M_min === nothing
            MX0[sp_idx] = ComplexF64[]
            RHS[sp_idx] = ComplexF64[]
            ALG_F[sp_idx] = ComplexF64[]
            continue
        end
        n_eq = size(sp.M_min, 1)
        n_var = size(sp.M_min, 2)
        mx0 = _sp_stage_vector!(sp, :mx0, n_eq)
        rhs = _sp_stage_vector!(sp, :rhs, n_var)
        x0_pre = _gather_rk_start!(rhs, sp, state_fields)
        _apply_subproblem_operator!(mx0, _subproblem_operator(sp, :M, x0_pre), x0_pre)
        MX0[sp_idx] = mx0
        RHS[sp_idx] = rhs

        alg_f = _sp_stage_vector!(sp, :alg_f, n_eq, mx0)
        ALG_F[sp_idx] = _ensure_alg_F!(alg_f, sp, bc_dynamic)
    end
    # NO from_solve here: the pre-stage gather only READS state (MX0 = M·X_n),
    # leaving it unmodified in the solve pencil. The stage loop's first gather
    # needs exactly that solve pencil, and nothing reads the FFT layout in
    # between — so we keep state in solve (cancels the old pre-stage→stage-1
    # round-trip). `solve_stash` carries through to the first `evaluate_rhs` pop.

    # ── Stage loop ────────────────────────────────────────────────────────
    # Each stage: build RHS → solve → scatter → evaluate F and L*X at solution
    skip_final_rhs = _rk_final_stage_rhs_unused(ts)
    for i in 1:stages
        state.current_substep = i

        # Per-stage BC refresh + ALG_F re-gather (only for dynamic BCs).
        # `update_time_dependent_bcs!` / `_apply_bc_values_to_equations!`
        # rewrite `equation_data[eq_idx]["F"]`, which `gather_alg_F!` reads
        # on each call, so we simply re-gather after refreshing.
        if bc_dynamic
            stage_time = t + dt * c_imp[i]
            if _refresh_bcs_for_stage!(solver, stage_time)
                for (sp_idx, sp) in enumerate(subproblems)
                    sp.M_min === nothing && continue
                    alg_f = ALG_F[sp_idx]
                    gather_alg_F!(alg_f, sp)
                end
            end
        end

        # Prepare factors and workspaces on the coordinating task: cache growth,
        # factorization and backend discovery must finish before workers start.
        a_ii = A_imp[i, i]
        if !_is_explicit_first_stage(i, a_ii)
            _rk_stage_transaction!(state_fields, subproblems, solve_stash, dist) do
                for (sp_idx, sp) in enumerate(subproblems)
                    sp.M_min === nothing && continue
                    solutions[sp_idx] = _sp_stage_vector!(sp, :sol_stage, i,
                                                         size(sp.M_min, 2), RHS[sp_idx])
                    factors[sp_idx] = abs(a_ii) < 1e-14 ?
                        _get_or_compute_mass_lu!(sp) : _get_or_build_lhs!(sp, i, dt, a_ii)
                end

                # Workers mutate only disjoint mode buffers and each mode's factor
                # scratch. No field access, layout changes, lazy caches or MPI here.
                _foreach_local_mode!(n_sp, threaded_modes) do sp_idx
                    sp = subproblems[sp_idx]
                    sp.M_min === nothing && return
                    _solve_rk_local_mode!(sp, RHS[sp_idx], MX0[sp_idx], F, LX,
                                          ALG_F[sp_idx], solutions[sp_idx], factors[sp_idx],
                                          sp_idx, i, dt, A_exp, A_imp)
                end
            end

            # coeff_data! and zero-dimensional tau slots can be shared between
            # modes, so field writes remain ordered on the coordinating task.
            for (sp_idx, sp) in enumerate(subproblems)
                sp.M_min === nothing && continue
                scatter_inputs(sp, solutions[sp_idx], state_fields)
            end
        end

        # Nothing reads `F[stages]` or `LX[stages]` once the tableau retires the
        # weighted final update (see `_rk_final_stage_rhs_unused`): the state this
        # step returns is the stage solution just scattered above. Skipping the
        # block below drops one full `evaluate_rhs_buffered` — with its transforms,
        # its per-mode `gather_eqn_F!`, and its `L*X` matvec — per step: a fifth of
        # them for RK443, a third for RK222/RKGFY, half for RK111.
        #
        # The layout bracket stays balanced. `solve_stash` is still armed from the
        # previous `to_solve_layout!`, the state is still in the solve pencil (which
        # is what the final projection's `gather_inputs!` wants), and the exit below
        # pops it exactly once.
        skip_final_rhs && i == stages && continue

        # Pop to grid for `evaluate_rhs_buffered` (the ONLY operation in the loop
        # that needs grid space via the PencilFFT). Consumes the active solve_stash.
        # `to_grid=true`: state is next read ONLY by `evaluate_rhs_buffered` below
        # (which wants `:g`) — nothing reads the fft-pencil coeff in between — so land
        # it at `:g` directly, folding away the backward coupled-DCT round-trip that
        # `evaluate_rhs`'s `backward_transform!` would otherwise do (fft→solve→solve→fft).
        # `evaluate_rhs`'s `ensure_layout!(:g)` then no-ops; the next `to_solve_layout!`
        # (fuse_from_grid) already expects `:g`, so the bracket stays balanced.
        from_solve_layout!(solve_stash, dist; to_grid=true)

        # Evaluate F[i] and LX[i] AFTER the solve, at the stage i solution.
        # This matches step_rk_imex! where F_exp_vecs[s] and F_imp_vecs[s]
        # are computed after the stage solve (step_rk.jl lines 176-179).
        #
        # `evaluate_rhs` returns per-STATE-FIELD F values for PDE equations.
        # `gather_eqn_F!` packs them into equation-space rows, leaving BC rows
        # at zero — those are handled by the `ALG_F` override above because
        # the IMEX-RK accumulation formula gives the wrong `1/γ` scaling for
        # inhomogeneous algebraic constraints like `T(z=0) = 1`.
        F_fields = evaluate_rhs_buffered(solver, state_fields, t + dt * c_exp[i])
        _group_rhs_coefficients!(F_fields)
        # Both the per-mode RHS gather (`gather_eqn_F!` reads F_fields' coeffs)
        # and the state re-gather (`gather_inputs!`) need solve layout. Transpose
        # state AND F_fields ONCE each, OUTSIDE the loop. F_fields are read-only
        # here (their solved values are discarded after this stage), so they need
        # no transpose BACK — but the lazy/buffered RHS reuses the SAME F field
        # objects across stages, so we must restore their coeff STORAGE pointer to
        # the FFT pencil (a local pointer swap, no collective) or the next
        # `evaluate_rhs_buffered` would transform into the wrong (solve) pencil.
        # State was just pulled to :g by `evaluate_rhs_buffered` above, so the fused
        # grid→solve path fires here EVERY stage (the dominant win). F fields are
        # restored by pointer swap below, so they keep the default (non-fused).
        solve_stash = to_solve_layout!(state_fields, dist; fuse_from_grid=true)
        _fg_F_stash = to_solve_layout!(F_fields, dist)
        for (sp_idx, sp) in enumerate(subproblems)
            sp.M_min === nothing && continue
            f_stage = _sp_stage_vector!(sp, :F_stage, i, size(sp.M_min, 1), MX0[sp_idx])
            x_pre = RHS[sp_idx]
            gather_eqn_F!(f_stage, sp, solver, F_fields, state_fields)
            gather_inputs!(x_pre, sp, state_fields)
            L_op = _subproblem_operator(sp, :L, x_pre)
            lx_stage = _sp_stage_vector!(sp, :LX_stage, i, length(x_pre), x_pre)
            _apply_subproblem_operator!(lx_stage, L_op, x_pre)
            F[i][sp_idx] = f_stage
            LX[i][sp_idx] = lx_stage
        end
        # State STAYS in the solve pencil (no from_solve): the next stage's gather
        # — or the final update — needs exactly this layout, and nothing reads the
        # FFT layout before then. solve_stash remains armed for the next pop.
        _restore_subproblem_rhs!(F_fields, _fg_F_stash, solver)
    end

    # The public state is at `t + dt`, which need not be the final tableau
    # abscissa for an arbitrary IMEX pair. Refresh dynamic algebraic targets at
    # that exact time when needed; the implicit tableau determines when the
    # constraint solve occurs. Its last abscissa is 1 for every built-in scheme.
    if bc_dynamic && c_imp[end] != 1.0 && _refresh_bcs_for_stage!(solver, t + dt)
        for (sp_idx, sp) in enumerate(subproblems)
            sp.M_min === nothing && continue
            gather_alg_F!(ALG_F[sp_idx], sp)
        end
    end

    # Both tableaux must be stiffly accurate to retain the final stage.
    # Singular stage systems use least squares, which can leave a boundary
    # residual even for a stiffly accurate tableau. Correct that residual before
    # exposing the final state, retaining the stage's pressure/tau values.
    if _rk_stiffly_accurate(ts)
        for (sp_idx, sp) in enumerate(subproblems)
            sp.M_min === nothing && continue
            isempty(sp.constraint_rows) && continue
            _gpu_subproblem_execution(sp) && continue
            x = RHS[sp_idx]
            gather_inputs!(x, sp, state_fields)
            _project_final_constraints!(x, x, ALG_F[sp_idx], state, sp)
            scatter_inputs(sp, x, state_fields)
        end
        from_solve_layout!(solve_stash, dist)
        _push_trim!(state.history, state_fields, 1)
        return nothing
    end

    # Weighted update for alternative, non-stiffly-accurate tableaux.
    b_imp = ts.b_implicit
    b_exp = ts.b_explicit
    # State is ALREADY in the solve pencil (carried from the last stage's F/LX
    # gather), so no transpose here — `scatter_inputs` writes the updated state
    # directly per mode. solve_stash is still armed and is consumed below.
    for (sp_idx, sp) in enumerate(subproblems)
        sp.M_min === nothing && continue

        # Cached scratch buffer for the final-update rhs (size n_eq). Reusing
        # a persistent vector instead of `copy(MX0[sp_idx])` eliminates one
        # ComplexF64 allocation per subproblem per step.
        rhs = _sp_stage_vector!(sp, :final_rhs, size(sp.M_min, 1), MX0[sp_idx])
        copyto!(rhs, MX0[sp_idx])
        for s in 1:stages
            if !iszero(b_exp[s])
                _sp_axpy!(rhs, dt * b_exp[s], F[s][sp_idx])
            end
            if !iszero(b_imp[s])
                _sp_axpy!(rhs, -dt * b_imp[s], LX[s][sp_idx])
            end
        end

        # A tau/DAE mass matrix has zero algebraic rows. First recover the normal
        # weighted RK mass update, then (for moving constraints on CPU) apply a
        # cached smooth correction in the differential-variable subspace.
        # Solving one augmented mass/L system here creates an unstable recurrence
        # for valid redundant-tau formulations even with rank-revealing QR/SVD.
        # The weighted mass update has no algebraic rows, so even a static
        # constraint can drift when an explicit forcing is not tangent to its
        # boundary trace. The smooth differential-space lifting is stable for
        # redundant tau variables and therefore applies to every constrained
        # CPU subproblem. GPU uses its device-resident augmented solve.
        constrained = !isempty(sp.constraint_rows)
        gpu_constrained = constrained && _gpu_subproblem_execution(sp)
        if gpu_constrained
            apply_bc_override!(rhs, ALG_F[sp_idx], sp, 1.0)
        end
        M_lu = gpu_constrained ? _get_or_compute_constrained_mass_lu!(state, sp) :
                                _get_or_compute_mass_lu!(sp)
        if M_lu !== nothing
            x_sol = _sp_stage_vector!(sp, :sol_final, size(sp.M_min, 2), RHS[sp_idx])
            _solve_cached_system!(x_sol, M_lu, rhs)
            if constrained && !gpu_constrained
                _project_final_constraints!(x_sol, RHS[sp_idx], ALG_F[sp_idx],
                                            state, sp)
            end
        else
            # Singular M (DAE): last stage already satisfies constraints
            # via the implicit SA property. Keep the last stage value.
            continue
        end
        scatter_inputs(sp, x_sol, state_fields)
    end
    # Restore state to the FFT pencil before pushing to history (output handlers
    # read grid space via the PencilFFT). Consumes the final armed solve_stash.
    from_solve_layout!(solve_stash, dist)

    # ── Push new state to history ─────────────────────────────────────────
    _push_trim!(state.history, state_fields, 1)
end

struct _ConstraintProjectorData
    source_constraint::Matrix{ComplexF64}
    constraint::Matrix{ComplexF64}
    constraint_rows::Vector{Int}
    algebraic_columns::Vector{Int}
    selected::Vector{Int}
    selected_correction::Matrix{ComplexF64}
end

# This CPU-only cache compares the original matrices by identity. Its concrete
# value type lets each mode retrieve the stored projector without boxing it.
mutable struct _ConstraintProjector
    const M::SparseMatrixCSC
    const L::SparseMatrixCSC
    const data::_ConstraintProjectorData
end

"""
Hash the logical boundary-row slice of `L` together with its zero-mass columns.

Do not form `L[constraint_rows, :]` here. This lookup runs once for every
Fourier-mode subproblem on the first projected RK step; materialising that
dense slice before consulting the shared-data pool made cold-start allocation
scale as `nmodes * nconstraints * nvariables` in 2D/3D.
"""
function _constraint_projector_fingerprint(L::AbstractMatrix,
                                           constraint_rows::AbstractVector{Int},
                                           algebraic_columns::AbstractVector{Int})
    fingerprint = hash((length(constraint_rows), size(L, 2),
                        length(algebraic_columns)))
    @inbounds for column in algebraic_columns
        fingerprint = hash(column, fingerprint)
    end

    @inbounds for column in axes(L, 2)
        for row in constraint_rows
            fingerprint = hash(ComplexF64(L[row, column]), fingerprint)
        end
    end
    return fingerprint
end

"""Exact, allocation-free collision check against a pooled constraint slice."""
function _constraint_projector_matches(source_constraint::Matrix{ComplexF64},
                                       L::AbstractMatrix,
                                       constraint_rows::AbstractVector{Int},
                                       algebraic_columns::AbstractVector{Int})
    size(source_constraint) == (length(constraint_rows), size(L, 2)) ||
        return false

    @inbounds for column in axes(L, 2)
        for (row_position, row) in pairs(constraint_rows)
            source_constraint[row_position, column] == ComplexF64(L[row, column]) ||
                return false
        end
    end
    return true
end

"""Materialise a boundary-row slice only after the shared pool misses."""
function _materialize_constraint(L::AbstractMatrix,
                                 constraint_rows::AbstractVector{Int})
    constraint = zeros(ComplexF64, length(constraint_rows), size(L, 2))
    @inbounds for column in axes(L, 2)
        for (row_position, row) in pairs(constraint_rows)
            constraint[row_position, column] = L[row, column]
        end
    end
    return constraint
end

"""Build or retrieve the CPU projector for a subproblem's algebraic rows."""
function _get_or_compute_constraint_projector!(state::TimestepperState,
                                                sp::Subproblem)
    M = sp.M_min
    L = sp.L_min
    (M === nothing || L === nothing || isempty(sp.constraint_rows)) && return nothing

    cache = get!(state.timestepper_data, :_sp_rk_constraint_projectors) do
        IdDict{Any, _ConstraintProjector}()
    end::IdDict{Any, _ConstraintProjector}
    entry = get(cache, sp, nothing)
    if entry !== nothing && entry.M === M && entry.L === L
        return entry
    end

    # Project through physical/differential variables only. Algebraic
    # pressure/tau columns have no time derivative and must not carry the
    # correction; allowing them to cancel the residual recreates the unstable
    # augmented-DAE nullspace this projector is designed to avoid.
    zero_columns = _zero_mass_columns(M)

    # Boundary rows are normally identical across all Fourier modes of one
    # batch. Look up their shared row slice and tiny right inverse without first
    # allocating a dense O(nvariables*nconstraints) candidate for every mode.
    fingerprint = _constraint_projector_fingerprint(L, sp.constraint_rows, zero_columns)
    pool = get!(state.timestepper_data, :_sp_rk_constraint_projector_data) do
        Dict{UInt, Vector{_ConstraintProjectorData}}()
    end::Dict{UInt, Vector{_ConstraintProjectorData}}
    candidates = get(pool, fingerprint, nothing)
    if candidates !== nothing
        for data in candidates
            if data.algebraic_columns == zero_columns &&
               _constraint_projector_matches(data.source_constraint, L,
                                             sp.constraint_rows, zero_columns)
                entry = _ConstraintProjector(M, L, data)
                cache[sp] = entry
                return entry
            end
        end
    end

    # Only a genuinely new boundary operator reaches the materialisation path.
    full_constraint = _materialize_constraint(L, sp.constraint_rows)

    # Rank and lifting selection use only differential columns, but the final
    # residual below must use the ORIGINAL row. A constraint may legitimately
    # mix both spaces (for example `integ(b) + gauge = target`): after restoring
    # the algebraic stage value, its contribution still belongs in the residual
    # that is corrected through `b`.
    differential_constraint = copy(full_constraint)
    isempty(zero_columns) ||
        fill!(view(differential_constraint, :, zero_columns), 0)

    # Some subproblems mix physical boundary rows with constraints that can be
    # satisfied only by algebraic variables (the zero-Fourier pressure gauge is
    # the common case). A problem-wide time-dependent BC flag must not make us
    # demand differential-space rank from those rows. Retain a maximal
    # independent subset of the rows that is actually projectable through the
    # differential variables; algebraic-only rows remain at their stage-solve
    # values.
    constraint_rows = Int[]
    row_rank = 0
    target_rank = rank(differential_constraint)
    for row in axes(differential_constraint, 1)
        trial = [constraint_rows; row]
        trial_rank = rank(view(differential_constraint, trial, :))
        if trial_rank > row_rank
            push!(constraint_rows, row)
            row_rank = trial_rank
            row_rank == target_rank && break
        end
    end
    constraint = length(constraint_rows) == size(full_constraint, 1) ?
                 full_constraint : full_constraint[constraint_rows, :]
    projectable_constraint =
        length(constraint_rows) == size(differential_constraint, 1) ?
        differential_constraint : differential_constraint[constraint_rows, :]

    # Build a sparse right inverse from the earliest independent differential
    # columns. In coefficient ordering these are the lowest retained spectral
    # modes, so endpoint corrections are smooth liftings (constant/linear for
    # two Dirichlet conditions) instead of the dense Moore-Penrose correction
    # that spreads a trace residual over every Chebyshev mode and excites an
    # unstable high-frequency recurrence.
    is_algebraic = falses(size(projectable_constraint, 2))
    is_algebraic[zero_columns] .= true
    selected = Int[]
    selected_rank = 0
    for column in axes(projectable_constraint, 2)
        is_algebraic[column] && continue
        trial = [selected; column]
        trial_rank = rank(view(projectable_constraint, :, trial))
        if trial_rank > selected_rank
            push!(selected, column)
            selected_rank = trial_rank
            selected_rank == target_rank && break
        end
    end
    selected_rank == size(constraint, 1) || throw(ArgumentError(
        "Dynamic boundary constraints for group=$(sp.group) could not be " *
        "resolved in the differential-variable subspace."))

    # Only the selected low-mode rows can be nonzero in the lifting. Retaining
    # a full nvariables-by-nconstraints matrix for every Fourier mode roughly
    # doubled projector storage in 2D/3D, even though almost all of it was zero.
    selected_correction = isempty(selected) ? zeros(ComplexF64, 0, 0) :
                          pinv(projectable_constraint[:, selected])
    data = _ConstraintProjectorData(full_constraint, constraint, constraint_rows,
                                    zero_columns, selected, selected_correction)
    if candidates === nothing
        pool[fingerprint] = _ConstraintProjectorData[data]
    else
        push!(candidates, data)
    end
    entry = _ConstraintProjector(M, L, data)
    cache[sp] = entry
    return entry
end

"""Enforce final algebraic targets with a cached smooth spectral lifting."""
function _project_final_constraints!(x::AbstractVector{ComplexF64},
                                     last_stage_x::AbstractVector{ComplexF64},
                                     alg_f::AbstractVector{ComplexF64},
                                     state::TimestepperState,
                                     sp::Subproblem)
    projector = _get_or_compute_constraint_projector!(state, sp)
    projector === nothing && return x
    data = projector.data

    # M does not determine pressure/tau variables. Its rank-revealing solve
    # chooses zeros for those columns, which used to erase a valid hydrostatic
    # pressure field from the public state. All built-in RK tableaux end at
    # c_implicit[end] == 1, so the last stage already contains their final-time
    # values (including RK111, whose explicit abscissa is instead zero).
    @inbounds for column in data.algebraic_columns
        x[column] = last_stage_x[column]
    end

    isempty(data.selected) && return x

    residual = _sp_stage_vector!(sp, :final_constraint_residual,
                                 length(data.constraint_rows), x)
    delta = _sp_stage_vector!(sp, :final_constraint_correction,
                              length(data.selected), x)
    return _apply_constraint_correction!(x, alg_f, sp.constraint_rows, data, residual, delta)
end

# Specialize on both workspace vectors after retrieving them from the backend cache.
function _apply_constraint_correction!(x, alg_f, rows, data, residual, delta)
    mul!(residual, data.constraint, x)
    @inbounds for (i, row_position) in enumerate(data.constraint_rows)
        residual[i] = alg_f[rows[row_position]] - residual[i]
    end
    mul!(delta, data.selected_correction, residual)
    @inbounds for i in eachindex(data.selected)
        x[data.selected[i]] += delta[i]
    end
    return x
end

"""
    _get_or_compute_constrained_mass_lu!(state, sp)

Return a cached GPU solver for the final-update projection matrix obtained from
`sp.M_min` by restoring the algebraic rows and columns from `sp.L_min`. This is
the per-subproblem analogue of `_get_constrained_mass_solver!` in the global RK
path: differential rows retain the RK mass update while pressure/tau columns
provide the degrees of freedom needed to enforce the final-time constraints.
The factorization is independent of `dt`. CPU stepping uses
`_project_final_constraints!` instead, which is stable for redundant tau fields.
"""
function _get_or_compute_constrained_mass_lu!(state::TimestepperState,
                                               sp::Subproblem)
    isempty(sp.constraint_rows) && return _get_or_compute_mass_lu!(sp)
    _gpu_subproblem_execution(sp) || throw(ArgumentError(
        "The augmented constrained-mass solver is GPU-only; CPU final updates " *
        "must use _project_final_constraints!."))
    M = sp.M_min
    L = sp.L_min
    (M === nothing || L === nothing) && return nothing

    cache = get!(state.timestepper_data, :_sp_rk_constrained_mass_solvers) do
        IdDict{Any, Any}()
    end
    entry = get(cache, sp, nothing)
    if entry !== nothing && entry.M === M && entry.L === L
        return entry.solver
    end

    constrained_mass = _augmented_constrained_mass_matrix(M, L, sp.constraint_rows)
    solver_type = _subproblem_solver_type(sp.solver.base.matsolver)
    solver_kwargs = _subproblem_solver_kwargs(sp.solver.base.matsolver)
    # Keep device-resident execution strict: silently staging a constrained
    # solve through CPU QR would violate the GPU path's ownership contract.
    constrained_solver = try
        MatSolvers.solver_instance(solver_type, constrained_mass; solver_kwargs...)
    catch err
        error("GPU constrained-mass factorization failed for group=$(sp.group); " *
              "CPU sparse/dense fallback is disabled. Original error: " *
              "$(sprint(showerror, err))")
    end

    cache[sp] = (M=M, L=L, solver=constrained_solver)
    return constrained_solver
end

# ── Helper: get or build LHS factorization for a stage ────────────────────────

# Subproblem matrix slots are intentionally backend/type-erased. Recover their
# concrete sparse storage before broadcasting over values on every mode/stage.
function _update_subproblem_lhs_values!(lhs::SparseMatrixCSC, mass::SparseMatrixCSC,
                                       linear::SparseMatrixCSC, coeff::ComplexF64)
    lhs.nzval .= mass.nzval .+ coeff .* linear.nzval
    return lhs
end

function _store_rk_lhs_solver!(sp, a_ii, factor)
    sp.LHS_solvers[a_ii] = factor
    sp.runtime.lhs_dirty[a_ii] = false
    return factor
end

"""
    _get_or_build_lhs!(sp, stage_idx, dt, a_ii)

Return a cached solver for `(M_min + dt*a_ii*L_min)`, building it lazily.

### Cache structure

`sp.LHS_solvers` is a `Dict{Float64, Any}` keyed by `a_ii` — NOT by
stage index. For ESDIRK methods where every implicit stage shares the
same `γ` on the diagonal (RK222, RK443), a single factorization is
built once and reused across all stages, saving `(stages - 1)` LU
factorizations per step. For non-ESDIRK DIRKs with distinct per-stage
`a_ii` values, each distinct `a_ii` gets its own cache entry.

### Dt changes

When `dt` changes, the dt-change handler in `step_subproblem_rk!` marks
each cached entry as dirty via `sp.runtime.lhs_dirty[a_ii]`. The
next call to `_get_or_build_lhs!` detects the dirty flag and refactors
in place via `MatSolvers.refactor!` — reusing the cached symbolic
factorization and running only the numeric phase.

The `stage_idx` parameter is kept for logging/diagnostic purposes only;
the cache lookup uses `a_ii`.
"""
function _get_or_build_lhs!(sp::Subproblem, stage_idx::Int, dt::Float64, a_ii::Float64)
    M = sp.M_min
    L = sp.L_min
    if M === nothing
        return nothing
    end
    cached = get(sp.LHS_solvers, a_ii, nothing)
    is_dirty = get(sp.runtime.lhs_dirty, a_ii, false)
    if cached !== nothing && !is_dirty
        # With several distinct implicit diagonals, a user-provided solver
        # can still reference the shared LHS from its constructor.
        if length(sp.LHS_solvers) > 1 && sp.M_exp !== nothing &&
           sp.L_exp !== nothing && sp.LHS !== nothing
            _update_subproblem_lhs_values!(sp.LHS, sp.M_exp, sp.L_exp, ComplexF64(dt * a_ii))
        end
        return cached
    end

    # Rebuild the LHS matrix. The fast path updates `sp.LHS.nzval` in
    # place — same sparsity pattern as the previously-cached factor, so
    # we can refactor via symbolic reuse below.
    LHS = if sp.M_exp !== nothing && sp.L_exp !== nothing && sp.LHS !== nothing
        coeff = ComplexF64(dt * a_ii)
        _update_subproblem_lhs_values!(sp.LHS, sp.M_exp, sp.L_exp, coeff)
    elseif L !== nothing && abs(a_ii) > 1e-14
        M + dt * a_ii * L
    else
        copy(M)
    end

    # Symbolic-reuse fast path: cached solver exists but dt has changed.
    # Call `refactor!` to reuse the symbolic factorization and run only
    # the numeric phase. Works for any `AbstractMatSolver` subtype that
    # defines `refactor!` — CPU `SparseLUSolver`, GPU `CuSparseLU`
    # (Float64 via cusolverRF). Detected via `hasmethod` so the check is
    # independent of whether CUDA.jl is loaded.
    if cached !== nothing && is_dirty && !_gpu_lhs_pinned(sp, a_ii) &&
       hasmethod(MatSolvers.refactor!, Tuple{typeof(cached), typeof(LHS)})
        try
            MatSolvers.refactor!(cached, LHS)
            sp.runtime.lhs_dirty[a_ii] = false
            return cached
        catch err
            @debug "refactor! failed, falling back to full rebuild" exception=(err, catch_backtrace())
            # fall through to build-from-scratch
        end
    end
    # Fresh build (first call at this a_ii, or refactor failed).
    solver_type = _subproblem_solver_type(sp.solver.base.matsolver)
    solver_kwargs = _subproblem_solver_kwargs(sp.solver.base.matsolver)

    # Woodbury block-LU is only safe when the bulk/BC metadata keeps coupling
    # taus in the bulk block. The partition is built during matrix assembly
    # from the permuted/filterd sparse structure rather than from DOF size
    # alone, so first-order/tau formulations can still use the Schur solve.
    has_woodbury_partition = !isempty(sp.bulk_rows) && !isempty(sp.bc_rows) &&
                             length(sp.bulk_rows) == length(sp.bulk_cols) &&
                             length(sp.bc_rows) == length(sp.bc_cols)
    if has_woodbury_partition && solver_type == MatSolvers.SparseLUSolver
        w = _build_woodbury(LHS, sp)
        if w !== nothing
            return _store_rk_lhs_solver!(sp, a_ii, w)
        end
    end

    try
        lhs_solver = MatSolvers.solver_instance(solver_type, LHS; solver_kwargs...)
        return _store_rk_lhs_solver!(sp, a_ii, lhs_solver)
    catch err
        if _gpu_subproblem_execution(sp)
            pinned = _gpu_singular_factorization(sp, solver_type, LHS, solver_kwargs,
                                                 "IMEX stage $stage_idx system")
            if pinned !== nothing
                _mark_gpu_lhs_pinned!(sp, a_ii)
                return _store_rk_lhs_solver!(sp, a_ii, pinned)
            end
            error("GPU subproblem factorization failed for group=$(sp.group), " *
                  "stage=$stage_idx; CPU sparse/dense fallback is disabled. " *
                  "Original error: $(sprint(showerror, err))")
        end
        # Rank-deficient stage system. Legitimate for a pressure gauge mode of an
        # incompressible problem (the RealFourier Nyquist mode of Rayleigh–Bénard,
        # where ∂x vanishes and the pressure constant is undetermined, reaches here),
        # where the least-squares solve is the intended treatment. NOT safe for two
        # tau variables lifted to the same mode under a moving boundary condition
        # (exponentially unstable, 2026-09-05 audit) — that formulation is refused
        # at problem build by `_check_duplicate_tau_lifts`, so a system reaching
        # this point is announced with a warning, not silently solved.
        if solver_type != MatSolvers.SPQRSolver
            try
                qr_solver = MatSolvers.solver_instance(MatSolvers.SPQRSolver, LHS)
                @warn "step_subproblem_rk!: singular IMEX stage $stage_idx for subproblem " *
                      "group=$(sp.group) ($(sprint(showerror, err))). Using sparse QR " *
                      "to solve compatible pressure/gauge modes and reject inconsistent stages." maxlog=1
                return _store_rk_lhs_solver!(sp, a_ii, qr_solver)
            catch qr_err
                @debug "step_subproblem_rk!: sparse QR fallback also failed for group=$(sp.group), stage=$stage_idx" exception=qr_err
            end
        end
        _throw_singular_stage_system(sp, "the IMEX stage system (M + dt·a·L) at stage $stage_idx", err)
    end
end

_throw_singular_stage_system(sp, what::String, err) = throw(ArgumentError(
    "$what for subproblem group=$(sp.group) could not be factorized " *
    "($(sprint(showerror, err))). A singular stage system means the tau/boundary rows " *
    "do not close the equations for this Fourier mode — most often two tau variables " *
    "lifted to the SAME mode (`lift(tau1, b, -1) + lift(tau2, b, -1)`; use -1 and -2), " *
    "or a boundary condition that is missing or duplicated. Neither sparse LU nor " *
    "sparse QR could factor it, so there is no solve to fall back to."))

"""
    _get_or_compute_mass_lu!(sp)

Return a cached solver for the mass matrix `sp.M_min`.
The solver is cached in `sp.runtime.mass_solver`.

This is used for stages where `a_ii = 0` (e.g., ESDIRK first stage)
and for the non-stiffly-accurate final update.
"""
function _get_or_compute_mass_lu!(sp::Subproblem)
    M = sp.M_min
    M === nothing && return nothing
    cached = sp.runtime.mass_solver
    cached !== nothing && return cached

    solver_type = _subproblem_solver_type(sp.solver.base.matsolver)
    solver_kwargs = _subproblem_solver_kwargs(sp.solver.base.matsolver)
    try
        mass_solver = MatSolvers.solver_instance(solver_type, M; solver_kwargs...)
        sp.runtime.mass_solver = mass_solver
        return mass_solver
    catch err
        if _gpu_subproblem_execution(sp)
            # No pinning here: a tau/BC mass matrix has empty algebraic rows, so
            # its right-hand side is inconsistent by construction and the pinned
            # solution would differ from the CPU's least-squares one.
            error("GPU mass-matrix factorization failed for group=$(sp.group); " *
                  "CPU sparse fallback is disabled. Original error: " *
                  "$(sprint(showerror, err))")
        end
        if solver_type != MatSolvers.SPQRSolver
            try
                mass_solver = MatSolvers.solver_instance(MatSolvers.SPQRSolver, M)
                sp.runtime.mass_solver = mass_solver
                return mass_solver
            catch qr_err
                @debug "step_subproblem_rk!: sparse QR mass-solver fallback also failed for group=$(sp.group)" exception=qr_err
            end
        end
        @debug "step_subproblem_rk!: mass solver build failed for group=$(sp.group)" exception=(err, catch_backtrace())
        return nothing
    end
end

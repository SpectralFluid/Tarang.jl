# ---------------------------------------------------------------------------
# Subproblem containers
# ---------------------------------------------------------------------------

"""
    Subproblem

Object representing one coupled subsystem of a problem.
Following subsystems:234-296.

Subproblems are identified by their group multi-index, which identifies
the corresponding group of each separable dimension of the problem.
"""
const _SubproblemRKBufferKey = Tuple{Symbol, Int}
const _SubproblemVector = Union{AbstractVector{ComplexF64}, AbstractVector{ComplexF32}}

# Existing matrix solvers use double precision unless the backend selects another type.
_subproblem_eltype(::AbstractArchitecture) = ComplexF64

"""Fixed equation-space geometry; forcing expressions are read live by index."""
struct _SubproblemAlgebraicBlock
    equation::Int
    offset::Int
    size::Int
    bulk::Bool
end

struct _BVPFactorization
    matrix::SparseMatrixCSC
    snapshot::SparseMatrixCSC
    choice::Any
    factor::Any
end

mutable struct SubproblemRuntimeCache
    M_backend::Any
    L_backend::Any
    pre_right_pinv_backend::Any
    pre_right_backend::Any
    pre_left_backend::Any
    bc_rows_device::Union{Nothing, AbstractVector{Int}}
    pre_right_pinv_indices::Union{Nothing, Vector{Int}}
    pre_left_indices::Union{Nothing, Vector{Int}}
    compress_variable_space::Union{Nothing, _SubproblemVector}
    expand_variable_space::Union{Nothing, _SubproblemVector}
    compress_equation_space::Union{Nothing, _SubproblemVector}
    gather_inputs_raw::Union{Nothing, _SubproblemVector}
    scatter_inputs_expanded::Union{Nothing, _SubproblemVector}
    gather_outputs_raw::Union{Nothing, _SubproblemVector}
    gather_eqn_F_raw::Union{Nothing, _SubproblemVector}
    gather_alg_F_raw::Union{Nothing, _SubproblemVector}
    gather_alg_F_raw_cpu::Union{Nothing, Vector{ComplexF32}, Vector{ComplexF64}}
    # The exact destination vector the last `gather_alg_F!` filled. Static-BC
    # steppers skip the (host rebuild + H2D upload) re-gather when their cached
    # stage vector is IDENTICALLY this object — identity, not a flag, so a
    # reallocated/retyped buffer can never be mistaken for a gathered one
    # (a stale flag would silently serve zeros as BC values).
    alg_F_gathered_into::Any
    # Lazily-computed: `true` iff every algebraic (BC) F expression of this
    # subproblem is provably IMMUTABLE (Number / ConstantOperator / compound
    # tree of those). A ScalarField parameter or ArrayOperator leaf reads its
    # CURRENT data at each gather — users ramp those mid-run — so such BCs
    # must re-gather every step even though they are not time-dependent.
    alg_F_static::Union{Nothing, Bool}
    eqn_sizes::Union{Nothing, Vector{Int}}
    eqn_raw_size::Int
    eqn_targets::Union{Nothing, Vector{Vector{Int}}}
    algebraic_blocks::Union{Nothing, Vector{_SubproblemAlgebraicBlock}}
    cheb_basis::Union{Nothing, JacobiBasis}
    cheb_basis_cached::Bool
    # Geometry is fixed for this compiled subproblem. Dynamic BC values are
    # deliberately kept in the separately refreshed problem-level FFT cache.
    bc_fourier_sizes::Union{Nothing, Tuple{Vararg{Int}}}
    bc_fourier_indices::Union{Nothing, Tuple{Vararg{Int}}}
    bc_fourier_group::Union{Nothing, Tuple}
    mass_solver::Any
    bvp_solver::Union{Nothing, _BVPFactorization}
    lhs_dirty::Dict{Float64, Bool}
    rk_buffers::Dict{_SubproblemRKBufferKey, _SubproblemVector}
    # Per-(subproblem,field) memo of the per-mode DOF count and coeff-select index.
    # Both depend only on the field's bases + this subproblem's mode group + the
    # (step-invariant) coeff layout, so they are recomputed identically every step —
    # cache them keyed by objectid(field). Bounded by `_SP_MEMO_CAP` to absorb the
    # objectid churn of transient RHS fields on the interpreted path.
    field_size_cache::Dict{UInt, Int}
    coeff_index_cache::Dict{UInt, Any}
    # CONCRETELY-TYPED companion to `coeff_index_cache`. The index it stores is a
    # `Vector{Any}`-turned-`Tuple` (it has to be: it mixes `Int` mode indices with `Colon`),
    # so it infers as `Any` and every `view(cd, idxt...)` splat off it dynamic-dispatches and
    # allocates a SubArray wrapper — per field, per subproblem, per gather AND scatter, per
    # stage. In 3D the local subproblem count is Nx·Ny/nprocs, so that is thousands of calls.
    #
    # But every one of those selections is a single STRIDED RUN through `cd`: pick one mode on
    # each Fourier axis and keep the coupled axis whole. `(start, step, len)` describes it
    # exactly, is fully concrete, and needs no views at all.
    strided_index_cache::Dict{UInt, Union{Nothing, Tuple{Int, Int, Int}}}
    # Per-(subproblem, field) home for DOFs whose field storage cannot hold them:
    # 0-D tau fields carry a length-0 sentinel, so a per-mode scatter has nowhere
    # to write their solved values and the next gather would silently zero-fill —
    # dropping every lift(tau) term from any history rebuilt by scatter→re-gather
    # (the per-mode IMEX LX stage history). Keyed by objectid(field); only state
    # fields that are actually scattered into ever get an entry.
    zero_dim_stash::Dict{UInt, _SubproblemVector}
    bulk_constraint_rhs::Union{Nothing, _SubproblemVector}
end

SubproblemRuntimeCache() = SubproblemRuntimeCache(
    nothing, nothing, nothing, nothing, nothing,
    nothing, nothing, nothing,
    nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing,
    nothing, nothing,
    nothing, 0, nothing,
    nothing, nothing, false,
    nothing, nothing, nothing,
    nothing, nothing,
    Dict{Float64, Bool}(),
    Dict{_SubproblemRKBufferKey, _SubproblemVector}(),
    Dict{UInt, Int}(),
    Dict{UInt, Any}(),
    Dict{UInt, Union{Nothing, Tuple{Int, Int, Int}}}(),
    Dict{UInt, _SubproblemVector}(), nothing,
)

# Cap for the per-field memo Dicts (field_size_cache / coeff_index_cache) so a long
# interpreted-RHS run whose transient fields churn objectids can't grow them without
# bound. The real working set (state + variable fields) is a handful of entries.
const _SP_MEMO_CAP = 256

mutable struct Subproblem
    solver::Any
    problem::Problem
    subsystems::Tuple{Vararg{Subsystem}}
    group::Tuple
    dist::Any
    domain::Any
    dtype::DataType
    group_dict::Dict{String, Any}

    # Ranges
    variable_range::UnitRange{Int}
    equation_range::UnitRange{Int}

    # Minimal matrices built by `build_matrices!` (`"M"`, `"L"`, ...).
    # Runtime scratch state lives in `runtime`, not here.
    matrices::Dict{String, Any}

    # Preconditioners (following subsystems:560-563)
    pre_left::Union{Nothing, SparseMatrixCSC}
    pre_left_pinv::Union{Nothing, SparseMatrixCSC}
    pre_right::Union{Nothing, SparseMatrixCSC}
    pre_right_pinv::Union{Nothing, SparseMatrixCSC}

    # Minimal matrices for fast operations
    L_min::Union{Nothing, SparseMatrixCSC}
    M_min::Union{Nothing, SparseMatrixCSC}

    # Expanded matrices for IMEX recombination
    L_exp::Union{Nothing, SparseMatrixCSC}
    M_exp::Union{Nothing, SparseMatrixCSC}
    LHS::Union{Nothing, SparseMatrixCSC}

    # Update rank for Woodbury formula
    update_rank::Int

    # Input/output buffers
    _input_buffer::Union{Nothing, Matrix{ComplexF64}}
    _output_buffer::Union{Nothing, Matrix{ComplexF64}}

    # Runtime scratch state for gather/scatter and stepping helpers.
    runtime::SubproblemRuntimeCache

    # Per-(a_ii) LHS factorizations for IMEX RK.
    #
    # Keyed by the implicit diagonal coefficient `a_ii` so that ESDIRK
    # methods (RK222, RK443) — where every implicit stage shares the
    # same γ on the diagonal — cache and reuse a SINGLE factorization
    # across all stages. Previously this was a Vector{Any} indexed by
    # stage, which rebuilt the same LHS matrix N times per step for
    # N-stage ESDIRK methods.
    #
    # The key is `Float64` (the `a_ii` value). For RK222 there's only
    # one key (γ); for RK443 also one key (γ for stages 2-4; stage 1
    # has a_ii = 0 which hits the mass-only path and isn't cached
    # here). For non-ESDIRK DIRKs with different a_ii per stage, each
    # distinct a_ii gets its own cache entry.
    LHS_solvers::Dict{Float64, Any}

    # Woodbury block decomposition: bulk vs BC row/col indices (post-filtering,
    # into L_min/M_min). Used for efficient block-LU solving.
    bulk_rows::Vector{Int}
    bc_rows::Vector{Int}
    bulk_cols::Vector{Int}
    bc_cols::Vector{Int}
    # Equation rows overridden by the algebraic RHS of an implicit stage.
    constraint_rows::Vector{Int}
end

function combined_range(ranges)
    starts = Int[]
    ends = Int[]
    for range in ranges
        if isempty(range)
            continue
        end
        push!(starts, first(range))
        push!(ends, last(range))
    end
    if isempty(starts)
        return 1:0
    else
        return minimum(starts):maximum(ends)
    end
end

function Subproblem(solver, subsystems::Tuple{Vararg{Subsystem}}, group::Tuple=SUBSYSTEM_GROUP)
    problem = solver.problem

    # Compute ranges
    scalar_ranges = [collect(values(ss.scalar_ranges)) for ss in subsystems]
    eq_ranges = [collect(values(ss.equation_ranges)) for ss in subsystems]
    flat_scalar = reduce(vcat, scalar_ranges; init=UnitRange{Int}[])
    flat_eq = reduce(vcat, eq_ranges; init=UnitRange{Int}[])
    var_range = combined_range(flat_scalar)
    eq_range = combined_range(flat_eq)

    # Get distributor and domain
    dist = length(subsystems) > 0 ? subsystems[1].dist : infer_problem_dist(problem)
    domain = problem.domain === nothing ? _full_variable_domain(problem.variables) : problem.domain
    dtype = infer_problem_dtype(problem)
    if group === SUBSYSTEM_GROUP || (length(group) == 1 && group[1] === :global)
        group = length(subsystems) > 0 ? subsystems[1].group : ntuple(_ -> nothing, dist.dim)
    end

    # Cross-reference subsystems to this subproblem
    for subsystem in subsystems
        subsystem.subproblem[] = nothing  # Will be set after construction
    end

    # Build group dictionary (following subsystems:257-261)
    group_dict = Dict{String, Any}()
    for (axis, ax_group) in enumerate(group)
        if ax_group !== nothing && hasfield(typeof(dist), :coords)
            if axis <= length(dist.coords)
                coord_name = dist.coords[axis].name
                group_dict["n" * coord_name] = ax_group
            end
        end
    end

    sp = Subproblem(
        solver, problem, subsystems, group, dist, domain, dtype, group_dict,
        var_range, eq_range,
        Dict{String, Any}(),
        nothing, nothing, nothing, nothing,  # Preconditioners
        nothing, nothing,  # Minimal matrices
        nothing, nothing, nothing,  # Expanded matrices
        0,  # update_rank
        nothing, nothing,  # Buffers
        SubproblemRuntimeCache(),
        Dict{Float64, Any}(),  # LHS_solvers (keyed by a_ii for ESDIRK reuse)
        Int[], Int[], Int[], Int[], Int[]  # geometric partition and constraint rows
    )

    # Set back-reference
    for subsystem in subsystems
        subsystem.subproblem[] = sp
    end

    return sp
end

# Subproblem accessor methods (delegating to first subsystem)
coeff_slices(sp::Subproblem, domain) = coeff_slices(sp.subsystems[1], domain)
coeff_shape(sp::Subproblem, domain) = coeff_shape(sp.subsystems[1], domain)
coeff_size(sp::Subproblem, domain) = coeff_size(sp.subsystems[1], domain)
field_slices(sp::Subproblem, field) = field_slices(sp.subsystems[1], field)
field_shape(sp::Subproblem, field) = field_shape(sp.subsystems[1], field)
field_size(sp::Subproblem, field) = field_size(sp.subsystems[1], field)

# ---------------------------------------------------------------------------
# Per-subproblem field sizing
# ---------------------------------------------------------------------------

"""
    _basis_coeff_size(basis::Basis) -> Int

Return the number of coefficient-space modes for a single basis.
RealFourier uses N/2+1 (rfft convention); all others use basis.meta.size.
"""
function _basis_coeff_size(basis::Basis)
    if isa(basis, RealFourier)
        return div(basis.meta.size, 2) + 1
    else
        return basis.meta.size
    end
end

"""
    _group_axis(sp::Subproblem, basis) -> Union{Int, Nothing}

Index into `sp.group` for the axis `basis` spans, matched by coordinate name.
`nothing` when the coordinate is not one of this subproblem's grouped axes, in
which case the caller treats the dimension as coupled.
"""
function _group_axis(sp::Subproblem, basis)
    label = basis.meta.element_label
    for (axis, coord) in enumerate(coords(sp.dist.coordsys))
        axis > length(sp.group) && break
        coord.name == label && return axis
    end
    return nothing
end

"""
    subproblem_field_size(sp::Subproblem, field::ScalarField) -> Int

Return the number of DOFs that `field` contributes to this subproblem's
local matrix system.

For each basis dimension of the field:
- If the group entry for that basis's COORDINATE is an `Int` (separable /
  single Fourier mode), that dimension contributes **1** DOF.
- If it is `nothing` (coupled), that dimension contributes the full basis
  coefficient size.

The group entry is found by coordinate, not by the field's own basis position.
A tau field carries only the TANGENTIAL bases, so its basis 1 is the domain's
axis 1 only when the tangential axis happens to come first; matching positionally
counted a `(xb,)` tau as the full coefficient length whenever the Chebyshev axis
was not last, and the lift's Nz x 1 column then failed to multiply it.

Fields with no bases (0-D taus) return 1.
"""
function subproblem_field_size(sp::Subproblem, field::ScalarField)
    cache = sp.runtime.field_size_cache
    key = objectid(field)
    hit = get(cache, key, -1)
    hit >= 0 && return hit

    bases = field.bases
    group = sp.group
    coefficient_sizes = field.domain === nothing ?
                        ntuple(i -> bases[i] === nothing ? 1 : bases[i].meta.size,
                               length(bases)) :
                        coefficient_shape(field.domain, field.dtype)
    # 0-D tau fields (no bases) contribute 1 DOF.
    dofs = 1
    if !isempty(bases)
        for (i, basis) in enumerate(bases)
            basis === nothing && continue                 # no basis in this dim
            axis = _group_axis(sp, basis)
            if axis !== nothing && group[axis] isa Int
                dofs *= 1                                  # separable Fourier mode ⇒ 1 DOF
            else
                dofs *= coefficient_sizes[i]               # coupled axis ⇒ full coeff size
            end
        end
    end

    length(cache) >= _SP_MEMO_CAP && empty!(cache)
    cache[key] = dofs
    return dofs
end

"""
    subproblem_field_size(sp::Subproblem, field::VectorField) -> Int

Sum of per-component subproblem sizes (n_components * scalar size when all
components share the same bases).
"""
subproblem_field_size(sp::Subproblem, field::VectorField) =
    sum(subproblem_field_size(sp, comp) for comp in field.components)

"""
    subproblem_field_size(sp::Subproblem, field::TensorField) -> Int

Sum of per-component subproblem sizes over all tensor entries.
"""
subproblem_field_size(sp::Subproblem, field::TensorField) =
    sum(subproblem_field_size(sp, comp) for comp in vec(field.components))

# ---------------------------------------------------------------------------
# Per-subproblem equation sizing (using per-mode field sizes)
# ---------------------------------------------------------------------------

"""Get the coupled Jacobi basis, whose identity is fixed for this compiled subproblem."""
function _subproblem_cheb_basis_from_sp(sp::Subproblem)
    sp.runtime.cheb_basis_cached && return sp.runtime.cheb_basis
    basis = _find_subproblem_cheb_basis(sp.problem.variables)
    sp.runtime.cheb_basis = basis
    sp.runtime.cheb_basis_cached = true
    return basis
end

function _find_subproblem_cheb_basis(variables::AbstractVector)
    for var in variables
        for comp in scalar_components(var)
            for basis in comp.bases
                if basis !== nothing && isa(basis, JacobiBasis)
                    return basis
                end
            end
        end
    end
    return nothing
end

"""Get coordinate system from an expression tree (traverses Future args too)."""
function _get_expr_coordsys(expr)
    hasfield(typeof(expr), :coordsys) && return expr.coordsys
    if hasfield(typeof(expr), :operand)
        cs = _get_expr_coordsys(expr.operand)
        cs !== nothing && return cs
    end
    # Future types (Add, Subtract, etc.) have args via future_args
    if isa(expr, Future)
        for arg in future_args(expr)
            cs = _get_expr_coordsys(arg)
            cs !== nothing && return cs
        end
    end
    if hasfield(typeof(expr), :left)
        cs = _get_expr_coordsys(expr.left)
        cs !== nothing && return cs
    end
    hasfield(typeof(expr), :right) && return _get_expr_coordsys(expr.right)
    return nothing
end

"""
    _expression_subproblem_dofs(sp, expr) -> Int

Compute the per-subproblem output DOFs of an expression by walking the tree.
Each operator type transforms the dimensionality:
- Interpolate/Integrate: removes the Chebyshev dimension (÷ Nz)
- Gradient: adds a vector dimension (× ndim)
- Divergence: removes a vector dimension (÷ ndim)
- Trace: removes two tensor dimensions (÷ ndim²)
- TimeDerivative, Laplacian, Lift, Negate: unchanged
- Add, Subtract, Multiply: max of children
"""
function _expression_subproblem_dofs(sp::Subproblem, expr)
    isa(expr, ScalarField) && return subproblem_field_size(sp, expr)
    isa(expr, VectorField) && return subproblem_field_size(sp, expr)
    isa(expr, TensorField) && return subproblem_field_size(sp, expr)

    if expr isa Component
        inner = _expression_subproblem_dofs(sp, expr.operand)
        return length(_component_output_range(expr, inner))
    end
    if isa(expr, Interpolate)
        inner = _expression_subproblem_dofs(sp, expr.operand)
        cheb = _subproblem_cheb_basis_from_sp(sp)
        cheb !== nothing && return max(1, div(inner, cheb.meta.size))
        return 1
    end
    if isa(expr, Integrate)
        inner = _expression_subproblem_dofs(sp, expr.operand)
        cheb = _subproblem_cheb_basis_from_sp(sp)
        cheb !== nothing && return max(1, div(inner, cheb.meta.size))
        return 1
    end
    if isa(expr, Gradient)
        return _expression_subproblem_dofs(sp, expr.operand) * expr.coordsys.dim
    end
    if isa(expr, Divergence)
        inner = _expression_subproblem_dofs(sp, expr.operand)
        cs = _get_expr_coordsys(expr)
        return cs !== nothing ? max(1, div(inner, cs.dim)) : inner
    end
    if isa(expr, Trace)
        inner = _expression_subproblem_dofs(sp, expr.operand)
        cs = _get_expr_coordsys(expr)
        return cs !== nothing ? max(1, div(inner, cs.dim^2)) : inner
    end
    # Future hierarchy types (Add, Subtract, Multiply, Negate)
    # These have args accessed via future_args(f), not left/right fields.
    if isa(expr, Future)
        args = future_args(expr)
        if isempty(args)
            return 0
        end
        return maximum(_expression_subproblem_dofs(sp, a) for a in args)
    end
    # Single-operand operators: same size as operand
    if hasfield(typeof(expr), :operand)
        return _expression_subproblem_dofs(sp, expr.operand)
    end
    # Binary operators: max of children
    if hasfield(typeof(expr), :left) && hasfield(typeof(expr), :right)
        return max(_expression_subproblem_dofs(sp, expr.left),
                   _expression_subproblem_dofs(sp, expr.right))
    end
    # Constants, ZeroOperator, numbers
    return 0
end

"""
    _subproblem_eqn_size(sp::Subproblem, eq_data::Dict) -> Int

Compute per-subproblem output DOFs for an equation from its expression tree.
Tries lhs first, then L, then M expressions.
"""
function _subproblem_eqn_size(sp::Subproblem, eq_data::AbstractDict)
    for key in ("lhs", "L", "M")
        expr = get(eq_data, key, nothing)
        if expr !== nothing
            sz = _expression_subproblem_dofs(sp, expr)
            sz > 0 && return sz
        end
    end
    return 0
end

function _subproblem_eqn_sizes(sp::Subproblem)
    cached = sp.runtime.eqn_sizes
    cached !== nothing && return cached

    eqns = sp.problem.equation_data
    eqn_sizes = Int[_subproblem_eqn_size(sp, eq) for eq in eqns]
    sp.runtime.eqn_sizes = eqn_sizes
    sp.runtime.eqn_raw_size = sum(eqn_sizes; init=0)
    return eqn_sizes
end

function _subproblem_raw_eqn_size(sp::Subproblem)
    sp.runtime.eqn_sizes !== nothing && return sp.runtime.eqn_raw_size
    _subproblem_eqn_sizes(sp)
    return sp.runtime.eqn_raw_size
end

function _subproblem_eqn_targets(sp::Subproblem, state_fields::Vector)
    cached = sp.runtime.eqn_targets
    cached !== nothing && return cached

    problem = sp.problem
    eqns = problem.equation_data
    targets = Vector{Vector{Int}}(undef, length(eqns))
    for (eq_idx, eq_data) in enumerate(eqns)
        M_expr = get(eq_data, "M", nothing)
        targets[eq_idx] = if M_expr !== nothing && !_is_zero_m_term(M_expr)
            _find_time_derivative_targets(M_expr, state_fields, problem.variables)
        else
            Int[]
        end
    end
    sp.runtime.eqn_targets = targets
    return targets
end

# ---------------------------------------------------------------------------

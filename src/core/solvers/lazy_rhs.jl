# ═════════════════════════════════════════════════════════════════════════════
# Lazy RHS runtime.
# ═════════════════════════════════════════════════════════════════════════════
#
# This file is an optimization layer for `evaluate_rhs`, not a separate solver
# architecture. It tries to translate each equation RHS into a typed
# `LazyFuture` tree once, then reuses that compiled tree on every stage.
#
# If translation succeeds, Julia specializes the `evaluate_lazy!` call chain
# and removes most dynamic dispatch from RHS evaluation. If translation fails
# for any operator, runtime falls back to the interpreted
# `evaluate_solver_expression` path and correctness is preserved.
#
# Workspace design: a pool of scratch `ScalarField`s reused while walking the
# expression tree. Binary operators borrow scratch fields for their children,
# then combine them into the caller-provided output field.

# ── Abstract type hierarchy ──────────────────────────────────────────────────

"""Abstract lazy future — a deferred operation that produces a field value."""
abstract type LazyFuture end

# ── Leaf types ───────────────────────────────────────────────────────────────

"""Reference to a state field by index in solver.state."""
struct LazyStateField <: LazyFuture
    idx::Int
end

"""Reference to a parameter / non-state field."""
struct LazyParamField{F} <: LazyFuture
    field::F
end

"""Scalar numeric constant."""
struct LazyConst <: LazyFuture
    value::Float64
end

struct LazyGridSample{F<:LazyFuture,I<:Tuple} <: LazyFuture
    source::F
    indices::I
end

# ── Arithmetic combinators ───────────────────────────────────────────────────

struct LazyAdd{L<:LazyFuture, R<:LazyFuture} <: LazyFuture
    left::L
    right::R
end

struct LazySub{L<:LazyFuture, R<:LazyFuture} <: LazyFuture
    left::L
    right::R
end

struct LazyMul{L<:LazyFuture, R<:LazyFuture} <: LazyFuture
    left::L
    right::R
end

struct LazyNegate{T<:LazyFuture} <: LazyFuture
    operand::T
end

struct LazyScale{T<:LazyFuture} <: LazyFuture
    operand::T
    coeff::Float64
end

"""Pointwise field/field division (grid space, undealiased) — mirrors
`divide_operands(::ScalarField, ::ScalarField)`. Field/scalar division is folded
into `LazyScale` at translation time."""
struct LazyDiv{L<:LazyFuture, R<:LazyFuture} <: LazyFuture
    left::L
    right::R
end

"""Pointwise field power with a constant real exponent (grid space, undealiased)
— mirrors `power_operands(::ScalarField, ::Real)`."""
struct LazyPow{T<:LazyFuture} <: LazyFuture
    operand::T
    exponent::Float64
end

"""Pointwise unary grid function (sin, exp, tanh, …) — mirrors
`UnaryGridFunction`. `func` is applied elementwise on grid data."""
struct LazyUnaryFunc{T<:LazyFuture, F} <: LazyFuture
    operand::T
    func::F
end

# ── Differentiation ──────────────────────────────────────────────────────────

struct LazyDiff{T<:LazyFuture} <: LazyFuture
    operand::T
    coord::Coordinate
    order::Int
    axis::Int   # basis axis resolved at translation time (0 = resolve at runtime)
end

"""A SUM of derivatives of ONE shared operand — `Σᵢ ∂^{oᵢ}u/∂xᵢ^{oᵢ}` (i.e. `lap`).

Each `LazyDiff` node costs a full grid→coeff→grid round-trip (two spectral transforms, and
under MPI each is an all-to-all). Measured: every extra ∂ node adds exactly 6 transforms per
RK222 step. Expanding `lap` into a chain of `LazyAdd(LazyDiff, LazyDiff, …)` therefore pays
that round-trip PER AXIS, and re-evaluates the shared operand subtree per axis on top.

This node evaluates the operand ONCE, does ONE forward transform, applies every axis's
multiplier inside that single `:c` visit, and does ONE backward transform — 2 transforms
regardless of dimension."""
struct LazyMultiDiff{T<:LazyFuture} <: LazyFuture
    operand::T
    orders::Vector{Int}
    axes::Vector{Int}
end

"""Fourier-space `(-Δ)^α` applied to one scalar-field expression."""
struct LazyFractionalLaplacian{T<:LazyFuture} <: LazyFuture
    operand::T
    alpha::Float64
end

# ── Workspace ────────────────────────────────────────────────────────────────

"""
    LazyWorkspace

Pool of pre-allocated ScalarField objects used as scratch buffers during
evaluation. Each `evaluate!` borrows fields from the pool (round-robin) and
returns them via `ws.next_idx` rewinding between sibling calls.
"""
mutable struct LazyWorkspace{F<:ScalarField}
    fields::Vector{F}
    next_idx::Int     # index of next free field (grows as needed)
    template::Union{Nothing, F}
    # Coefficients of a STATE field, shared by every ∂ node that differentiates it within one
    # RHS evaluation. Every advection term is several derivatives of ONE operand
    # (`u*∂x(u) + v*∂y(u) + w*∂z(u)`), and each ∂ node used to forward-transform that operand
    # again — N nodes paid N forward transforms for the same coefficients.
    # `diff_cache` holds the buffers (persistent, reused across steps); `diff_cache_valid` says
    # which are populated for the CURRENT evaluation and is cleared between them.
    diff_cache::Dict{Int, F}
    diff_cache_valid::Set{Int}
    operand_epoch::UInt
    operand_cache_active::Bool
end

LazyWorkspace{F}() where {F<:ScalarField} =
    LazyWorkspace{F}(F[], 1, nothing, Dict{Int, F}(), Set{Int}(), UInt(0), false)
LazyWorkspace() = LazyWorkspace{ScalarField}()

"""Drop the shared-operand coefficient cache. The state changes between RHS evaluations, so
anything cached from the previous one is stale."""
@inline _reset_diff_cache!(ws::LazyWorkspace) = (empty!(ws.diff_cache_valid); nothing)

"""Get a scratch ScalarField from the pool, allocating if needed."""
function _borrow_scratch!(ws::LazyWorkspace{F}) where {F<:ScalarField}
    if ws.next_idx > length(ws.fields)
        # Allocate a new scratch field matching the template
        template = ws.template
        if template === nothing
            throw(ArgumentError("LazyWorkspace has no template — cannot allocate scratch"))
        end
        new_field = _new_workspace_field(template, "_lazy_scratch_$(ws.next_idx)")
        push!(ws.fields, new_field)
    end
    field = ws.fields[ws.next_idx]
    ws.next_idx += 1
    return field
end

"""Save/restore workspace position around a subtree evaluation."""
@inline function _with_scratch_scope(f, ws::LazyWorkspace)
    saved = ws.next_idx
    try
        return f()
    finally
        ws.next_idx = saved
    end
end

# A complex equation can contain an entirely real factor. Its even Nyquist
# mode must be interpolated as a cosine, including inside compound factors.
# Leaf factors can use the source field directly. Compound factors reuse a
# real workspace so their derivatives and nested products also use real modes.
struct LazyRealFactor{E<:LazyFuture,W} <: LazyFuture
    operand::E
    workspace::W
end

_lazy_source(e::LazyStateField, state) = state[e.idx]
_lazy_source(e::LazyParamField, state) = e.field

_lazy_factor_is_real(e::Union{LazyConst,LazyRealFactor}, state) = true
_lazy_factor_is_real(e::LazyGridSample, state) = _lazy_factor_is_real(e.source, state)
function _lazy_factor_is_real(e::Union{LazyStateField,LazyParamField}, state)
    f = _lazy_source(e, state)
    return f isa ScalarField && f.dtype <: Real
end
_lazy_factor_is_real(e::Union{LazyAdd,LazySub,LazyMul,LazyDiv}, state) =
    _lazy_factor_is_real(e.left, state) && _lazy_factor_is_real(e.right, state)
_lazy_factor_is_real(e::Union{LazyNegate,LazyScale,LazyPow,LazyUnaryFunc,LazyDiff,LazyMultiDiff,LazyFractionalLaplacian}, state) =
    _lazy_factor_is_real(e.operand, state)

function _lazy_product_factor(expr, state, target)
    _lazy_factor_is_real(expr, state) || return expr
    if expr isa Union{LazyStateField,LazyParamField}
        src = _lazy_source(expr, state)
        if src.dist === target.dist && src.bases == target.bases && src.scales == target.scales
            return LazyRealFactor(expr, nothing)
        end
    end
    field = _allocate_field_arithmetic_result(target, real(target.dtype))
    workspace = LazyWorkspace{typeof(field)}()
    workspace.template = field
    return LazyRealFactor(expr, workspace)
end

function _lazy_product(left, right, state, target)
    if target === nothing || target.dtype <: Real
        return LazyMul(left, right)
    end
    a = _lazy_product_factor(left, state, target)
    b = left === right ? a : _lazy_product_factor(right, state, target)
    return LazyMul(a, b)
end

# ── Translation from existing expression trees ──────────────────────────────

"""
    translate_to_lazy(expr, state; target=nothing) -> LazyFuture or nothing

Recursively translate an existing operator expression tree into a LazyFuture.
Returns `nothing` if any sub-expression contains an unsupported operator type.

`target` is the per-component target field (e.g. `u_x` for the u_x equation).
When set, VectorField references are resolved to the matching component —
this handles vector advection `u⋅∇(u)` which expands to `Differentiate(u, x)`
with a VectorField operand.
"""
function translate_to_lazy(expr, state; target=nothing)
    # Leaf: state field
    if isa(expr, ScalarField)
        idx = _lazy_find_state_index(expr, state)
        if idx !== nothing
            return LazyStateField(idx)
        end
        return LazyParamField(expr)
    end

    # VectorField → resolve to matching component when a target is given
    if isa(expr, VectorField)
        if target !== nothing
            comp = _vector_component_for_target(expr, target)
            if comp !== nothing
                return translate_to_lazy(comp, state; target=target)
            end
        end
        return LazyParamField(expr)
    end

    # Leaf: numbers / constants
    if isa(expr, Number)
        # LazyConst/LazyScale store a real Float64; a complex coefficient (e.g. `2im`)
        # must NOT be silently truncated to its real part (that would zero an imaginary
        # term — `2im*u` would compile to `0.0*u`). Bail so the interpreted RHS path,
        # which carries complex coefficients correctly, takes over.
        imag(expr) != 0 && return nothing
        return LazyConst(Float64(real(expr)))
    end
    if isa(expr, ConstantOperator)
        imag(expr.value) != 0 && return nothing
        return LazyConst(Float64(real(expr.value)))
    end
    if isa(expr, ZeroOperator)
        return LazyConst(0.0)
    end
    if expr isa IndexOperator && expr.array isa ScalarField
        indices = map(i -> i isa ConstantOperator ? i.value : i, expr.indices)
        all(i -> i isa Real && isinteger(i), indices) || return nothing
        return LazyGridSample(translate_to_lazy(expr.array, state; target), map(Int, indices))
    end

    # Binary ops
    if isa(expr, AddOperator)
        l = translate_to_lazy(expr.left, state; target=target)
        r = translate_to_lazy(expr.right, state; target=target)
        (l === nothing || r === nothing) && return nothing
        return LazyAdd(l, r)
    end
    if isa(expr, SubtractOperator)
        l = translate_to_lazy(expr.left, state; target=target)
        r = translate_to_lazy(expr.right, state; target=target)
        (l === nothing || r === nothing) && return nothing
        return LazySub(l, r)
    end
    if isa(expr, MultiplyOperator)
        l = translate_to_lazy(expr.left, state; target=target)
        r = translate_to_lazy(expr.right, state; target=target)
        (l === nothing || r === nothing) && return nothing
        if isa(l, LazyConst)
            return LazyScale(r, l.value)
        elseif isa(r, LazyConst)
            return LazyScale(l, r.value)
        end
        return _lazy_product(l, r, state, target)
    end
    if isa(expr, DivideOperator)
        l = translate_to_lazy(expr.left, state; target=target)
        r = translate_to_lazy(expr.right, state; target=target)
        (l === nothing || r === nothing) && return nothing
        if isa(r, LazyConst)
            # field / constant → scale by reciprocal (mirrors divide_operands(::ScalarField, ::Number)).
            r.value == 0.0 && return nothing
            return LazyScale(l, 1.0 / r.value)
        end
        return LazyDiv(l, r)
    end
    if isa(expr, PowerOperator)
        # Only a constant real exponent is supported (mirrors power_operands(::ScalarField, ::Real)).
        r = translate_to_lazy(expr.right, state; target=target)
        (r === nothing || !isa(r, LazyConst)) && return nothing
        l = translate_to_lazy(expr.left, state; target=target)
        l === nothing && return nothing
        r.value == 2 && return _lazy_product(l, l, state, target)
        return LazyPow(l, r.value)
    end

    # Unary ops
    if isa(expr, NegateOperator)
        op = translate_to_lazy(expr.operand, state; target=target)
        op === nothing && return nothing
        return LazyNegate(op)
    end

    # Differentiation
    if isa(expr, Differentiate)
        op_expr = expr.operand
        # Resolve VectorField operand to target component
        if isa(op_expr, VectorField) && target !== nothing
            comp = _vector_component_for_target(op_expr, target)
            if comp !== nothing
                op_expr = comp
            end
        end
        op = translate_to_lazy(op_expr, state; target=target)
        op === nothing && return nothing
        axis = target !== nothing ? _resolve_diff_axis(expr.coord, target.bases) : 0
        if target !== nothing
            axis == 0 && return nothing
            basis = target.bases[axis]
            (basis !== nothing && _lazy_diff_axis_supported(target, basis)) || return nothing
        end
        return LazyDiff(op, expr.coord, expr.order, axis)
    end

    # Vector/tensor operators that reduce to a SCALAR field. Without these the whole
    # solver falls back to the interpreted RHS evaluator whenever an explicit term is
    # written with lap/div (see `build_lazy_rhs_plan!`). Each expands into the same
    # per-axis derivative sum the interpreted evaluator uses (evaluate_scalar_laplacian
    # / evaluate_divergence), so the compiled and interpreted paths agree by construction.
    #
    # `grad` and `curl` are vector-valued and have no scalar LazyFuture representation;
    # they are translated only inside `div(grad(·))`, and otherwise fall through to
    # `nothing` (interpreted fallback) rather than being silently mistranslated.
    if isa(expr, Laplacian)
        return _translate_laplacian_to_lazy(expr.operand, state, target)
    end

    if isa(expr, FractionalLaplacian)
        return _translate_fractional_laplacian_to_lazy(expr.operand, expr.α, state, target)
    end

    if isa(expr, Divergence)
        inner = expr.operand
        # div(grad(u)) == lap(u): the idiomatic spelling of a diffusion term.
        isa(inner, Gradient) && return _translate_laplacian_to_lazy(inner.operand, state, target)
        # div(a*u) conservative flux and div(a*grad(u)) variable-coefficient
        # diffusion: same product-rule expansion the interpreted evaluator uses,
        # so the compiled and interpreted paths agree by construction. Without
        # these the whole solver drops to the ~100×-slower interpreted evaluator
        # whenever such a term appears in an explicit RHS.
        prod = _translate_divergence_product_to_lazy(inner, state, target)
        prod !== nothing && return prod
        return _translate_divergence_to_lazy(inner, state, target)
    end

    # Pointwise unary grid function (sin, exp, tanh, …)
    if isa(expr, UnaryGridFunction)
        op = translate_to_lazy(expr.operand, state; target=target)
        op === nothing && return nothing
        return LazyUnaryFunc(op, expr.func)
    end

    # Future hierarchy
    if isa(expr, Future)
        return _translate_future_to_lazy(expr, state; target=target)
    end

    return nothing
end

"""Translate `(-Δ)^α` when every target axis is Fourier.

The interpreted fractional-Laplacian implementation has the same all-Fourier
requirement.  Keeping the operator as one lazy node also evaluates it with one
forward transform, one diagonal device broadcast, and one backward transform.
"""
function _translate_fractional_laplacian_to_lazy(operand, alpha, state, target)
    target === nothing && return nothing
    if isa(operand, VectorField)
        comp = _vector_component_for_target(operand, target)
        comp === nothing && return nothing
        operand = comp
    end
    isa(operand, ScalarField) || return nothing
    _lazy_bases_match(operand, target) || return nothing
    all(b -> isa(b, FourierBasis), target.bases) || return nothing
    op = translate_to_lazy(operand, state; target=target)
    op === nothing && return nothing
    return LazyFractionalLaplacian(op, Float64(alpha))
end

"""True when `_apply_lazy_diff!` can differentiate along `basis` CORRECTLY for `field`.

The lazy derivative is not a drop-in for the interpreted one on every basis, and where it
is not, the honest move is to decline the translation so the solver keeps its existing
(correct) interpreted fallback — NOT to compile and then fail:

  * DISTRIBUTED non-Fourier axis. The lazy derivative works in COEFFICIENT space, where the
    coupled axis is precisely the decomposed one (`pencil_fft_output`), so the global
    differentiation matrix does not conform to a rank's slab. The interpreted derivative
    works in GRID space, where the non-Fourier axis is LOCAL — so it is correct there and we
    must fall back to it. (Verified at np=2: interpreted err 1.3e-12; lazy is unserviceable.)
  * NON-CHEBYSHEV JACOBI — RESOLVED, no longer declined. `differentiation_matrix` returns the
    classical recurrence for UNNORMALIZED Pₙ while the transform stores ORTHONORMAL P̃ₙ = γₙPₙ
    coefficients, so applying it to a Legendre field's coefficients was silently wrong
    (measured: error 5.3 on an amplitude-11.8 answer, wrong sign). That mismatch is now
    bridged once, at `spectral_derivative_matrix` (operators.jl), which
    `_lazy_differentiation_matrix` uses — so the lazy path is correct here and compiles.
    Verified against the interpreted recurrence: ChebyshevT 5.7e-14, ChebyshevU 1.7e-13,
    Legendre 1.0e-12.

    The same mismatch was silently corrupting the IMPLICIT path, which had no decline to
    protect it: a Legendre LinearBoundaryValueProblem for `Δu = -2, u(0)=u(L)=0` returned max error 0.199 against
    an amplitude-0.248 answer while reporting success. It is now exact to 4.9e-16."""
function _lazy_diff_axis_supported(field::ScalarField, basis)
    isa(basis, FourierBasis) && return true
    isa(basis, JacobiBasis) || return false
    dist = field.dist
    return !(dist !== nothing && dist.size > 1)                          # distributed ⇒ decline
end

"""True when `operand` is differentiable into `target`'s buffer axis-for-axis.

The translators resolve axes against TARGET.bases, but `LazyParamField` copies an operand's
array on a size-only check — so an operand whose bases are in a different ORDER than the
target's (a directly-constructed VectorField does not get the coordsys canonicalization that
`Domain` applies) would be silently transposed rather than rejected."""
function _lazy_bases_match(operand::ScalarField, target::ScalarField)
    length(operand.bases) == length(target.bases) || return false
    for (ob, tb) in zip(operand.bases, target.bases)
        ob === tb || return false
    end
    return true
end

"""Expand `lap(u)` into `Σᵢ ∂²u/∂xᵢ²` over the target's bases.

Mirrors `evaluate_scalar_laplacian`, which sums `Differentiate(u, coord, 2)` over the
operand's bases with `coord = basis.meta.coordsys[basis.meta.element_label]`. A
VectorField operand is resolved to the component matching `target` (the vector
Laplacian is diagonal: `lap(u)ᵢ == lap(uᵢ)`). Returns `nothing` — i.e. leaves the
solver on its existing interpreted fallback — for anything it cannot map exactly."""
function _translate_laplacian_to_lazy(operand, state, target)
    target === nothing && return nothing
    if isa(operand, VectorField)
        comp = _vector_component_for_target(operand, target)
        comp === nothing && return nothing
        operand = comp
    end
    isa(operand, ScalarField) && !_lazy_bases_match(operand, target) && return nothing
    # Decline the WHOLE laplacian if any axis is one the lazy derivative cannot serve.
    for basis in target.bases
        basis === nothing && continue
        _lazy_diff_axis_supported(target, basis) || return nothing
    end
    op = translate_to_lazy(operand, state; target=target)
    op === nothing && return nothing

    axes = Int[]
    for (axis, basis) in enumerate(target.bases)
        basis === nothing && continue
        push!(axes, axis)
    end
    isempty(axes) && return nothing

    # One axis: a plain LazyDiff is already optimal (a fused node would add a copy for nothing).
    # Two or more: fuse, so the operand is evaluated once and the whole Laplacian costs a single
    # forward + backward transform instead of one round-trip PER AXIS.
    length(axes) == 1 && return LazyDiff(op, _coord_of_axis(target, axes[1]), 2, axes[1])
    return LazyMultiDiff(op, fill(2, length(axes)), axes)
end

"""The Coordinate owning `axis` of `field` (as `evaluate_scalar_laplacian` resolves it)."""
_coord_of_axis(field::ScalarField, axis::Int) =
    (b = field.bases[axis]; b.meta.coordsys[b.meta.element_label])

"""Expand `div(v)` into `Σᵢ ∂vᵢ/∂xᵢ`.

Mirrors `evaluate_divergence`: component `i` is differentiated along `coordsys.names[i]`.
Bails (`nothing`) unless every coordinate resolves to an axis of the target, so a
coordinate the target has no basis for falls back to the interpreted path instead of
silently contributing an undifferentiated component (`_apply_lazy_diff!` is a no-op at
`axis == 0`)."""
function _translate_divergence_to_lazy(operand, state, target)
    target === nothing && return nothing
    isa(operand, VectorField) || return nothing
    coordsys = operand.coordsys
    comps = operand.components
    length(comps) == length(coordsys.names) || return nothing
    acc = nothing
    for (i, coord_name) in enumerate(coordsys.names)
        coord = coordsys[coord_name]
        axis = _resolve_diff_axis(coord, target.bases)
        axis == 0 && return nothing
        basis = target.bases[axis]
        # Decline the axes the lazy derivative cannot serve correctly (distributed
        # non-Fourier, non-Chebyshev Jacobi) so the solver keeps the interpreted fallback.
        (basis !== nothing && _lazy_diff_axis_supported(target, basis)) || return nothing
        comp = comps[i]
        isa(comp, ScalarField) && !_lazy_bases_match(comp, target) && return nothing
        c = translate_to_lazy(comp, state; target=target)
        c === nothing && return nothing
        term = LazyDiff(c, coord, 1, axis)
        acc = acc === nothing ? term : LazyAdd(acc, term)
    end
    return acc
end

"""Split `a * X` into `(coefficient_expr, X)` where `X isa wanted`, for both the
parser's `MultiplyOperator` and the deferred `Multiply` future, in either factor
order. Returns `nothing` if the product is not a single `wanted` factor times a
scalar coefficient — mirrors `_divergence_flux_factors` in the interpreted path."""
function _lazy_coeff_times(inner, wanted::Type)
    if isa(inner, MultiplyOperator)
        l, r = inner.left, inner.right
        isa(r, wanted) && !isa(l, wanted) && return (l, r)
        isa(l, wanted) && !isa(r, wanted) && return (r, l)
        return nothing
    elseif isa(inner, Multiply)
        args = future_args(inner)
        pos = findall(a -> isa(a, wanted), args)
        length(pos) == 1 || return nothing
        k = only(pos)
        rest = [a for (i, a) in enumerate(args) if i != k]
        coeff = isempty(rest) ? 1 : (length(rest) == 1 ? only(rest) : Multiply(rest...))
        return (coeff, args[k])
    end
    return nothing
end

"""Translate a scalar coefficient for the divergence-of-product forms.

Returns `(lazy_coeff, is_constant)`, or `nothing` to decline (interpreted
fallback). Only a `Number`/`ConstantOperator` or a `ScalarField` whose bases
match `target` is accepted: differentiating the coefficient spectrally along a
target axis needs it on the same grid, and a more general coefficient expression
is left to the interpreted evaluator."""
function _lazy_divergence_coeff(coeff_expr, state, target)
    if isa(coeff_expr, Number) || isa(coeff_expr, ConstantOperator)
        a = translate_to_lazy(coeff_expr, state; target=target)
        a === nothing && return nothing
        return (a, true)
    elseif isa(coeff_expr, ScalarField)
        _lazy_bases_match(coeff_expr, target) || return nothing
        a = translate_to_lazy(coeff_expr, state; target=target)
        a === nothing && return nothing
        return (a, false)
    end
    return nothing
end

"""Translate `div(a*u)` (conservative flux) and `div(a*grad(u))` (variable-
coefficient diffusion) to a lazy scalar future, or `nothing` to fall back."""
function _translate_divergence_product_to_lazy(inner, state, target)
    target === nothing && return nothing

    # div(a*u): Σᵢ (a ∂ᵢuᵢ + uᵢ ∂ᵢa), coordinate i from the field's coordsys.
    flux = _lazy_coeff_times(inner, VectorField)
    if flux !== nothing
        coeff_expr, vf = flux
        coordsys = vf.coordsys
        comps = vf.components
        length(comps) == length(coordsys.names) || return nothing
        ca = _lazy_divergence_coeff(coeff_expr, state, target)
        ca === nothing && return nothing
        a, coeff_is_const = ca
        acc = nothing
        for (i, coord_name) in enumerate(coordsys.names)
            coord = coordsys[coord_name]
            axis = _resolve_diff_axis(coord, target.bases)
            axis == 0 && return nothing
            basis = target.bases[axis]
            (basis !== nothing && _lazy_diff_axis_supported(target, basis)) || return nothing
            comp = comps[i]
            isa(comp, ScalarField) && !_lazy_bases_match(comp, target) && return nothing
            ci = translate_to_lazy(comp, state; target=target)
            ci === nothing && return nothing
            term = _lazy_product(a, LazyDiff(ci, coord, 1, axis), state, target)                 # a ∂ᵢuᵢ
            if !coeff_is_const                                             # uᵢ ∂ᵢa (0 if a const)
                term = LazyAdd(term, _lazy_product(ci, LazyDiff(a, coord, 1, axis), state, target))
            end
            acc = acc === nothing ? term : LazyAdd(acc, term)
        end
        return acc
    end

    # div(a*grad(u)): Σₖ (a ∂ₖ²u + ∂ₖa ∂ₖu) over the target's own axes.
    diff = _lazy_coeff_times(inner, Gradient)
    if diff !== nothing
        coeff_expr, grad_op = diff
        u_operand = grad_op.operand
        isa(u_operand, VectorField) && (u_operand = _vector_component_for_target(u_operand, target))
        (u_operand isa ScalarField) || return nothing
        _lazy_bases_match(u_operand, target) || return nothing
        ca = _lazy_divergence_coeff(coeff_expr, state, target)
        ca === nothing && return nothing
        a, coeff_is_const = ca
        u = translate_to_lazy(u_operand, state; target=target)
        u === nothing && return nothing
        acc = nothing
        for (axis, basis) in enumerate(target.bases)
            basis === nothing && continue
            _lazy_diff_axis_supported(target, basis) || return nothing
            coord = _coord_of_axis(target, axis)
            term = _lazy_product(a, LazyDiff(u, coord, 2, axis), state, target)                 # a ∂ₖ²u
            if !coeff_is_const                                            # ∂ₖa ∂ₖu (0 if a const)
                term = LazyAdd(term, _lazy_product(LazyDiff(a, coord, 1, axis),
                                             LazyDiff(u, coord, 1, axis), state, target))
            end
            acc = acc === nothing ? term : LazyAdd(acc, term)
        end
        return acc
    end

    return nothing
end

"""Find the VectorField component matching `target` by identity or name."""
function _vector_component_for_target(vf::VectorField, target::ScalarField)
    for comp in vf.components
        if comp === target
            return comp
        end
        if hasfield(typeof(comp), :name) && comp.name == target.name
            return comp
        end
    end
    # Fall back to name-suffix matching (_x, _y, _z)
    target_name = String(target.name)
    for comp in vf.components
        cname = String(comp.name)
        if endswith(target_name, "_x") && endswith(cname, "_x")
            return comp
        elseif endswith(target_name, "_y") && endswith(cname, "_y")
            return comp
        elseif endswith(target_name, "_z") && endswith(cname, "_z")
            return comp
        end
    end
    return nothing
end

_lazy_find_state_index(field::ScalarField, state) = findfirst(s -> s === field, state)

function _translate_future_to_lazy(expr::Future, state; target=nothing)
    args = future_args(expr)
    isempty(args) && return LazyConst(0.0)

    if isa(expr, Add)
        result = translate_to_lazy(args[1], state; target=target)
        result === nothing && return nothing
        for a in args[2:end]
            rhs = translate_to_lazy(a, state; target=target)
            rhs === nothing && return nothing
            result = LazyAdd(result, rhs)
        end
        return result
    end

    if isa(expr, Subtract)
        length(args) < 2 && return nothing
        result = translate_to_lazy(args[1], state; target=target)
        result === nothing && return nothing
        for a in args[2:end]
            rhs = translate_to_lazy(a, state; target=target)
            rhs === nothing && return nothing
            result = LazySub(result, rhs)
        end
        return result
    end

    if isa(expr, Negate)
        length(args) < 1 && return nothing
        op = translate_to_lazy(args[1], state; target=target)
        op === nothing && return nothing
        return LazyNegate(op)
    end

    if isa(expr, Multiply)
        scalar_coeff = 1.0
        deps = Any[]
        for a in args
            if isa(a, Number)
                # A complex coefficient (e.g. `2im`) must NOT have its imaginary
                # part discarded — folding only the real part would silently zero
                # an imaginary term (`2im*u` → `0.0*u`). Bail so the interpreted
                # RHS, which carries complex coefficients correctly, takes over.
                imag(a) != 0 && return nothing
                scalar_coeff *= Float64(real(a))
            elseif isa(a, ConstantOperator)
                imag(a.value) != 0 && return nothing
                scalar_coeff *= Float64(real(a.value))
            else
                push!(deps, a)
            end
        end

        isempty(deps) && return LazyConst(scalar_coeff)

        result = translate_to_lazy(deps[1], state; target=target)
        result === nothing && return nothing
        for a in deps[2:end]
            rhs = translate_to_lazy(a, state; target=target)
            rhs === nothing && return nothing
            result = _lazy_product(result, rhs, state, target)
        end

        if scalar_coeff != 1.0
            result = LazyScale(result, scalar_coeff)
        end
        return result
    end

    return nothing
end

# ── Evaluation — writes into a ScalarField output ───────────────────────────

"""
    evaluate_lazy!(out::ScalarField, expr, state, ws::LazyWorkspace)

Compute `expr` and store the result in `out` (in grid layout).
Type-specialized via multiple dispatch; the JIT inlines the whole chain.
"""
@inline function evaluate_lazy!(out::ScalarField, expr::LazyStateField, state, ws::LazyWorkspace)
    src = state[expr.idx]
    src_data = get_local_data(grid_data!(src))
    out_data = get_local_data(grid_data!(out))
    if src_data !== nothing && out_data !== nothing
        size(src_data) == size(out_data) || throw(DimensionMismatch(
            "State field $(src.name) has grid size $(size(src_data)), expected $(size(out_data))"))
        copyto!(out_data, src_data)
    elseif out_data !== nothing
        fill!(out_data, zero(eltype(out_data)))
    end
    out.current_layout = :g
    return out
end

@inline function evaluate_lazy!(out::ScalarField, expr::LazyParamField, state, ws::LazyWorkspace)
    out_data = get_local_data(grid_data!(out))
    out_data === nothing && return out
    f = expr.field
    if !isa(f, ScalarField)
        error("LazyRHS: parameter of type $(typeof(f)) cannot be evaluated as a field term. " *
              "This used to be silently replaced by ZERO, dropping the term from the RHS.")
    end

    src_data = get_local_data(grid_data!(f))
    src_data === nothing && error("LazyRHS: parameter field `$(f.name)` has no grid data.")

    if size(src_data) == size(out_data)
        copyto!(out_data, src_data)
    elseif isempty(f.bases) || length(src_data) == 1
        # A 0-D / CONSTANT field — e.g. a component of `unit_vector_fields`, whose components are
        # 0-D fields holding a single 1.0 or 0.0. Broadcast its value across the target's grid.
        #
        # This branch used to fall into `fill!(out_data, 0)` because the shapes differ, so a term
        # like `dpdx*ex` on an explicit RHS was silently ZEROED: a pressure-gradient-driven flow
        # never got forced, the fluid stayed at rest, and `is_compiled` still reported `true`.
        if is_gpu_array(src_data) && is_gpu_array(out_data)
            # A singleton device view broadcasts across every output dimension
            # without a scalar download or host indexing of the parameter.
            out_data .= view(vec(src_data), 1:1)
        else
            @inbounds fill!(out_data, convert(eltype(out_data), first(src_data)))
        end
    else
        error("LazyRHS: parameter field `$(f.name)` has local grid size $(size(src_data)), which " *
              "does not match the target field's $(size(out_data)) and is not a 0-D constant. " *
              "Zeroing it (the old behavior) would silently drop the term from the RHS.")
    end
    out.current_layout = :g
    return out
end

@inline function evaluate_lazy!(out::ScalarField, expr::LazyConst, state, ws::LazyWorkspace)
    out_data = get_local_data(grid_data!(out))
    if out_data !== nothing
        fill!(out_data, eltype(out_data)(expr.value))
    end
    out.current_layout = :g
    return out
end

function evaluate_lazy!(out::ScalarField, expr::LazyGridSample, state, ws::LazyWorkspace)
    value = _field_grid_sample(_lazy_source(expr.source, state), expr.indices)
    fill!(get_local_data(grid_data!(out)), value)
    return out
end

@inline function evaluate_lazy!(out::ScalarField, expr::LazyAdd, state, ws::LazyWorkspace)
    _with_scratch_scope(ws) do
        a = _borrow_scratch!(ws)
        b = _borrow_scratch!(ws)
        evaluate_lazy!(a, expr.left, state, ws)
        evaluate_lazy!(b, expr.right, state, ws)
        _fused_binary!(out, a, b, +)
    end
    return out
end

@inline function evaluate_lazy!(out::ScalarField, expr::LazySub, state, ws::LazyWorkspace)
    _with_scratch_scope(ws) do
        a = _borrow_scratch!(ws)
        b = _borrow_scratch!(ws)
        evaluate_lazy!(a, expr.left, state, ws)
        evaluate_lazy!(b, expr.right, state, ws)
        _fused_binary!(out, a, b, -)
    end
    return out
end

_materialize_factor!(expr, state, ws) = evaluate_lazy!(_borrow_scratch!(ws), expr, state, ws)
function _materialize_factor!(expr::LazyRealFactor, state, ws)
    native = expr.workspace
    native === nothing && return _lazy_source(expr.operand, state)
    _reset_diff_cache!(native)
    return evaluate_lazy!(native.template, expr.operand, state, native)
end

@inline function evaluate_lazy!(out::ScalarField, expr::LazyMul, state, ws::LazyWorkspace)
    _with_scratch_scope(ws) do
        a = _materialize_factor!(expr.left, state, ws)
        # A square only needs to evaluate its operand once, including nested expressions.
        b = expr.left === expr.right ? a : _materialize_factor!(expr.right, state, ws)
        # LazyMul represents a field product. Use the ordinary product projection
        # when a Fourier or ChebyshevT axis requests dealiasing.
        if _any_axis_dealias(out.bases, 1.5)
            # Retain just the second padded operand already present in the
            # nonlinear workspace. Tokens are valid only during one equation's
            # frozen-state evaluation; scratch fields themselves are not keys.
            if ws.operand_cache_active && expr.left isa LazyStateField
                _dealiased_lazy_product!(out, b, a;
                    operand_key=(ws, ws.operand_epoch, expr.left.idx))
            elseif ws.operand_cache_active && expr.right isa LazyStateField
                _dealiased_lazy_product!(out, a, b;
                    operand_key=(ws, ws.operand_epoch, expr.right.idx))
            else
                _dealiased_lazy_product!(out, a, b)
            end
        else
            _fused_binary!(out, a, b, *)
        end
    end
    return out
end

"""Dealiased field·field product for the lazy RHS, written into `out` (grid layout)."""
function _dealiased_lazy_product!(out::ScalarField, a::ScalarField, b::ScalarField;
                                   operand_key=nothing)
    evaluator = _get_evaluator(out.dist)
    # The compiled RHS owns its destination. On the serial padded path write
    # there directly instead of filling an eight-field pool and copying again.
    if a.dist.size == 1 && !_has_nonunit_arithmetic_scale(a) &&
       a.bases == b.bases == out.bases && a.dtype == b.dtype == out.dtype
        ws = _get_padded_workspace!(evaluator, a.bases, real(a.dtype); real_input=a.dtype <: Real)
        if ws !== nothing
            evaluate_padded_multiply(a, b, evaluator, ws; destination=out, operand_key)
            evaluator.performance_stats.total_evaluations += 1
            out.current_layout = :g
            return out
        end
    end
    # `own=false`: the product is copied into `out` below and never escapes this
    # function, so borrowing the pooled buffer is safe here — and this is the hot
    # RHS path the pool exists for.
    product = evaluate_transform_multiply(a, b, evaluator; own=false)
    ensure_layout!(product, :g)
    out_data = get_local_data(grid_data!(out))
    prod_data = get_local_data(get_grid_data(product))
    if out_data !== nothing && prod_data !== nothing
        size(prod_data) == size(out_data) || throw(DimensionMismatch(
            "Product has grid size $(size(prod_data)), expected $(size(out_data))"))
        copyto!(out_data, prod_data)
    elseif out_data !== nothing
        fill!(out_data, zero(eltype(out_data)))
    end
    out.current_layout = :g
    return out
end

@inline function evaluate_lazy!(out::ScalarField, expr::LazyNegate, state, ws::LazyWorkspace)
    evaluate_lazy!(out, expr.operand, state, ws)
    out_data = get_local_data(grid_data!(out))
    if out_data !== nothing
        @. out_data = -out_data
    end
    out.current_layout = :g
    return out
end

@inline function evaluate_lazy!(out::ScalarField, expr::LazyScale, state, ws::LazyWorkspace)
    evaluate_lazy!(out, expr.operand, state, ws)
    out_data = get_local_data(grid_data!(out))
    if out_data !== nothing
        T = eltype(out_data)
        coeff = T <: Real ? T(real(expr.coeff)) : T(expr.coeff)
        @. out_data = coeff * out_data
    end
    out.current_layout = :g
    return out
end

"""True when every axis of `field` is Fourier, so `:c` is unambiguous.

The shared-operand cache is restricted to this case on purpose. On a mixed field, `:c` has TWO
possible meanings (Chebyshev-spectral, or the Fourier-spectral/Chebyshev-grid form that
`_apply_lazy_diff!` uses when it skips the coupled DCT), and caching one representation where the
other is expected would be silently wrong. Pure-Fourier has no such ambiguity — and it is exactly
where the win is: a mixed Chebyshev-Fourier RHS carries a single ∂ node, so it has no siblings to
share with anyway."""
@inline function _all_fourier_bases(field::ScalarField)
    isempty(field.bases) && return false   # a 0-D tau field has no `:c` to cache
    return all(is_fourier_axis, field.bases)
end

"""Coefficients of state field `idx`, computed ONCE per RHS evaluation and shared by every ∂ node
that differentiates it. Returns `nothing` when the fast path does not apply.

If the state field is already `:c` (the diagonal-IMEX path holds it there), this costs ZERO
transforms — we copy the coefficients the stepper already has. Otherwise it costs ONE forward
transform, which the siblings then share."""
function _shared_state_coeffs!(ws::LazyWorkspace{F}, state, idx::Int,
                               template::ScalarField) where {F<:ScalarField}
    (1 <= idx <= length(state)) || return nothing
    s = state[idx]
    _lazy_bases_match(s, template) || return nothing

    idx in ws.diff_cache_valid && return ws.diff_cache[idx]

    buf = get(ws.diff_cache, idx, nothing)
    if buf === nothing
        buf = _new_workspace_field(template, "_lazy_dcache_$(idx)")
        ws.diff_cache[idx] = buf
    end

    if s.current_layout === :c
        # The stepper already holds these coefficients — no transform at all.
        sc = get_local_data(get_coeff_data(s))
        bc = get_local_data(get_coeff_data(buf))
        (sc === nothing || bc === nothing || size(sc) != size(bc)) && return nothing
        copyto!(bc, sc)
    else
        sg = get_local_data(get_grid_data(s))
        bg = get_local_data(get_grid_data(buf))
        (sg === nothing || bg === nothing || size(sg) != size(bg)) && return nothing
        copyto!(bg, sg)
        buf.current_layout = :g
        forward_transform!(buf, :c)      # ONE forward, shared by every sibling ∂ node
    end
    buf.current_layout = :c
    push!(ws.diff_cache_valid, idx)
    return buf
end

function evaluate_lazy!(out::ScalarField, expr::LazyDiff, state, ws::LazyWorkspace)
    # A ∂ of a STATE field is the common case (all advection is exactly this), and several such
    # nodes usually share one operand. Take the operand's coefficients from the per-evaluation
    # cache instead of re-evaluating and re-forward-transforming it: N sibling nodes then cost
    # 1 forward + N backward rather than N forward + N backward.
    op = expr.operand
    if op isa LazyStateField && expr.axis > 0 && _all_fourier_bases(out)
        src = _shared_state_coeffs!(ws, state, op.idx, out)
        if src !== nothing
            out_c = get_local_data(get_coeff_data(out))
            src_c = get_local_data(get_coeff_data(src))
            if out_c !== nothing && src_c !== nothing && size(out_c) == size(src_c)
                copyto!(out_c, src_c)
                out.current_layout = :c
                _apply_lazy_diff_coeff!(out, expr.order, expr.axis)
                ensure_layout!(out, :g)          # the one backward this node genuinely needs
                return out
            end
        end
    end

    # Evaluate operand into out, then apply differentiation in-place
    evaluate_lazy!(out, expr.operand, state, ws)
    _apply_lazy_diff!(out, expr.coord, expr.order, expr.axis)
    return out
end

# Σᵢ ∂ᵢ^{oᵢ}(operand) in ONE coefficient-space visit: 2 spectral transforms total, instead of
# 2 per axis. The per-axis multiplier application is the SAME code the single-axis path uses
# (`_apply_lazy_diff_coeff!`), so rfft-vs-full-fft layout, the pencil permutation and the
# distributed local index ranges are all handled identically — no new index math.
function evaluate_lazy!(out::ScalarField, expr::LazyMultiDiff, state, ws::LazyWorkspace)
    _with_scratch_scope(ws) do
        src = _borrow_scratch!(ws)
        evaluate_lazy!(src, expr.operand, state, ws)
        ensure_layout!(src, :c)              # ONE forward transform, shared by every axis
        src_coeff = get_local_data(get_coeff_data(src))

        # First axis: seed `out` from the operand's coefficients (a copy, not a transform).
        out_coeff = get_local_data(get_coeff_data(out))
        copyto!(out_coeff, src_coeff)
        out.current_layout = :c
        _apply_lazy_diff_coeff!(out, expr.orders[1], expr.axes[1])

        # Remaining axes: differentiate a copy of the SAME coefficients and accumulate.
        tmp = length(expr.axes) > 1 ? _borrow_scratch!(ws) : nothing
        if tmp !== nothing
            tmp_coeff = get_local_data(get_coeff_data(tmp))
            @inbounds for i in 2:length(expr.axes)
                copyto!(tmp_coeff, src_coeff)
                tmp.current_layout = :c
                _apply_lazy_diff_coeff!(tmp, expr.orders[i], expr.axes[i])
                out_c = get_local_data(get_coeff_data(out))
                @. out_c += tmp_coeff
            end
        end

        out.current_layout = :c
        ensure_layout!(out, :g)              # ONE backward transform

        # Hand the scratch fields back flagged :g. They are pooled and reused round-robin by
        # sibling subtrees, whose writers all begin with `ensure_layout!(scratch, :g)` — a
        # :c-flagged scratch would make that a full BACKWARD transform of coefficients the
        # writer immediately overwrites. (Measured: leaving them :c re-added exactly the 3
        # backward transforms per step this node had just removed.) Every evaluate_lazy!
        # writer fully overwrites the grid array, so the :g flag costs nothing and is safe.
        src.current_layout = :g
        tmp === nothing || (tmp.current_layout = :g)
    end
    return out
end

function evaluate_lazy!(out::ScalarField, expr::LazyFractionalLaplacian,
                        state, ws::LazyWorkspace)
    evaluate_lazy!(out, expr.operand, state, ws)
    coeff = get_local_data(coeff_data!(out))
    k2 = get_local_data(_build_k_squared(out))
    alpha = eltype(k2)(expr.alpha)
    @. coeff *= _fractional_multiplier(k2, alpha)
    out.current_layout = :c
    ensure_layout!(out, :g)
    return out
end

# Pointwise field/field division in grid space (undealiased), mirroring
# `divide_operands(::ScalarField, ::ScalarField)`.
@inline function evaluate_lazy!(out::ScalarField, expr::LazyDiv, state, ws::LazyWorkspace)
    _with_scratch_scope(ws) do
        a = _borrow_scratch!(ws)
        b = _borrow_scratch!(ws)
        evaluate_lazy!(a, expr.left, state, ws)
        evaluate_lazy!(b, expr.right, state, ws)
        _fused_binary!(out, a, b, /)
    end
    return out
end

# Squares are translated to the dealiased product. Other powers act pointwise.
@inline function evaluate_lazy!(out::ScalarField, expr::LazyPow, state, ws::LazyWorkspace)
    evaluate_lazy!(out, expr.operand, state, ws)
    out_data = get_local_data(grid_data!(out))
    if out_data !== nothing
        p = real(eltype(out_data))(expr.exponent)
        @. out_data = out_data ^ p
    end
    out.current_layout = :g
    return out
end

# Pointwise unary grid function (sin/exp/…), mirroring `UnaryGridFunction`.
@inline function evaluate_lazy!(out::ScalarField, expr::LazyUnaryFunc, state, ws::LazyWorkspace)
    evaluate_lazy!(out, expr.operand, state, ws)
    out_data = get_local_data(grid_data!(out))
    f = expr.func
    if out_data !== nothing
        @. out_data = f(out_data)
    end
    out.current_layout = :g
    return out
end

function evaluate_lazy!(out::ScalarField, expr::LazyFuture, state, ws::LazyWorkspace)
    throw(ArgumentError("LazyRHS: no evaluate_lazy! method for $(typeof(expr))"))
end

# ── Fused binary op: writes op.(a_data, b_data) into out_data ───────────────

@inline function _fused_binary!(out::ScalarField, a::ScalarField, b::ScalarField, op)
    ensure_layout!(out, :g)
    ensure_layout!(a, :g)
    ensure_layout!(b, :g)
    out_data = get_local_data(get_grid_data(out))
    a_data = get_local_data(get_grid_data(a))
    b_data = get_local_data(get_grid_data(b))
    if out_data !== nothing && a_data !== nothing && b_data !== nothing
        @. out_data = op(a_data, b_data)
    elseif out_data !== nothing
        fill!(out_data, zero(eltype(out_data)))
    end
    out.current_layout = :g
    return out
end

# ── Differentiation using the field's transform machinery ───────────────────

"""Resolve which basis axis a coordinate maps to (0 if not present in `bases`)."""
function _resolve_diff_axis(coord::Coordinate, bases)
    coord_name = String(coord.name)
    for (i, basis) in enumerate(bases)
        if basis !== nothing && String(basis.meta.element_label) == coord_name
            return i
        end
    end
    return 0
end

"""True when this field's transforms drag a coupled-DCT round-trip.

A DISTRIBUTED field with a non-Fourier (Chebyshev/Jacobi) axis: `forward_transform!` /
`backward_transform!` each call `_apply_distributed_coupled_dct!`, which is TWO collective
`PencilArrays.transpose!` calls (fft pencil → solve pencil → back)."""
@inline function _has_distributed_coupled_axis(field::ScalarField)
    dist = field.dist
    (dist !== nothing && dist.size > 1 && field.domain !== nothing) || return false
    _field_transform_bundle(field).pencil_solve !== nothing || return false
    isempty(field.bases) && return false
    return any(b -> !is_fourier_axis(b), field.bases)
end

function _apply_lazy_diff!(field::ScalarField, coord::Coordinate, order::Int, axis_hint::Int=0)
    # Axis is precomputed at translation time; fall back to a runtime lookup only
    # when the hint is absent (0), avoiding per-call string allocations otherwise.
    axis = axis_hint == 0 ? _resolve_diff_axis(coord, field.bases) : axis_hint
    axis == 0 && return field  # Not in this field's bases — skip

    # A derivative along a FOURIER axis multiplies each coefficient by (ik)^order, where k
    # belongs to that Fourier axis alone. Whether the coupled (Chebyshev) axis currently holds
    # spectral coefficients or grid values is IRRELEVANT to that multiplier — the two transforms
    # act on different axes and commute. So on a distributed mixed field we can transform with
    # the coupled DCT SKIPPED on both legs: the intermediate `:c` is "Fourier-spectral,
    # Chebyshev-grid", a private representation that never escapes this function.
    #
    # That removes the coupled-DCT round-trip from BOTH legs — 4 collective transposes and 2
    # local DCT sweeps per ∂ node, on the mixed Chebyshev-Fourier path that is the main
    # distributed workload. `-b*∂x(b)` style advection is exactly this shape.
    if isa(field.bases[axis], FourierBasis) && _has_distributed_coupled_axis(field)
        forward_transform!(field, :c; apply_coupled_dct=false)    # sets :c
        _apply_lazy_diff_coeff!(field, order, axis)
        backward_transform!(field, :g; apply_coupled_dct=false)   # sets :g
        return field
    end

    # Switch to coefficient space
    ensure_layout!(field, :c)
    _apply_lazy_diff_coeff!(field, order, axis)
    # Transform back to grid space for downstream operations
    ensure_layout!(field, :g)
    return field
end

"""Coefficient-space core of the lazy derivative: `field` must ALREADY be `:c`, and is left `:c`.

Split out of `_apply_lazy_diff!` so a fused multi-axis node (`LazyMultiDiff`) can apply several
derivatives inside a SINGLE `:c` visit instead of paying a grid→coeff→grid round-trip per axis."""
function _apply_lazy_diff_coeff!(field::ScalarField, order::Int, axis::Int)
    axis == 0 && return field
    target_basis = field.bases[axis]
    target_basis === nothing && return field

    coeff_storage = get_coeff_data(field)
    coeff_storage === nothing && return field

    # Apply differentiation in coefficient space.
    # Chebyshev/Jacobi: Nz×Nz differentiation matrix (applied via matmul)
    # Fourier: diagonal scaling per mode (im*k*k0)^order — the RFFT
    #          representation is complex, so matrix form doesn't apply
    if isa(target_basis, JacobiBasis)
        coeff_data = get_local_data(coeff_storage)
        coeff_data === nothing && return field
        D = _lazy_differentiation_matrix(target_basis, order, coeff_data)
        _apply_1d_matrix!(coeff_data, D, _jacobi_diff_axis(coeff_storage, axis, target_basis, D),
                          target_basis)
    elseif isa(target_basis, FourierBasis)
        _apply_lazy_fourier_diff!(coeff_storage, field, target_basis, axis, order)
    end

    field.current_layout = :c
    return field
end

"""Physical (parent-array) axis to apply a Jacobi differentiation matrix along.

The Jacobi branch multiplies the GLOBAL Nz×Nz differentiation matrix into the LOCAL
coefficient array, which is only meaningful when this rank owns the whole non-Fourier
axis. Two things can break that under MPI, and both used to be silent:

  * the axis is DECOMPOSED — the rank holds a slab, so the global matrix does not
    conform. Observed at np=2 on a Chebyshev×Fourier domain with `dt(q) = nu*lap(q)`:
    either a `DimensionMismatch`, or (when the local extent coincidentally matches Nz)
    an RHS wrong by more than its own amplitude, integrated forever with no error.
  * the pencil is PERMUTED — `parent()` reorders the dims, so the logical axis is not
    the parent axis (the Fourier branch already handles this; this one did not).

A distributed non-Fourier derivative is only correct in the solve layout (the transpose
machinery in `subproblem_io.jl`), which the lazy RHS does not enter — so refuse loudly
rather than return garbage. Serial fields are unaffected."""
function _jacobi_diff_axis(coeff_storage, axis::Int, basis, D)
    coeff_storage isa PencilArrays.PencilArray || return axis

    pencil = PencilArrays.pencil(coeff_storage)
    n_local = length(pencil.axes_local[axis])
    # DECOMPOSITION is the thing that makes the local matmul wrong. Test it against this
    # array's own global extent rather than size(D,1), so a padded/rescaled coefficient
    # array that is nonetheless fully local is not rejected for the wrong reason.
    n_global = PencilArrays.size_global(pencil)[axis]
    if n_local != n_global
        error("Lazy RHS: cannot differentiate along the non-Fourier axis $axis " *
              "($(nameof(typeof(basis)))) of a DISTRIBUTED field — this rank owns only " *
              "$n_local of the $n_global coefficients on that axis, so the global " *
              "differentiation matrix does not apply to its local slab. Under MPI a " *
              "non-Fourier derivative is only correct in the solve layout. Move the term " *
              "to the implicit (L) side of the equation, or run in serial.")
    end

    # perm_tuple[physical] = logical. Tuple(NoPermutation()) is `nothing`, NOT the identity.
    perm_raw = Tuple(PencilArrays.permutation(coeff_storage))
    perm_raw === nothing && return axis
    physical = findfirst(==(axis), perm_raw)
    return physical === nothing ? axis : physical
end

"""
Apply Fourier differentiation as a diagonal scaling in coefficient space.
For RealFourier transforms, only the first RealFourier axis is in RFFT layout;
later RealFourier axes are full FFT axes and must use negative wavenumbers in
FFT order.
"""
function _apply_lazy_fourier_diff!(coeff_storage, field::ScalarField,
                                   basis::FourierBasis, axis::Int, order::Int)
    uses_rfft = isa(basis, RealFourier) &&
                _axis_uses_rfft(_field_transform_bundle(field), axis)

    if isa(coeff_storage, PencilArrays.PencilArray) ||
       (field.dist.size > 1 && is_transposable_storage(field))
        _apply_spectral_derivative_distributed!(coeff_storage, basis, axis, order,
                                                field.dist; uses_rfft, real_field=field.dtype <: Real)
        return coeff_storage
    end

    data = get_local_data(coeff_storage)
    data === nothing && return coeff_storage

    deriv_mult = _get_cached_lazy_deriv_mult(basis, axis, order, uses_rfft, field.dtype <: Real, data, get_scaled_shape(field)[axis])
    if length(deriv_mult) != size(data, axis)
        error("Lazy Fourier derivative coefficient size mismatch on axis $axis: " *
              "local coefficient size is $(size(data, axis)) but expected $(length(deriv_mult)) " *
              "(basis=$(typeof(basis)), uses_rfft=$uses_rfft).")
    end

    # SerialFieldStorage fixes `data`'s concrete backend, and the cached
    # multiplier is materialized on that same backend, so the broadcast stays
    # type-stable and device-local.
    mult_shape = ntuple(i -> i == axis ? length(deriv_mult) : 1, ndims(data))
    data .*= reshape(deriv_mult, mult_shape...)
    return coeff_storage
end

"""Return the Fourier multiplier for a serial field on its coefficient backend."""
function _get_cached_lazy_deriv_mult(basis::FourierBasis, axis::Int, order::Int,
                                     uses_rfft::Bool, real_field::Bool, data::AbstractArray,
                                     grid_size::Int=basis.meta.size)
    n = uses_rfft ? rfft_len(grid_size) : grid_size
    host = _cached_fourier_derivative_factors!(basis, axis, order, uses_rfft, 1:n, n, real_field, grid_size)
    is_gpu_array(data) || return host
    T = eltype(data)
    return _get_device_basis_cache!(basis, :lazy_deriv_mult_device, data, axis,
                                    order, uses_rfft, real_field, grid_size, T) do
        convert(Vector{T}, host)
    end
end

"""Return the Jacobi differentiation matrix on the same backend as `data`.

`differentiation_matrix` yields a HOST sparse matrix; multiplying it into device
coefficients fell back to the generic (scalar-indexing) matmul — an error under
`CUDA.allowscalar(false)`, a catastrophic slow path otherwise. The device copy
is cached DENSE in `basis.transforms` (the matrix is Nz×Nz with Nz the modest
Chebyshev extent, and a dense CUBLAS gemm beats wrapping CUSPARSE plan types
into the basis cache), keyed per (order, eltype, device) like the Fourier
multiplier above. The dense matrix is converted to `eltype(data)` BEFORE the
upload: `copy_to_device` performs no eltype conversion, and `mul!` with a
Float64 matrix against complex (or Float32) coefficients has no CUBLAS route —
it silently falls to the generic GPUArrays matmul kernel, defeating the gemm
rationale above (and hard-failing on some stacks for mixed precision). The
eltype in the key keeps a basis serving fields of different precisions from
being handed the wrong matrix. Host callers get the sparse matrix unchanged."""
function _lazy_differentiation_matrix(basis::JacobiBasis, order::Int, data::AbstractArray)
    D = spectral_derivative_matrix(basis, order)
    is_gpu_array(data) || return D
    return _get_device_basis_cache!(basis, :diff_matrix_device, data,
                                    order, eltype(data)) do
        Matrix{eltype(data)}(D)
    end
end

# Task ownership survives thread migration and prevents independent RHS calls
# sharing mutable scratch. Bound the cache so changing resolutions cannot retain
# an unlimited number of full-volume arrays. No basis or field is retained.
const _DIFF_MATMUL_CACHE_KEY = gensym(:tarang_diff_matmul)
struct _DiffMatmulCache
    owner::Task
    entries::Dict{Any,Any}
end
_diff_matmul_cache_token(data::AbstractArray) = _device_cache_token(data)

function _diff_matmul_workspace(data::AbstractArray{T,N}, axis::Int) where {T,N}
    tls = task_local_storage()
    cache = get(tls, _DIFF_MATMUL_CACHE_KEY, nothing)
    if !(cache isa _DiffMatmulCache) || cache.owner !== current_task()
        cache = _DiffMatmulCache(current_task(), Dict{Any,Any}())
        tls[_DIFF_MATMUL_CACHE_KEY] = cache
    end
    key = (typeof(data), size(data), axis, _diff_matmul_cache_token(data))
    workspace = get(cache.entries, key, nothing)
    workspace !== nothing && return workspace
    length(cache.entries) >= 8 && empty!(cache.entries)
    workspace = if N <= 2
        similar(data)
    else
        perm = ntuple(i -> i == 1 ? axis : i <= axis ? i - 1 : i, N)
        shape = ntuple(i -> size(data, perm[i]), N)
        # Both matrices share storage with their shaped arrays; reshape creates
        # headers only, once at setup, including for device arrays.
        input = similar(data, shape)
        output = similar(data, shape)
        (input, output, reshape(input, shape[1], :),
         reshape(output, shape[1], :), perm, invperm(perm))
    end
    cache.entries[key] = workspace
    return workspace
end

"""Apply `D` along `axis` in place using task/device-owned reusable scratch."""
function _apply_1d_matrix!(data::AbstractArray, D::AbstractMatrix, axis::Int, basis)
    1 <= axis <= ndims(data) || throw(ArgumentError("Invalid derivative axis $axis"))
    size(D) == (size(data, axis), size(data, axis)) ||
        throw(DimensionMismatch("Differentiation matrix must preserve the selected axis size"))
    _matmul_axis_into!(data, D, _diff_matmul_workspace(data, axis), axis)
    return data
end

# Function barriers recover concrete workspace types from the heterogeneous cache.
@inline function _matmul_axis_into!(data::AbstractArray, D::AbstractMatrix, tmp::AbstractArray, axis::Int)
    if ndims(data) == 1 || axis == 1
        mul!(tmp, D, data)
    else
        mul!(tmp, data, transpose(D))
    end
    copyto!(data, tmp)
    return data
end

function _matmul_axis_into!(data::AbstractArray, D::AbstractMatrix, workspace::Tuple, axis::Int)
    input, output, input_matrix, output_matrix, perm, inverse = workspace
    permutedims!(input, data, perm)
    mul!(output_matrix, D, input_matrix)
    permutedims!(data, output, inverse)
    return data
end

# ── Plan structure ───────────────────────────────────────────────────────────

"""
    LazyRHSPlan

A pre-built lazy RHS evaluation plan.
- `exprs[i]`: LazyFuture for the i-th state field's RHS, or nothing
- `result_fields[i]`: pre-allocated output ScalarField for state field i
- `workspace`: shared scratch pool
- `is_compiled`: true if all non-trivial equations translated successfully
"""
mutable struct LazyRHSPlan{F<:ScalarField} <: AbstractRHSPlan
    exprs::Vector{Union{LazyFuture, Nothing}}
    result_fields::Vector{Union{F, Nothing}}
    output_fields::Vector{F}
    workspaces::Vector{LazyWorkspace{F}}
    is_compiled::Bool
end

function LazyRHSPlan{F}(n_state::Int) where {F<:ScalarField}
    LazyRHSPlan{F}(
        fill(nothing, n_state),
        fill(nothing, n_state),
        Vector{F}(undef, n_state),
        [LazyWorkspace{F}() for _ in 1:n_state],
        false,
    )
end

LazyRHSPlan(n_state::Int) = LazyRHSPlan{ScalarField}(n_state)

_lazy_plan_field_type(state) = _lazy_plan_field_type(eltype(state))
_lazy_plan_field_type(::Type{F}) where {F<:ScalarField{<:Any, <:SerialFieldStorage}} =
    isconcretetype(F) ? F : ScalarField
_lazy_plan_field_type(::Type) = ScalarField

# Backward-compatible process-wide strictness switch. New code should prefer
# the per-solver `rhs_fallback` keyword so independent simulations do not share
# mutable policy.
const REQUIRE_LAZY_RHS = Ref(false)

"""
    require_lazy_rhs!(on::Bool=true) -> Bool

When `on`, RHS-compilation failure throws instead of silently falling back to the
slower interpreted evaluator. Returns the previous setting.
"""
function require_lazy_rhs!(on::Bool=true)
    prev = REQUIRE_LAZY_RHS[]
    REQUIRE_LAZY_RHS[] = on
    return prev
end

"""
    build_lazy_rhs_plan!(solver) -> LazyRHSPlan

Walk the problem's equation data and translate each equation's F expression
into a LazyFuture tree. Returns a plan with `is_compiled=true` if successful.
"""
function build_lazy_rhs_plan!(solver::InitialValueSolver)
    problem = solver.problem
    state = solver.state
    # Expressions refer to registered variables. Their slots also index stage copies.
    variables = collect_state_fields(problem.variables)
    F = _lazy_plan_field_type(state)
    plan = LazyRHSPlan{F}(length(state))

    for (idx, template) in enumerate(state)
        zero_field = _lazy_zero_field(template)
        plan.result_fields[idx] = zero_field
        plan.output_fields[idx] = zero_field
        plan.workspaces[idx].template = template
    end

    # (There used to be a `hasfield(typeof(problem), :equation_data) || (is_compiled =
    # true; return plan)` line here. All four `Problem` subtypes declare
    # `equation_data`, so it never fired — but it was one rename away from
    # reintroducing exactly the zero-RHS freeze described below, and silently.)

    # `equation_data` is filled by `build_matrix_expressions!`, which runs as part of
    # global-matrix assembly — the step a pure-Fourier GPU InitialValueProblem deliberately SKIPS
    # (types.jl, `_gpu_pure_fourier_state`). Treating "no IR" as "nothing to
    # compile" therefore produced, on every such solver, a plan holding only zero
    # fields and flagged `is_compiled = true`. That flag makes
    # `_compiled_lazy_rhs_available` true, so `evaluate_rhs` took the lazy path, got
    # zeros, and returned them — never reaching the interpreted evaluator. The RHS was
    # identically zero at every stage, so the solution never moved and nothing was
    # raised: a heat equation simply held its initial condition forever.
    #
    # Build the IR on demand instead. It is matrix-free and cheap — this is the same
    # remedy `_problem_has_implicit_linear_term` (dispatch.jl) already applies for the
    # same root cause. Deliberately not wrapped in try/catch: if the equations cannot
    # be parsed we must not fall back to a zero RHS, which is the bug being fixed.
    if isempty(problem.equation_data) && !isempty(problem.equations)
        build_matrix_expressions!(problem)
    end

    if isempty(problem.equation_data)
        # Genuinely nothing to evolve (no equations at all). A zero RHS is correct here.
        plan.is_compiled = true
        return plan
    end

    for (eq_idx, eq_data) in enumerate(problem.equation_data)
        M_expr = get(eq_data, "M", nothing)
        if M_expr === nothing || _is_zero_m_term(M_expr)
            continue
        end

        target_indices = _find_time_derivative_targets(M_expr, state, problem.variables)
        isempty(target_indices) && continue

        expr = if haskey(eq_data, "F_expr") && eq_data["F_expr"] !== nothing
            eq_data["F_expr"]
        else
            get(eq_data, "F", nothing)
        end
        expr === nothing && continue

        # For vector equations with multiple targets, translate per-component:
        # each component's RHS resolves VectorField references to its own target.
        for state_idx in target_indices
            if state_idx > length(state)
                continue
            end
            template = state[state_idx]
            lazy = translate_to_lazy(expr, variables; target=variables[state_idx])
            if lazy === nothing
                distributed = template.dist !== nothing && template.dist.size > 1
                # A DELIBERATE decline, not a defect: the lazy derivative operates in
                # coefficient space, where a non-Fourier axis is the DECOMPOSED one, so it
                # cannot serve a derivative along it. The interpreted evaluator differentiates
                # in GRID space, where that axis is local — it is the CORRECT path here, just
                # slower. Do not cry wolf about it (see `_lazy_diff_axis_supported`).
                declined_non_fourier = distributed && any(
                    b -> !is_fourier_axis(b), template.bases)

                msg = "LazyRHS: cannot compile the RHS of equation $eq_idx for `$(template.name)` " *
                      "(expression: $(string(expr)))."
                if declined_non_fourier
                    msg *= " This is EXPECTED and CORRECT for a distributed non-Fourier " *
                           "(Chebyshev/Jacobi) axis: the compiled path cannot differentiate " *
                           "along a decomposed coefficient axis, so the interpreted evaluator " *
                           "handles it — accurately, but slowly. Move the term to the implicit " *
                           "(L) side to keep the compiled RHS."
                else
                    msg *= " Usual cause: an unsupported or mistyped operator in this term."
                    # For an all-Fourier distributed field the fallback is not merely slow: the
                    # distributed interpreted derivative has been observed to return zero,
                    # leaving the field FROZEN with no error raised.
                    if distributed
                        msg *= " UNDER MPI THIS PATH IS ALSO KNOWN TO PRODUCE SILENTLY WRONG " *
                               "RESULTS (the distributed interpreted derivative can evaluate to " *
                               "zero, freezing the field). Rewrite the term using supported " *
                               "operators, or call `require_lazy_rhs!()` to turn this into a hard error."
                    end
                end
                unsafe_distributed_fallback = distributed && !declined_non_fourier
                if unsafe_distributed_fallback
                    error(msg * " [This distributed fallback is known to be incorrect " *
                          "and cannot be enabled.]")
                elseif _strict_rhs_required(solver)
                    error(msg * " [Strict RHS policy is active. Rewrite the RHS, or use " *
                          "interpreted execution only for a verified non-GPU compatibility case.]")
                end
                @warn msg * " Using the ~100×-slower interpreted compatibility evaluator." maxlog=5
                return plan  # is_compiled stays false
            end
            plan.exprs[state_idx] = lazy
            result_field = _lazy_allocate_result(template)
            plan.result_fields[state_idx] = result_field
            plan.output_fields[state_idx] = result_field
            plan.workspaces[state_idx].template = template
        end
    end

    n_eqs = count(!isnothing, plan.exprs)

    # Backstop for the failure above, and for any future path that empties the IR.
    # A plan with no compiled expression evaluates to a zero RHS for every stage. That
    # is correct when the problem has nothing to evolve, and catastrophic when it does —
    # the solution silently holds its initial condition. The two are indistinguishable
    # from the plan alone, so compare against the problem: if any equation carries a
    # time derivative, at least one expression must have compiled.
    if n_eqs == 0 && _problem_has_evolution_equation(problem)
        error("LazyRHS: the problem has at least one time-derivative equation but no RHS " *
              "expression compiled, which would make the right-hand side identically zero " *
              "and freeze the solution at its initial condition with no further warning. " *
              "This usually means `equation_data` was empty when the plan was built. " *
              "Refusing to return a zero RHS.")
    end

    plan.is_compiled = true
    @info "LazyRHS: built type-specialized plan for $n_eqs equations"
    return plan
end

"""Does any equation carry a (non-zero) time derivative, i.e. is anything evolved?

Read from `equation_data`, so call it only after the IR exists — `build_lazy_rhs_plan!`
ensures that above."""
function _problem_has_evolution_equation(problem::Problem)
    for eq_data in problem.equation_data
        M_expr = get(eq_data, "M", nothing)
        (M_expr === nothing || _is_zero_m_term(M_expr)) && continue
        return true
    end
    return false
end

function _lazy_allocate_result(template::ScalarField)
    return _new_workspace_field(template, "_lazy_result_" * template.name)
end

function execute_lazy_rhs_buffered!(plan::LazyRHSPlan, state, solver)
    for idx in eachindex(plan.output_fields, state)
        expr = plan.exprs[idx]
        if expr === nothing
            _reset_lazy_forced_rhs_field!(plan.output_fields[idx], solver.problem, idx)
            continue
        end
        result_field = plan.output_fields[idx]
        ws = plan.workspaces[idx]
        ws.next_idx = 1  # reset between equations
        # The state advances between RHS evaluations (and between stages), so any operand
        # coefficients cached during the previous one are STALE. Dropping them here is what makes
        # the shared-operand cache safe: within one evaluate_lazy! call the state is frozen, and
        # across calls nothing is reused.
        _reset_diff_cache!(ws)
        ws.operand_epoch += UInt(1)
        ws.operand_cache_active = true
        try
            evaluate_lazy!(result_field, expr, state, ws)
        finally
            ws.operand_cache_active = false
        end
    end
    _add_registered_forcings_to_lazy_rhs!(plan.output_fields, solver.problem)
    return plan.output_fields
end

function _reset_lazy_forced_rhs_field!(field::ScalarField, problem::Problem, var_idx::Int)
    hasfield(typeof(problem), :stochastic_forcings) || return field
    haskey(problem.stochastic_forcings, var_idx) || return field
    isempty(field.bases) && return field

    coeff_data = coeff_data!(field)
    coeff_data === nothing && return field
    fill!(coeff_data, zero(eltype(coeff_data)))
    return field
end

function _add_registered_forcings_to_lazy_rhs!(rhs_fields, problem::Problem)
    hasfield(typeof(problem), :stochastic_forcings) || return rhs_fields
    isempty(problem.stochastic_forcings) && return rhs_fields

    for (var_idx, forcing) in problem.stochastic_forcings
        var_idx <= length(rhs_fields) || continue
        rhs_field = rhs_fields[var_idx]
        isempty(rhs_field.bases) && continue

        _add_cached_forcing!(rhs_field, forcing)
    end

    return rhs_fields
end

"""
    execute_lazy_rhs!(plan::LazyRHSPlan, state, solver) -> Vector{ScalarField}

Execute the compiled lazy plan and return result fields (one per state).
Fields without an RHS (no time derivative) return zero fields.
"""
function execute_lazy_rhs!(plan::LazyRHSPlan, state, solver)
    return execute_lazy_rhs_buffered!(plan, state, solver)
end

function _lazy_zero_field(template::ScalarField)
    field = _new_workspace_field(template, "_lazy_zero_" * template.name)
    layout = template.current_layout === :c ? :c : :g
    ensure_layout!(field, layout)
    data = layout === :c ? get_coeff_data(field) : get_grid_data(field)
    local_data = data === nothing ? nothing : get_local_data(data)
    if local_data !== nothing
        fill!(local_data, zero(eltype(local_data)))
    end
    field.current_layout = layout
    return field
end

# Note: _is_zero_m_term and _find_time_derivative_targets are defined in
# timesteppers/state_utils.jl (they were moved there to consolidate helpers).

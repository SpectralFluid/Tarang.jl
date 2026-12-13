"""
    Tensor miscellany

This file contains outer-product evaluation and AdvectiveCFL utilities.
"""

# ============================================================================
# Outer Product Evaluation
# ============================================================================

"""
    evaluate_outer(outer_op::Outer, layout::Symbol=:g)

Evaluate outer product (tensor product) of two vector fields.

For vectors u and v, returns tensor T where T_ij = u_i * v_j.
"""
function evaluate_outer(outer_op::Outer, layout::Symbol=:g)
    left = outer_op.left
    right = outer_op.right

    if !isa(left, VectorField) || !isa(right, VectorField)
        throw(ArgumentError("Outer product requires two VectorFields"))
    end

    dim_left = length(left.components)
    dim_right = length(right.components)

    dist = left.dist
    coordsys = left.coordsys
    bases = left.bases
    dtype = promote_type(left.dtype, right.dtype)

    result = TensorField(dist, coordsys, "outer_$(left.name)_$(right.name)", bases, dtype)

    # Ensure proper dimensions
    if size(result.components) != (dim_left, dim_right)
        result.components = Matrix{ScalarField}(undef, dim_left, dim_right)
        for i in 1:dim_left
            for j in 1:dim_right
                result.components[i,j] = ScalarField(dist, "T_$(i)$(j)", bases, dtype)
            end
        end
    end

    # Compute T_ij = u_i * v_j
    # Outer product is nonlinear (pointwise multiply) — must be done in grid space.
    for i in 1:dim_left
        for j in 1:dim_right
            a, b = left.components[i], right.components[j]
            _check_field_arithmetic_compatibility(a, b, "multiply")
            component = result.components[i,j]
            preset_scales!(component, a.scales)
            grid_data!(component) .= grid_data!(a) .* grid_data!(b)
        end
    end

    # Outer product is computed in grid space (nonlinear); honor the requested layout
    # so `evaluate(outer, :c)` returns coefficients rather than a :g-flagged tensor.
    return _ensure_result_layout!(result, layout)
end

# ============================================================================
# AdvectiveCFL Evaluation
# ============================================================================

"""
    evaluate_advective_cfl(cfl_op::AdvectiveCFL, layout::Symbol=:g)

Evaluate advective CFL grid-crossing frequency field.

Computes the local grid-crossing frequency:
    f = |u|/dx + |v|/dy + |w|/dz

This field can be used for adaptive timestepping: dt < 1/max(f).
"""
function evaluate_advective_cfl(cfl_op::AdvectiveCFL, layout::Symbol=:g)
    velocity = cfl_op.operand

    if layout != :g
        @warn "AdvectiveCFL requires grid space; converting to :g"
        layout = :g
    end

    if !isa(velocity, VectorField)
        throw(ArgumentError("AdvectiveCFL requires a VectorField (velocity)"))
    end

    component = first(velocity.components)
    result = _allocate_field_arithmetic_result(component, velocity.dtype, "cfl_freq")
    frequencies = _logical_local_grid(grid_data!(result))
    fill!(frequencies, zero(eltype(frequencies)))
    T = real(eltype(frequencies))

    for (axis, u) in enumerate(velocity.components)
        data = _logical_local_grid(grid_data!(u))
        scale = u.scales === nothing ? 1 : u.scales[axis]
        spacing = compute_grid_spacing(u.bases[axis], u.dist, axis; scale)
        if spacing isa AbstractVector
            local_spacing = on_architecture(u.dist.architecture, T.(spacing))
            shape = ntuple(d -> d == axis ? length(local_spacing) : 1, ndims(data))
            spacing = reshape(local_spacing, shape)
        else
            spacing = T(spacing)
        end
        frequencies .+= abs.(data) ./ spacing
    end

    return result
end

"""
    compute_grid_spacing(basis::Basis, dist, axis::Int)

Compute local grid spacing for a basis.

For Fourier bases: uniform spacing dx = L/N
For Chebyshev bases: variable spacing based on Chebyshev nodes
"""
function compute_grid_spacing(basis::Basis, dist, axis::Int; scale=1)
    N = ceil(Int, basis.meta.size * scale)
    L = basis.meta.bounds[2] - basis.meta.bounds[1]
    if basis isa Union{ChebyshevT,ChebyshevU,ChebyshevV} ||
       (basis isa Jacobi && isapprox(basis.a, -0.5) && isapprox(basis.b, -0.5))
        stretch = basis.meta.COV === nothing ? L / 2 : basis.meta.COV.stretch
        indices = local_indices(dist, axis, N)
        return [stretch * sinpi((i - 0.5) / N) * π / N for i in indices]
    elseif basis isa JacobiBasis
        return _minimum_jacobi_spacing(basis, scale)
    end
    return L / N
end

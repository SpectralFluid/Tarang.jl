"""Basic flow diagnostics used across the larger flow-tools module."""

@inline _speed_squared(values...) = sum(abs2, values)

function _local_speed_squared(velocity::VectorField)
    grids = Tuple(get_local_data(grid_data!(component)) for component in velocity.components)
    return Base.Broadcast.broadcasted(_speed_squared, grids...)
end

"""Calculate Reynolds number Re = |u| * L / ν."""
function reynolds_number(velocity::VectorField, viscosity::Float64, length_scale::Float64=1.0)
    speed = Base.Broadcast.instantiate(_local_speed_squared(velocity))
    peak = mapreduce(identity, max, speed; init=zero(real(velocity.dtype)))
    reducer = GlobalArrayReducer(first(velocity.components).dist.comm)
    return sqrt(global_max(reducer, peak)) * length_scale / viscosity
end

"""Calculate kinetic energy KE = (1/2) * ρ * |u|²."""
function kinetic_energy(velocity::VectorField, density::Float64=1.0)
    field = first(velocity.components)
    result = _allocate_field_arithmetic_result(field, velocity.dtype, "kinetic_energy")
    dest = get_local_data(grid_data!(result))
    factor = _widest_real_type(dest)(0.5 * density)
    dest .= Base.Broadcast.broadcasted(*, factor, _local_speed_squared(velocity))
    return result
end

"""Calculate total kinetic energy integrated over the active grid."""
function total_kinetic_energy(velocity::VectorField, density::Float64=1.0)
    field = first(velocity.components)
    field.domain === nothing && return 0.0
    grid = grid_data!(field)
    data = get_local_data(grid)
    W = _widest_real_type(data)
    shape, ranges, order = _quadrature_geometry(field, grid)
    factor = W(0.5 * density)
    weighted = _local_speed_squared(velocity)
    for (d, axis) in enumerate(order)
        basis = field.bases[axis]
        if basis isa FourierBasis
            a, b = basis.meta.bounds
            factor *= W((b - a) / shape[axis])
        else
            weights = if is_gpu_array(data)
                _get_device_basis_cache!(basis, :kinetic_integration_weights, data,
                                         shape[axis], ranges[axis], W) do
                    _local_quadrature_weights(basis, shape[axis], ranges[axis], data)
                end
            else
                key = (:kinetic_integration_weights, shape[axis], ranges[axis], W)
                _get_basis_cache!(basis, key) do
                    _local_quadrature_weights(basis, shape[axis], ranges[axis], data)
                end
            end
            dims = ntuple(i -> i == d ? length(weights) : 1, ndims(data))
            weighted = Base.Broadcast.broadcasted(*, weighted, reshape(weights, dims))
        end
    end
    local_energy = factor * mapreduce(identity, +, Base.Broadcast.instantiate(weighted); init=zero(W))
    total = field.dist.size == 1 ? local_energy : MPI.Allreduce(local_energy, +, field.dist.comm)
    return convert(promote_type(W, velocity.dtype), total)
end

# Enstrophy calculation (for 2D flows)
"""Calculate enstrophy (vorticity squared) for 2D flow"""
function enstrophy(velocity::VectorField)

    if velocity.coordsys.dim != 2
        throw(ArgumentError("Enstrophy calculation requires 2D velocity field"))
    end

    # Calculate vorticity: ω = ∂v/∂x - ∂u/∂y
    vorticity_op = curl(velocity)
    vorticity_field = evaluate_operator(vorticity_op)

    # Enstrophy = (1/2) * ω²
    enstrophy_field = _allocate_field_arithmetic_result(vorticity_field, velocity.dtype, "enstrophy")
    ensure_layout!(vorticity_field, :g)

    vorticity_data = get_grid_data(vorticity_field)
    grid_data!(enstrophy_field) .= _widest_real_type(vorticity_data)(0.5) .* abs2.(vorticity_data)

    return enstrophy_field
end

"""Calculate total enstrophy integrated over domain"""
function total_enstrophy(velocity::VectorField)

    enstrophy_field = enstrophy(velocity)
    return integrate(enstrophy_field)
end

# Energy dissipation rate
"""Calculate energy dissipation rate ε = ν * |∇u|²"""
function energy_dissipation_rate(velocity::VectorField, viscosity::Float64)

    # Calculate strain rate tensor components (GPU-compatible allocation)
    strain_rate_squared = similar_zeros(grid_data!(velocity.components[1]))

    for i in 1:velocity.coordsys.dim
        for j in 1:velocity.coordsys.dim
            # ∂u_i/∂x_j
            coord = velocity.coordsys[j]
            du_i_dx_j = evaluate_differentiate(
                Differentiate(velocity.components[i], coord, 1), :g
            )

            # All terms contribute equally: ε = ν * Σ_{i,j} |∂u_i/∂x_j|² = ν * |∇u|²
            strain_rate_squared .+= abs2.(grid_data!(du_i_dx_j))
        end
    end

    dissipation_field = _allocate_field_arithmetic_result(first(velocity.components), velocity.dtype, "dissipation")
    grid_data!(dissipation_field) .= _widest_real_type(strain_rate_squared)(viscosity) .* strain_rate_squared

    return dissipation_field
end

# Vorticity dynamics
"""Calculate vorticity transport equation terms for 2D flow"""
function vorticity_transport(velocity::VectorField, vorticity::ScalarField, viscosity::Float64)

    if velocity.coordsys.dim != 2
        throw(ArgumentError("Vorticity transport requires 2D velocity field"))
    end

    # Advection term: u·∇ω
    grad_vorticity = evaluate(grad(vorticity), :g)
    dtype = promote_type(velocity.dtype, vorticity.dtype)
    advection = _allocate_field_arithmetic_result(vorticity, dtype, "vorticity_advection")
    fill!(grid_data!(advection), 0.0)

    for i in 1:2
        _check_field_arithmetic_compatibility(velocity.components[i], vorticity, "compute vorticity advection for")
        get_grid_data(advection) .+= grid_data!(velocity.components[i]) .* grid_data!(grad_vorticity.components[i])
    end

    # Diffusion term: ν∇²ω
    lap_vorticity = evaluate(lap(vorticity), :g)
    diffusion = _allocate_field_arithmetic_result(vorticity, vorticity.dtype, "vorticity_diffusion")
    lap_data = get_grid_data(lap_vorticity)
    grid_data!(diffusion) .= _widest_real_type(lap_data)(viscosity) .* lap_data

    return (advection=advection, diffusion=diffusion)
end

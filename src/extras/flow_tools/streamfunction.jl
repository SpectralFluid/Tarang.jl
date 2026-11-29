# Streamfunction, velocity, and SQG helpers used by flow analysis tools.

# Flow visualization helpers
"""
    Calculate streamfunction for 2D incompressible flow.

    Solves the Poisson equation ∇²ψ = ω to obtain streamfunction from vorticity.
    Based on Tarang LinearBoundaryValueProblem patterns for Poisson equation solving.

    For incompressible 2D flow (matching perp_grad): u = -∂ψ/∂y, v = ∂ψ/∂x
    Vorticity: ω = ∂v/∂x - ∂u/∂y = ∇²ψ

    Args:
        velocity: 2D VectorField
        boundary_condition: Fourier axes are periodic. Bounded axes default to zero
            streamfunction (:no_slip); :free_slip selects zero normal derivative.
        gauge_condition: Apply ∫ψ dA = 0 when an additive constant is undetermined.

    Returns:
        ScalarField containing stream"""
function streamfunction(velocity::VectorField; boundary_condition::Symbol=:periodic, gauge_condition::Bool=true)

    if velocity.coordsys.dim != 2
        throw(ArgumentError("Streamfunction calculation requires 2D velocity field"))
    end

    # Calculate vorticity: ω = ∇ × u (2D curl)
    vorticity_field = evaluate_operator(curl(velocity))

    # Determine solution method based on basis types
    fourier_bases = get_fourier_basis_info(velocity.bases)

    if all_periodic_fourier(fourier_bases)
        # Pure Fourier bases - use direct spectral inversion
        return streamfunction_spectral_invert(vorticity_field, gauge_condition)
    else
        # Mixed/bounded bases - use boundary value problem solver
        return streamfunction_bvp_solve(vorticity_field, boundary_condition, gauge_condition)
    end
end

"""Extract information about Fourier vs non-Fourier bases.
Accepts a Tuple (e.g. `field.bases`) or a Vector."""
function get_fourier_basis_info(bases::Union{Tuple, AbstractVector})
    fourier_info = []

    for (i, basis) in enumerate(bases)
        is_fourier = isa(basis, RealFourier) || isa(basis, ComplexFourier)
        push!(fourier_info, (index=i, is_fourier=is_fourier, basis=basis))
    end

    return fourier_info
end

"""Check if all bases are periodic Fourier"""
function all_periodic_fourier(fourier_info::Vector)
    return all(info.is_fourier for info in fourier_info)
end

"""
    Direct spectral inversion for periodic domains: ψ̂(k) = -ω̂(k)/|k|²
    Based on Tarang spectral Poisson inversion patterns.
    """
function streamfunction_spectral_invert(vorticity::ScalarField, apply_gauge::Bool=true)

    # A scaled field may still hold coefficients formed on its previous grid.
    _has_nonunit_arithmetic_scale(vorticity) && ensure_layout!(vorticity, :g)
    ensure_layout!(vorticity, :c)

    # Create streamfunction field
    streamfunction_field = _allocate_field_arithmetic_result(vorticity, vorticity.dtype, "streamfunction")
    psi = get_local_data(coeff_data!(streamfunction_field))
    omega = get_local_data(get_coeff_data(vorticity))
    k2 = get_local_data(compute_wavenumber_squared_grid(vorticity))
    # A periodic Poisson inversion chooses a zero constant coefficient. Every
    # nonzero frequency is invertible, including on very large physical domains.
    gauge = zero(eltype(psi))
    @. psi = ifelse(iszero(k2), gauge, -omega / k2)
    return streamfunction_field
end

"""
    Get 2D wavenumber grids for spectral operations.
    Returns properly scaled kx, ky grids.

    CRITICAL: For MPI/PencilArrays, uses global wavenumber indices with proper offsets.
    Each rank generates wavenumbers corresponding to its local portion of global spectrum.
    """
function get_2d_wavenumber_grids(field::ScalarField)

    data = coeff_data!(field)
    shape, ranges, _ = _coefficient_geometry(field, data)
    bundle = _field_transform_bundle(field)
    return ntuple(2) do axis
        basis = field.bases[axis]
        L = basis.meta.bounds[2] - basis.meta.bounds[1]
        modes = _axis_uses_rfft(bundle, axis) ? (0:shape[axis]-1) : FFTW.fftfreq(shape[axis], shape[axis])
        k = (2π / L) .* modes[ranges[axis]]
        axis == 1 ? reshape(k, :, 1) : reshape(k, 1, :)
    end
end

"""
    _get_global_coeff_shape_internal(field::ScalarField)

Internal helper to get global coefficient shape. Similar to _get_global_coeff_shape
but works with ScalarField directly.
"""
function _get_global_coeff_shape_internal(field::ScalarField)
    coeff = get_coeff_data(field)
    field.dist.size == 1 && return size(coeff)
    if field.dist.use_pencil_arrays
        return Tuple(PencilArrays.size_global(coeff))
    end
    return ntuple(d -> _coeff_axis_global_size(field, d), ndims(coeff))
end

"""
    _get_pencil_array_offsets_internal(field::ScalarField)

Internal helper to get PencilArray offsets. Similar to _get_pencil_array_offsets
but works with ScalarField directly.
"""
function _get_pencil_array_offsets_internal(field::ScalarField)
    coeff = get_coeff_data(field)
    field.dist.size == 1 && return ntuple(_ -> 0, ndims(coeff))
    if field.dist.use_pencil_arrays
        return map(r -> first(r) - 1, PencilArrays.range_local(coeff))
    end
    # Explicit transposes return coefficients to the unpermuted grid decomposition.
    shape = _get_global_coeff_shape_internal(field)
    return ntuple(d -> first(local_indices(field.dist, d, shape[d])) - 1, ndims(coeff))
end

# Represent the two highest polynomial coefficients using the two wall
# conditions. The remaining coefficients are the unknowns in a square Poisson
# system. Both the derivative and wall rows use the field's stored normalization.
function _streamfunction_wall_operator(basis::JacobiBasis, neumann::Bool)
    n = basis.meta.size
    if n <= 2
        # A linear or constant polynomial vanishing at both ends is zero.
        # With homogeneous Neumann walls only the constant survives.
        modes = Int(neumann)
        return Matrix{Float64}(I, n, modes), zeros(modes, modes)
    end
    low = 1:(n-2)
    wall = evaluate_stored_basis(basis, collect(basis.meta.bounds), 0:n-1)
    neumann && (wall = wall * spectral_derivative_matrix(basis, 1))
    extend = vcat(Matrix{Float64}(I, n-2, n-2), -(wall[:, n-1:n] \ wall[:, low]))
    lap = spectral_derivative_matrix(basis, 2)[low, :] * extend
    return extend, lap
end

# Rows are polynomial degrees and columns are uncoupled Fourier modes.
function _streamfunction_channel!(psi, omega, k, wall_basis, neumann)
    extend, lap = _streamfunction_wall_operator(wall_basis, neumann)
    isempty(lap) && return fill!(psi, 0)
    for (j, kj) in enumerate(k)
        # For the horizontal Neumann zero mode the constant is free. Choose
        # zero for that coefficient before applying the requested physical gauge.
        low = (neumann && iszero(kj) ? 2 : 1):size(lap, 1)
        modes = (lap[low, low] - kj^2 * I) \ omega[low, j]
        psi[:, j] = extend[:, low] * modes
    end
end

# With walls on both axes the tensor-product Laplacian gives a Sylvester
# equation Ax*U + U*Ayᵀ = F, solved using only the two 1D operators.
function _streamfunction_box(omega, bases, neumann)
    (ex, ax), (ey, ay) = map(b -> _streamfunction_wall_operator(b, neumann), bases)
    f = omega[axes(ax, 1), axes(ay, 1)]
    isempty(f) && return zeros(eltype(omega), size(omega))
    if neumann
        # The first column of each derivative operator vanishes for Neumann
        # walls. Solve all positive x degrees first, then the remaining y
        # degrees of the x-constant row. Only the joint constant is free.
        u = zeros(eltype(f), size(f))
        if size(ax, 1) > 1
            u[2:end, :] = sylvester(ax[2:end, 2:end], transpose(ay), -f[2:end, :])
        end
        if size(ay, 1) > 1
            rhs = f[1, 2:end] - transpose(u[2:end, 2:end]) * ax[1, 2:end]
            u[1, 2:end] = ay[2:end, 2:end] \ rhs
        end
    else
        u = sylvester(ax, transpose(ay), -f)
    end
    return ex * u * transpose(ey)
end

"""Solve the bounded streamfunction Poisson equation using the field's spectral bases."""
function streamfunction_bvp_solve(vorticity::ScalarField, bc_type::Symbol, apply_gauge::Bool=true)
    bc_type in (:periodic, :no_slip, :free_slip) || throw(ArgumentError("Unknown boundary condition: $bc_type"))
    bases = vorticity.bases
    length(bases) == 2 || throw(ArgumentError("The streamfunction requires a two-dimensional field"))
    all(is_fourier_basis, bases) && return streamfunction_spectral_invert(vorticity, apply_gauge)
    neumann = bc_type === :free_slip
    _has_nonunit_arithmetic_scale(vorticity) && ensure_layout!(vorticity, :g)
    source = coeff_data!(vorticity)
    shape, ranges, order = _coefficient_geometry(vorticity, source)
    local_modes = on_architecture(CPU(), get_local_data(source))
    logical = PermutedDimsArray(local_modes, Tuple(invperm(collect(order))))

    # Global polynomial coefficients are coupled. Replicate only when a wall
    # axis is split; Fourier-only decomposition can solve owned modes directly.
    coupled_split = any(i -> bases[i] isa JacobiBasis && length(ranges[i]) != shape[i], 1:2)
    if coupled_split
        omega = zeros(eltype(logical), shape)
        view(omega, ranges...) .= logical
        MPI.Allreduce!(omega, +, vorticity.dist.comm)
        owned = axes(omega)
    else
        omega = logical
        owned = ranges
    end
    fourier = findfirst(is_fourier_basis, bases)
    if fourier === nothing
        psi = _streamfunction_box(omega, bases, neumann)
    else
        wall_axis = 3 - fourier
        n = shape[fourier]
        full = !_axis_uses_rfft(_field_transform_bundle(vorticity), fourier)
        modes = full ? FFTW.fftfreq(n, n) : (0:n-1)
        a, b = bases[fourier].meta.bounds
        k = (2π / (b-a)) .* modes[owned[fourier]]
        psi = similar(omega)
        _streamfunction_channel!(PermutedDimsArray(psi, (wall_axis, fourier)),
                                 PermutedDimsArray(omega, (wall_axis, fourier)), k, bases[wall_axis], neumann)
    end

    result = _allocate_field_arithmetic_result(vorticity, vorticity.dtype, "streamfunction")
    destination = get_local_data(coeff_data!(result))
    slab = coupled_split ? view(psi, ranges...) : psi
    host_slab = Array{eltype(destination)}(PermutedDimsArray(slab, order))
    copyto!(destination, on_architecture(architecture(destination), host_slab))
    grid = grid_data!(result)
    if neumann && apply_gauge
        mean_value = evaluate(integrate(result, Tuple(vorticity.dist.coordsys[b.meta.element_label] for b in bases))) / volume(result.domain)
        get_local_data(grid) .-= convert(eltype(grid), mean_value)
    end
    return result
end

"""Return the bounded Poisson solution on the grid (legacy Jacobi solver entry point)."""
function streamfunction_jacobi_solve(vorticity::ScalarField, bc_type::Symbol, apply_gauge::Bool;
                                     max_iter::Int=1000, tolerance::Float64=1e-8)
    return grid_data!(streamfunction_bvp_solve(vorticity, bc_type, apply_gauge))
end

"""Apply boundary conditions to streamfunction"""
function apply_streamfunction_bc!(psi::Array{Float64, 2}, bc_type::Symbol)

    nx, ny = size(psi)

    if bc_type == :no_slip
        # No-slip: ψ = 0 on boundaries
        psi[1, :] .= 0.0      # Bottom
        psi[nx, :] .= 0.0     # Top
        psi[:, 1] .= 0.0      # Left
        psi[:, ny] .= 0.0     # Right

    elseif bc_type == :free_slip
        # Free-slip: ∂ψ/∂n = 0 on boundaries (approximate)
        psi[1, :] .= psi[2, :]        # Bottom
        psi[nx, :] .= psi[nx - 1, :]  # Top
        psi[:, 1] .= psi[:, 2]        # Left
        psi[:, ny] .= psi[:, ny - 1]  # Right

    elseif bc_type == :periodic
        # Periodic: handled naturally by spectral methods
        # No explicit boundary conditions needed

    else
        throw(ArgumentError("Unknown boundary condition: $bc_type"))
    end
end

"""
    Validate streamfunction by checking if it generates the correct velocity field.

    Uses the same sign convention as perp_grad / streamfunction (ω = ∇²ψ):
    u = -∂ψ/∂y, v = ∂ψ/∂x.
    """
function validate_streamfunction(velocity::VectorField, streamfunction::ScalarField; tolerance::Float64=1e-6)

    if velocity.coordsys.dim != 2
        return false
    end

    # Calculate velocity from streamfunction
    dpsi_dy = evaluate_differentiate(Differentiate(streamfunction, velocity.coordsys[2], 1), :g)
    dpsi_dx = evaluate_differentiate(Differentiate(streamfunction, velocity.coordsys[1], 1), :g)

    # Check u = -∂ψ/∂y  (perp_grad convention; u + ∂ψ/∂y = 0)
    ensure_layout!(velocity.components[1], :g)
    # `maximum` on a PencilArray is COLLECTIVE; reduce LOCAL storage (parent) so the
    # Allreduce below is the only collective (was a redundant double-reduce).
    u_error = maximum(abs.(parent(get_grid_data(velocity.components[1])) .+ parent(grid_data!(dpsi_dy))))

    # Check v = ∂ψ/∂x  (perp_grad convention; v - ∂ψ/∂x = 0)
    ensure_layout!(velocity.components[2], :g)
    v_error = maximum(abs.(parent(get_grid_data(velocity.components[2])) .- parent(grid_data!(dpsi_dx))))

    # MPI reduction for global error using field's communicator
    if MPI.Initialized()
        comm = velocity.components[1].dist.comm
        u_error = MPI.Allreduce(u_error, MPI.MAX, comm)
        v_error = MPI.Allreduce(v_error, MPI.MAX, comm)
    end

    max_error = max(u_error, v_error)
    is_valid = max_error < tolerance

    return (valid=is_valid, u_error=u_error, v_error=v_error, max_error=max_error)
end

"""Calculate velocity divergence ∇·u"""
function velocity_divergence(velocity::VectorField)

    divergence_op = divergence(velocity)
    return evaluate_operator(divergence_op)
end

# ============================================================================
# Surface Quasi-Geostrophic (SQG) Flow Tools
# ============================================================================

"""
    perp_grad(ψ::ScalarField)

Perpendicular gradient: ∇⊥ψ = (-∂ψ/∂y, ∂ψ/∂x)

Used in 2D flows to compute velocity from streamfunction: u = ∇⊥ψ

This gives a divergence-free velocity field: ∇·u = ∇·(∇⊥ψ) = 0

# Example
```julia
ψ = ScalarField(dist, "psi", bases, Float64)
u = perp_grad(ψ)  # Returns VectorField with u_x = -∂ψ/∂y, u_y = ∂ψ/∂x
```
"""
function perp_grad(ψ::ScalarField)
    # Get coordinates
    coords = ψ.dist.coordsys

    if length(ψ.bases) != 2
        throw(ArgumentError("perp_grad requires a 2D field"))
    end

    # Get coordinates via CoordinateSystem indexing
    coord1 = coords[1]  # x
    coord2 = coords[2]  # y

    # Create result vector field
    result = VectorField(ψ.dist, coords, "perp_grad_$(ψ.name)", ψ.bases, ψ.dtype)

    preset_scales!(result, ψ.scales)

    # u_x = -∂ψ/∂y (second coordinate)
    dpsi_dy = evaluate_differentiate(Differentiate(ψ, coord2, 1), :g)
    grid_data!(result.components[1]) .= -get_grid_data(dpsi_dy)

    # u_y = ∂ψ/∂x (first coordinate)
    dpsi_dx = evaluate_differentiate(Differentiate(ψ, coord1, 1), :g)
    grid_data!(result.components[2]) .= get_grid_data(dpsi_dx)

    return result
end

# Unicode alias for perpendicular gradient
const ∇⊥ = perp_grad

"""
    sqg_streamfunction(θ::ScalarField)

Compute SQG streamfunction from surface buoyancy:

    ψ = (-Δ)^(-1/2) θ

In spectral space: ψ̂(k) = θ̂(k) / |k|

This is the fundamental relation for Surface Quasi-Geostrophic dynamics.

# Example
```julia
θ = ScalarField(dist, "buoyancy", bases, Float64)
ψ = sqg_streamfunction(θ)
u = perp_grad(ψ)  # or u = ∇⊥(ψ)
```
"""
function sqg_streamfunction(θ::ScalarField)
    return evaluate_fractional_laplacian(FractionalLaplacian(θ, -0.5), :g)
end

"""
    sqg_velocity(θ::ScalarField)

Compute SQG velocity directly from surface buoyancy:

    u = ∇⊥ψ = ∇⊥(-Δ)^(-1/2) θ

This combines streamfunction inversion and perpendicular gradient in one step.

# Example
```julia
θ = ScalarField(dist, "buoyancy", bases, Float64)
u = sqg_velocity(θ)  # Directly get velocity from buoyancy
```
"""
function sqg_velocity(θ::ScalarField)
    ψ = sqg_streamfunction(θ)
    return perp_grad(ψ)
end

"""
    sqg_problem_setup(dist::Distributor, bases::Tuple; κ::Real=0.0, α::Real=0.5)

Set up an SQG initial value problem.

The SQG equation is:
    ∂θ/∂t + u·∇θ = κ(-Δ)^α θ

where:
- θ is the surface buoyancy/temperature
- u = ∇⊥(-Δ)^(-1/2)θ is the velocity
- κ is the dissipation coefficient
- α is the dissipation exponent (typically 1/2 for physical SQG)

# Arguments
- `dist`: Distributor for field allocation
- `bases`: Tuple of bases (should be 2D Fourier bases for SQG)
- `κ`: Dissipation coefficient (default: 0 for inviscid)
- `α`: Dissipation exponent (default: 0.5 for physical dissipation)

# Returns
Named tuple with:
- `problem`: InitialValueProblem problem object
- `θ`: Buoyancy field
- `u`: Velocity field (computed from θ)
- `ψ`: Streamfunction field (computed from θ)

# Example
```julia
coords = CartesianCoordinates("x", "y")
dist = Distributor(coords; mesh=(2, 2))
x_basis = RealFourier(coords["x"]; size=256, bounds=(0.0, 2π))
y_basis = RealFourier(coords["y"]; size=256, bounds=(0.0, 2π))

sqg = sqg_problem_setup(dist, (x_basis, y_basis); κ=1e-4, α=0.5)

# Set initial condition
    get_grid_data(sqg.θ) .= initial_buoyancy_field

# Solve with timestepper
solver = InitialValueSolver(sqg.problem, RK443())
```
"""
function sqg_problem_setup(dist::Distributor, bases::Tuple; κ::Real=0.0, α::Real=0.5)
    coords = dist.coordsys

    # Create fields
    θ = ScalarField(dist, "θ", bases, Float64)  # Buoyancy

    # Create InitialValueProblem
    problem = InitialValueProblem([θ])

    # Add parameters
    problem.parameters["κ"] = Float64(κ)
    problem.parameters["α"] = Float64(α)

    # The SQG equation: ∂θ/∂t + u·∇θ = κ(-Δ)^α θ
    # where u = ∇⊥(-Δ)^(-1/2)θ
    #
    # Note: The nonlinear term u·∇θ needs special handling because
    # u depends on θ through the streamfunction inversion.
    # This is typically handled in the timestepper's nonlinear evaluation.

    if κ > 0
        add_equation!(problem, "∂t(θ) = κ*fraclap(θ, α)")
    else
        add_equation!(problem, "∂t(θ) = 0")
    end

    # Note: The advection term -u·∇θ should be added to the RHS
    # as a nonlinear term evaluated at each timestep

    @info "SQG problem setup" κ=κ α=α bases=length(bases)
    @info "Use sqg_velocity(θ) to compute velocity from buoyancy at each timestep"

    return (
        problem = problem,
        θ = θ,
        compute_velocity = () -> sqg_velocity(θ),
        compute_streamfunction = () -> sqg_streamfunction(θ)
    )
end

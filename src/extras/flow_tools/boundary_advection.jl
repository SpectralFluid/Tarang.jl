# Boundary advection-diffusion helpers used by flow analysis tools.

# ============================================================================
# General Boundary Advection-Diffusion Framework
# ============================================================================

"""
    VelocitySource

Abstract type for specifying how boundary velocity is obtained.
"""
abstract type VelocitySource end

"""
    PrescribedVelocity <: VelocitySource

Velocity is prescribed externally (user sets values directly).
"""
struct PrescribedVelocity <: VelocitySource end

"""
    InteriorDerivedVelocity <: VelocitySource

Velocity derived from an interior field (e.g., u = ∇⊥ψ at surface).

# Fields
- `operator`: How to compute velocity from interior field (:perp_grad, :grad, :curl)
"""
struct InteriorDerivedVelocity <: VelocitySource
    operator::Symbol  # :perp_grad, :grad, :curl
end

"""
    SelfDerivedVelocity <: VelocitySource

Velocity derived from the boundary field itself (e.g., SQG: u = ∇⊥(-Δ)^(-1/2)θ).

# Fields
- `inversion_exponent`: Exponent for fractional Laplacian inversion (e.g., -0.5 for SQG)
- `use_perp_grad`: Whether to use perpendicular gradient (for 2D incompressible)
"""
struct SelfDerivedVelocity <: VelocitySource
    inversion_exponent::Float64
    use_perp_grad::Bool

    SelfDerivedVelocity(; inversion_exponent::Real=-0.5, use_perp_grad::Bool=true) =
        new(Float64(inversion_exponent), use_perp_grad)
end

"""
    DiffusionSpec

Specification for diffusion operator on the boundary.

# Fields
- `type`: Type of diffusion (:laplacian, :fractional, :hyperdiffusion, :none)
- `coefficient`: Diffusion coefficient κ
- `exponent`: Exponent α for fractional/hyper diffusion
- `implicit`: Whether to treat diffusion implicitly in timestepping
"""
struct DiffusionSpec
    type::Symbol
    coefficient::Float64
    exponent::Float64
    implicit::Bool

    function DiffusionSpec(;
        type::Symbol=:laplacian,
        coefficient::Real=0.0,
        exponent::Real=1.0,
        implicit::Bool=false
    )
        valid_types = (:laplacian, :fractional, :hyperdiffusion, :none)
        if !(type in valid_types)
            throw(ArgumentError("Diffusion type must be one of $valid_types"))
        end
        new(type, Float64(coefficient), Float64(exponent), implicit)
    end
end

"""
    BoundarySpec

Specification for a single boundary surface.

# Fields
- `name`: Identifier for this boundary (e.g., "bottom", "top")
- `dimension`: Coordinate dimension (:x, :y, :z)
- `position`: Position along that dimension
- `field_name`: Name for the boundary field
"""
struct BoundarySpec
    name::String
    dimension::Symbol
    position::Float64
    field_name::String

    BoundarySpec(name::String, dim::Symbol, pos::Real; field_name::String=name) =
        new(name, dim, Float64(pos), field_name)
end

"""
    BoundaryAdvectionDiffusion

General framework for solving advection-diffusion equations on domain boundaries,
optionally coupled to interior dynamics.

Solves equations of the form:
    ∂c/∂t + u·∇c = D(c) + S

where:
- c is the boundary scalar field
- u is the advection velocity (from various sources)
- D(c) is the diffusion operator (standard, fractional, or hyper)
- S is an optional source term

# Supported Configurations

1. **Standalone boundary dynamics** (like pure SQG):
   - Velocity derived from boundary field itself
   - No interior coupling

2. **Interior-coupled dynamics** (like full QG):
   - Boundary provides BC for interior problem
   - Velocity extracted from interior solution

3. **Prescribed velocity**:
   - User sets velocity externally each timestep
   - Useful for passive tracer advection

# Example
```julia
# Create SQG-like system
bad = boundary_advection_diffusion_setup(
    Lx=2π, Ly=2π,
    Nx=256, Ny=256,
    boundaries=[BoundarySpec("surface", :z, 0.0)],
    velocity_source=SelfDerivedVelocity(inversion_exponent=-0.5),
    diffusion=DiffusionSpec(type=:fractional, coefficient=1e-4, exponent=0.5)
)

# Set initial condition
get_grid_data(bad.fields["surface"]) .= initial_condition

# Time step
for i in 1:nsteps
    bad_step!(bad, dt)
end
```
"""
mutable struct BoundaryAdvectionDiffusion
    # Domain information
    dist::Distributor                           # Boundary distributor
    bases::Tuple                                # Basis functions
    coords::CartesianCoordinates               # Coordinate system

    # Boundaries (can have multiple, e.g., top and bottom)
    boundary_specs::Vector{BoundarySpec}

    # Fields on each boundary
    fields::Dict{String, ScalarField}

    # Velocity specification
    velocity_source::VelocitySource
    velocities::Dict{String, VectorField}

    # Diffusion specification
    diffusion::DiffusionSpec

    # Optional interior coupling
    interior_dist::Union{Nothing, Distributor}
    interior_field::Union{Nothing, ScalarField}
    interior_problem::Union{Nothing, LinearBoundaryValueProblem}
    interior_bases::Union{Nothing, Tuple}

    # Source terms (user-defined functions)
    source_terms::Dict{String, Function}

    # Auxiliary fields for computations
    work_fields::Dict{String, ScalarField}

    # Parameters
    params::Dict{String, Float64}

    # State
    time::Float64
    iteration::Int
    stage_buffers::Dict{Tuple{String,Symbol},AbstractArray}
end

function BoundaryAdvectionDiffusion(dist, bases, coords, boundaries, fields, velocity_source,
                                    velocities, diffusion, interior_dist, interior_field,
                                    interior_problem, interior_bases, sources, work_fields,
                                    params, time, iteration)
    return BoundaryAdvectionDiffusion(dist, bases, coords, boundaries, fields, velocity_source,
        velocities, diffusion, interior_dist, interior_field, interior_problem, interior_bases,
        sources, work_fields, params, time, iteration, Dict{Tuple{String,Symbol},AbstractArray}())
end

"""
    boundary_advection_diffusion_setup(;
        Lx, Ly,                          # Domain size
        Nx, Ny,                          # Resolution
        boundaries,                       # Vector{BoundarySpec}
        velocity_source,                  # VelocitySource
        diffusion=DiffusionSpec(),        # Diffusion specification
        interior_coupling=nothing,        # Optional interior coupling config
        mesh=(1,1),                       # MPI decomposition
        device=CPU(),                     # Execution architecture
        dtype                             # Defaults to the device's floating-point type
    )

Create a BoundaryAdvectionDiffusion system.

# Arguments
- `Lx, Ly`: Domain extent in x and y
- `Nx, Ny`: Grid resolution
- `boundaries`: Vector of BoundarySpec defining each boundary
- `velocity_source`: How to obtain advection velocity (VelocitySource subtype)
- `diffusion`: Diffusion specification (DiffusionSpec)
- `interior_coupling`: Optional named tuple for interior problem coupling
- `mesh`: MPI mesh decomposition
- `device`: Execution architecture (defaults to CPU)
- `dtype`: Floating point type for the selected device

# Returns
`BoundaryAdvectionDiffusion` struct ready for time-stepping

# Examples

## Pure SQG (self-derived velocity)
```julia
bad = boundary_advection_diffusion_setup(
    Lx=2π, Ly=2π, Nx=256, Ny=256,
    boundaries=[BoundarySpec("theta", :z, 0.0)],
    velocity_source=SelfDerivedVelocity(inversion_exponent=-0.5),
    diffusion=DiffusionSpec(type=:fractional, coefficient=1e-4, exponent=0.5)
)
```

## Passive tracer with prescribed velocity
```julia
bad = boundary_advection_diffusion_setup(
    Lx=2π, Ly=2π, Nx=128, Ny=128,
    boundaries=[BoundarySpec("concentration", :z, 0.0)],
    velocity_source=PrescribedVelocity(),
    diffusion=DiffusionSpec(type=:laplacian, coefficient=0.01)
)
# Set velocity externally
get_grid_data(bad.velocities["concentration"].components[1]) .= u_x
get_grid_data(bad.velocities["concentration"].components[2]) .= u_y
```

## With interior coupling (QG-like)
```julia
bad = boundary_advection_diffusion_setup(
    Lx=2π, Ly=2π, Nx=128, Ny=128,
    boundaries=[
        BoundarySpec("bottom", :z, 0.0),
        BoundarySpec("top", :z, 1.0)
    ],
    velocity_source=InteriorDerivedVelocity(:perp_grad),
    diffusion=DiffusionSpec(type=:fractional, coefficient=1e-4, exponent=0.5),
    interior_coupling=(
        Nz=32,
        H=1.0,
        equation="Δ(ψ) + S*∂z(∂z(ψ)) = q",
        params=Dict("S" => 0.01)
    )
)
```
"""
function boundary_advection_diffusion_setup(;
    Lx::Real, Ly::Real,
    Nx::Int, Ny::Int,
    boundaries::Vector{BoundarySpec},
    velocity_source::VelocitySource,
    diffusion::DiffusionSpec=DiffusionSpec(),
    interior_coupling::Union{Nothing, NamedTuple}=nothing,
    mesh::Tuple{Int,Int}=(1,1),
    device::AbstractArchitecture=CPU(),
    dtype::Type=_default_field_dtype(device)
)
    # Create 2D coordinates and distributor for boundaries
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords; mesh, dtype, device)

    # Create bases
    x_basis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, Float64(Lx)))
    y_basis = RealFourier(coords["y"]; size=Ny, bounds=(0.0, Float64(Ly)))
    bases = (x_basis, y_basis)

    # Create fields for each boundary
    fields = Dict{String, ScalarField}()
    velocities = Dict{String, VectorField}()
    work_fields = Dict{String, ScalarField}()

    for bspec in boundaries
        # Main field
        fields[bspec.name] = ScalarField(dist, bspec.field_name, bases, dtype)

        # Velocity field
        velocities[bspec.name] = VectorField(dist, coords, "u_$(bspec.name)", bases, dtype)

        # Work fields for RHS computation
        work_fields["rhs_$(bspec.name)"] = ScalarField(dist, "rhs_$(bspec.name)", bases, dtype)
        work_fields["dfdx_$(bspec.name)"] = ScalarField(dist, "dfdx_$(bspec.name)", bases, dtype)
        work_fields["dfdy_$(bspec.name)"] = ScalarField(dist, "dfdy_$(bspec.name)", bases, dtype)
    end

    # Handle interior coupling if specified
    interior_dist = nothing
    interior_field = nothing
    interior_problem = nothing
    interior_bases = nothing

    if interior_coupling !== nothing
        interior_dist, interior_field, interior_problem, interior_bases =
            setup_interior_coupling(coords, Lx, Ly, Nx, Ny, interior_coupling, mesh, dtype, device)
    end

    # Parameters dictionary
    params = Dict{String, Float64}(
        "Lx" => Float64(Lx),
        "Ly" => Float64(Ly),
        "κ" => diffusion.coefficient,
        "α" => diffusion.exponent
    )

    @info "BoundaryAdvectionDiffusion setup complete" n_boundaries=length(boundaries) velocity_source=typeof(velocity_source) diffusion=diffusion.type

    return BoundaryAdvectionDiffusion(
        dist, bases, coords,
        boundaries,
        fields,
        velocity_source, velocities,
        diffusion,
        interior_dist, interior_field, interior_problem, interior_bases,
        Dict{String, Function}(),  # source_terms
        work_fields,
        params,
        0.0,  # time
        0     # iteration
    )
end

"""
Set up interior coupling for boundary-interior problems.
"""
function setup_interior_coupling(
    coords_2d::CartesianCoordinates,
    Lx::Real, Ly::Real, Nx::Int, Ny::Int,
    config::NamedTuple,
    mesh_2d::Tuple{Int,Int},
    dtype::Type, device::AbstractArchitecture=CPU()
)
    Nz = get(config, :Nz, 32)
    H = get(config, :H, 1.0)

    # Create 3D coordinates and distributor
    coords_3d = CartesianCoordinates("x", "y", "z")
    dist_3d = Distributor(coords_3d; mesh=(mesh_2d..., 1), dtype, device)

    # Create 3D bases
    x_basis = RealFourier(coords_3d["x"]; size=Nx, bounds=(0.0, Float64(Lx)))
    y_basis = RealFourier(coords_3d["y"]; size=Ny, bounds=(0.0, Float64(Ly)))
    z_basis = ChebyshevT(coords_3d["z"]; size=Nz, bounds=(0.0, Float64(H)))
    bases_3d = (x_basis, y_basis, z_basis)

    # Create interior field (e.g., streamfunction)
    interior_field = ScalarField(dist_3d, "ψ", bases_3d, dtype)

    # Create LinearBoundaryValueProblem for interior
    interior_problem = LinearBoundaryValueProblem([interior_field])

    # Add parameters
    if haskey(config, :params)
        for (k, v) in config.params
            interior_problem.parameters[string(k)] = Float64(v)
        end
    end

    # Add equation if provided
    if haskey(config, :equation)
        add_equation!(interior_problem, config.equation)
    end

    return dist_3d, interior_field, interior_problem, bases_3d
end

"""
    bad_compute_velocity!(bad::BoundaryAdvectionDiffusion)

Compute advection velocities based on the velocity source type.
"""
function bad_compute_velocity!(bad::BoundaryAdvectionDiffusion)
    if isa(bad.velocity_source, PrescribedVelocity)
        # Velocity already set by user, nothing to do
        return

    elseif isa(bad.velocity_source, SelfDerivedVelocity)
        # Derive velocity from boundary field itself
        src = bad.velocity_source

        for bspec in bad.boundary_specs
            field = bad.fields[bspec.name]

            # Apply fractional Laplacian inversion
            if src.inversion_exponent != 0.0
                inverted = evaluate_fractional_laplacian(
                    FractionalLaplacian(field, src.inversion_exponent), :g
                )
            else
                inverted = field
            end

            # Compute velocity
            if src.use_perp_grad
                vel = perp_grad(inverted)
            else
                vel = evaluate_operator(grad(inverted))
            end

            # Copy to stored velocity
            ensure_layout!(bad.velocities[bspec.name].components[1], :g)
            ensure_layout!(bad.velocities[bspec.name].components[2], :g)
            ensure_layout!(vel.components[1], :g)
            ensure_layout!(vel.components[2], :g)

            get_grid_data(bad.velocities[bspec.name].components[1]) .= get_grid_data(vel.components[1])
            get_grid_data(bad.velocities[bspec.name].components[2]) .= get_grid_data(vel.components[2])
        end

    elseif isa(bad.velocity_source, InteriorDerivedVelocity)
        # Derive velocity from interior field
        if bad.interior_field === nothing
            throw(ArgumentError("InteriorDerivedVelocity requires interior coupling"))
        end

        src = bad.velocity_source

        for bspec in bad.boundary_specs
            # Extract interior field at boundary position
            surface_field = extract_surface(bad.interior_field, bspec.dimension, bspec.position)

            # Apply operator to get velocity
            if src.operator == :perp_grad
                vel = perp_grad(surface_field)
            elseif src.operator == :grad
                vel = evaluate_operator(grad(surface_field))
            elseif src.operator == :curl
                vel = evaluate_operator(curl(surface_field))
            else
                throw(ArgumentError("Unknown velocity operator: $(src.operator)"))
            end

            # Copy to stored velocity
            ensure_layout!(bad.velocities[bspec.name].components[1], :g)
            ensure_layout!(bad.velocities[bspec.name].components[2], :g)
            ensure_layout!(vel.components[1], :g)
            ensure_layout!(vel.components[2], :g)

            get_grid_data(bad.velocities[bspec.name].components[1]) .= get_grid_data(vel.components[1])
            get_grid_data(bad.velocities[bspec.name].components[2]) .= get_grid_data(vel.components[2])
        end
    end
end

# Transform one work field and share its spectrum between the two gradients.
# This preserves the caller's grid and avoids cloning it on each distributed axis.
function _boundary_gradients!(dx, dy, field)
    derivatives = (dx, dy)
    for derivative in derivatives
        derivative.scales == field.scales || preset_scales!(derivative, field.scales)
    end
    if field.dist.size == 1
        for (axis, derivative) in enumerate(derivatives)
            evaluate_fourier_derivative!(derivative, field, axis, 1, :g)
        end
    else
        copyto!(get_local_data(grid_data!(dx)), get_local_data(grid_data!(field)))
        cx = coeff_data!(dx)
        cy = get_coeff_data(dy)
        copyto!(get_local_data(cy), get_local_data(cx))
        dy.current_layout = :c
        bundle = _field_transform_bundle(field)
        for (axis, derivative) in enumerate(derivatives)
            _apply_spectral_derivative_distributed!(get_coeff_data(derivative), field.bases[axis],
                axis, 1, field.dist; uses_rfft=_axis_uses_rfft(bundle, axis),
                real_field=field.dtype <: Real)
            grid_data!(derivative)
        end
    end
    return nothing
end

"""
    bad_compute_rhs!(bad::BoundaryAdvectionDiffusion, boundary_name::String)

Compute the RHS of the advection-diffusion equation for a specific boundary:
    RHS = -u·∇c + D(c) + S
"""
function bad_compute_rhs!(bad::BoundaryAdvectionDiffusion, boundary_name::String)
    field = bad.fields[boundary_name]
    velocity = bad.velocities[boundary_name]
    rhs = bad.work_fields["rhs_$(boundary_name)"]

    ensure_layout!(field, :g)
    ensure_layout!(rhs, :g)

    dfdx = bad.work_fields["dfdx_$(boundary_name)"]
    dfdy = bad.work_fields["dfdy_$(boundary_name)"]
    _boundary_gradients!(dfdx, dfdy, field)

    ensure_layout!(velocity.components[1], :g)
    ensure_layout!(velocity.components[2], :g)
    ensure_layout!(dfdx, :g)
    ensure_layout!(dfdy, :g)

    # Advection term: -u·∇c
    get_grid_data(rhs) .= .-(get_grid_data(velocity.components[1]) .* get_grid_data(dfdx) .+
                    get_grid_data(velocity.components[2]) .* get_grid_data(dfdy))

    # Diffusion term. This boundary-advection module has only EXPLICIT timesteppers
    # (no implicit / operator-split solve exists anywhere), so `implicit=true` is
    # applied explicitly rather than SILENTLY DROPPED — the old `!implicit` guard
    # removed the diffusion entirely, leaving the field fully under-dissipated with
    # no error. Warn once so a stiff κ isn't integrated unstably without notice.
    if bad.diffusion.coefficient > 0
        if bad.diffusion.implicit
            @warn "DiffusionSpec(implicit=true) is not supported by the explicit " *
                  "boundary-advection timesteppers; treating diffusion EXPLICITLY. " *
                  "Reduce dt for stability, or use the main solver framework for a " *
                  "true implicit diffusion solve." maxlog=1
        end
        diff_term = compute_diffusion_term(bad, field)
        get_grid_data(rhs) .+= get_grid_data(diff_term)
    end

    # Source term (if defined)
    if haskey(bad.source_terms, boundary_name)
        source_func = bad.source_terms[boundary_name]
        source_data = source_func(bad, boundary_name)
        get_grid_data(rhs) .+= source_data
    end

    return rhs
end

"""
Compute diffusion term based on diffusion specification.
"""
function compute_diffusion_term(bad::BoundaryAdvectionDiffusion, field::ScalarField)
    κ = convert(real(field.dtype), bad.diffusion.coefficient)
    α = bad.diffusion.exponent

    result = ScalarField(bad.dist, "diff_term", bad.bases, field.dtype)
    ensure_layout!(result, :g)

    if bad.diffusion.type == :none || κ == 0.0
        fill!(get_grid_data(result), 0.0)

    elseif bad.diffusion.type == :laplacian
        # Standard Laplacian: κΔc
        lap_field = evaluate_operator(lap(field))
        get_grid_data(result) .= κ .* grid_data!(lap_field)

    elseif bad.diffusion.type == :fractional
        # Fractional Laplacian: κ(-Δ)^α c
        # Note: negative sign convention - dissipative for α > 0
        frac_lap = evaluate_fractional_laplacian(FractionalLaplacian(field, α), :g)
        get_grid_data(result) .= -κ .* grid_data!(frac_lap)

    elseif bad.diffusion.type == :hyperdiffusion
        # Hyperdiffusion: -κ(-Δ)^n c (n > 1)
        # Typically n = 2 gives -κΔ²c (biharmonic)
        frac_lap = evaluate_fractional_laplacian(FractionalLaplacian(field, α), :g)
        get_grid_data(result) .= -κ .* grid_data!(frac_lap)
    end

    return result
end

"""
    bad_step!(bad::BoundaryAdvectionDiffusion, dt::Real; timestepper=:RK4)

Advance the boundary advection-diffusion system by one timestep.

# Arguments
- `bad`: BoundaryAdvectionDiffusion system
- `dt`: Timestep size
- `timestepper`: Integration method (:Euler, :RK2, :RK4, :SSPRK3)
"""
function bad_step!(bad::BoundaryAdvectionDiffusion, dt::Real; timestepper::Symbol=:RK4)
    if timestepper == :Euler
        bad_step_euler!(bad, dt)
    elseif timestepper == :RK2
        bad_step_rk2!(bad, dt)
    elseif timestepper == :RK4
        bad_step_rk4!(bad, dt)
    elseif timestepper == :SSPRK3
        bad_step_ssprk3!(bad, dt)
    else
        throw(ArgumentError("Unknown timestepper: $timestepper"))
    end
    return bad.iteration
end

"""
Solve interior problem (LinearBoundaryValueProblem) with current boundary values as BCs.
"""
function bad_solve_interior!(bad::BoundaryAdvectionDiffusion)
    if bad.interior_problem === nothing
        return
    end

    # Update interior problem namespace with current boundary fields
    for bspec in bad.boundary_specs
        bad.interior_problem.namespace[bspec.field_name] = bad.fields[bspec.name]
    end

    # Solve LinearBoundaryValueProblem
    solver = BoundaryValueSolver(bad.interior_problem)
    solve!(solver)
end

# Evaluate every coupled boundary on one stage state before updating any field.
function _boundary_stage_rhs!(bad, stage_time)
    bad.time = stage_time
    bad_solve_interior!(bad)
    bad_compute_velocity!(bad)
    return map(bad.boundary_specs) do spec
        # A local source can fail after the transforms. Settle that boundary
        # before peers enter another transform or commit their stage.
        _collectively(bad.dist, "boundary advection RHS") do
            grid_data!(bad_compute_rhs!(bad, spec.name))
        end
    end
end

_boundary_grids(bad) = [grid_data!(bad.fields[spec.name]) for spec in bad.boundary_specs]

function _save_boundary_stage!(bad, stage, grids)
    return map(bad.boundary_specs, grids) do spec, grid
        key = (spec.name, stage)
        buf = get(bad.stage_buffers, key, nothing)
        if !(buf isa typeof(grid)) || size(buf) != size(grid)
            buf = bad.stage_buffers[key] = similar(grid)
        end
        copyto!(buf, grid)
    end
end

function _set_boundary_stage!(bad, initial, rhs, increment)
    for (grid, base, derivative) in zip(_boundary_grids(bad), initial, rhs)
        h = convert(real(eltype(grid)), increment)
        @. grid = base + h * derivative
    end
end

function _boundary_step!(advance!, bad, dt)
    t = bad.time
    initial = _save_boundary_stage!(bad, :initial, _boundary_grids(bad))
    try
        result = advance!(bad, dt, initial)
        bad.time = t + dt
        bad.iteration += 1
        return result
    catch err
        bad.time = t
        foreach(copyto!, _boundary_grids(bad), initial)
        rethrow()
    end
end

bad_step_euler!(bad::BoundaryAdvectionDiffusion, dt::Real) = _boundary_step!(_boundary_euler!, bad, dt)
bad_step_rk2!(bad::BoundaryAdvectionDiffusion, dt::Real) = _boundary_step!(_boundary_rk2!, bad, dt)
bad_step_rk4!(bad::BoundaryAdvectionDiffusion, dt::Real) = _boundary_step!(_boundary_rk4!, bad, dt)
"""Strong Stability Preserving RK3 (Shu-Osher form)"""
bad_step_ssprk3!(bad::BoundaryAdvectionDiffusion, dt::Real) = _boundary_step!(_boundary_ssprk3!, bad, dt)

function _boundary_euler!(bad, dt, initial)
    rhs = _boundary_stage_rhs!(bad, bad.time)
    _set_boundary_stage!(bad, initial, rhs, dt)
end

function _boundary_rk2!(bad, dt, initial)
    t = bad.time
    k1 = _boundary_stage_rhs!(bad, t)
    _set_boundary_stage!(bad, initial, k1, dt/2)
    k2 = _boundary_stage_rhs!(bad, t + dt/2)
    _set_boundary_stage!(bad, initial, k2, dt)
end

function _boundary_rk4!(bad, dt, initial)
    t = bad.time
    k1 = _save_boundary_stage!(bad, :k1, _boundary_stage_rhs!(bad, t))
    _set_boundary_stage!(bad, initial, k1, dt/2)
    k2 = _save_boundary_stage!(bad, :k2, _boundary_stage_rhs!(bad, t + dt/2))
    _set_boundary_stage!(bad, initial, k2, dt/2)
    k3 = _save_boundary_stage!(bad, :k3, _boundary_stage_rhs!(bad, t + dt/2))
    _set_boundary_stage!(bad, initial, k3, dt)
    k4 = _boundary_stage_rhs!(bad, t + dt)
    for (grid, base, a, b, c, d) in zip(_boundary_grids(bad), initial, k1, k2, k3, k4)
        h = convert(real(eltype(grid)), dt/6)
        @. grid = base + h * (a + 2b + 2c + d)
    end
end

function _boundary_ssprk3!(bad, dt, initial)
    t = bad.time
    _boundary_euler!(bad, dt, initial)
    for (stage_time, weight) in ((t + dt, 1/4), (t + dt/2, 2/3))
        rhs = _boundary_stage_rhs!(bad, stage_time)
        for (grid, base, derivative) in zip(_boundary_grids(bad), initial, rhs)
            w = convert(real(eltype(grid)), weight)
            h = convert(real(eltype(grid)), dt)
            @. grid = (1 - w) * base + w * (grid + h * derivative)
        end
    end
end

"""
    bad_add_source!(bad::BoundaryAdvectionDiffusion, boundary_name::String, source_func::Function)

Add a source term to a boundary equation.

The source function should have signature:
    source_func(bad::BoundaryAdvectionDiffusion, boundary_name::String) -> Array

# Example
```julia
# Add a Gaussian forcing
function my_source(bad, name)
    x, y = local_grids(bad.dist, bad.bases...)
    return 0.1 * exp.(-((x .- π).^2 .+ (y' .- π).^2) ./ 0.5)
end
bad_add_source!(bad, "surface", my_source)
```
"""
function bad_add_source!(bad::BoundaryAdvectionDiffusion, boundary_name::String, source_func::Function)
    bad.source_terms[boundary_name] = source_func
end

"""
    bad_energy(bad::BoundaryAdvectionDiffusion)

Compute total energy (L² norm) of all boundary fields.
"""
function bad_energy(bad::BoundaryAdvectionDiffusion)
    # CRITICAL FIX: Compute global mean correctly for MPI
    # Must reduce sums and counts separately, then divide
    total_sum_squared = 0.0
    total_count = 0

    for bspec in bad.boundary_specs
        field = bad.fields[bspec.name]
        data = grid_data!(field)
        # parent → LOCAL slab; sum(::PencilArray) is collective and would be
        # Allreduced again below (nprocs× inflation / non-Intel MPI error). No-op serial.
        total_sum_squared += sum(abs2, parent(data))
        total_count += length(parent(data))
    end

    if MPI.Initialized()
        # Use field's communicator, not COMM_WORLD
        comm = bad.fields[first(keys(bad.fields))].dist.comm
        if MPI.Comm_size(comm) > 1
            # Reduce sum and count globally, then compute mean
            global_sum = MPI.Allreduce(total_sum_squared, MPI.SUM, comm)
            global_count = MPI.Allreduce(total_count, MPI.SUM, comm)
            return global_sum / global_count
        end
    end

    return total_sum_squared / total_count
end

"""
    bad_enstrophy(bad::BoundaryAdvectionDiffusion, boundary_name::String)

Compute enstrophy (squared gradient) of a boundary field.
"""
function bad_enstrophy(bad::BoundaryAdvectionDiffusion, boundary_name::String)
    field = bad.fields[boundary_name]

    coord_x = bad.coords[1]
    coord_y = bad.coords[2]

    dfdx = evaluate_differentiate(Differentiate(field, coord_x, 1), :g)
    dfdy = evaluate_differentiate(Differentiate(field, coord_y, 1), :g)

    ensure_layout!(dfdx, :g)
    ensure_layout!(dfdy, :g)

    # CRITICAL FIX: Compute global mean correctly for MPI
    # Must reduce sums and counts separately, then divide
    data_x = get_grid_data(dfdx)
    data_y = get_grid_data(dfdy)
    # parent → LOCAL slabs (sum(::PencilArray) is collective → double-reduce; see bad_energy)
    local_sum = sum(abs2, parent(data_x)) + sum(abs2, parent(data_y))
    local_count = length(parent(data_x))

    if MPI.Initialized()
        # Use field's communicator, not COMM_WORLD
        comm = field.dist.comm
        if MPI.Comm_size(comm) > 1
            # Reduce sum and count globally, then compute mean
            global_sum = MPI.Allreduce(local_sum, MPI.SUM, comm)
            global_count = MPI.Allreduce(local_count, MPI.SUM, comm)
            return global_sum / global_count
        end
    end

    return local_sum / local_count
end

"""
    bad_max_velocity(bad::BoundaryAdvectionDiffusion)

Compute maximum velocity magnitude across all boundaries.
"""
function bad_max_velocity(bad::BoundaryAdvectionDiffusion)
    max_vel = 0.0

    for bspec in bad.boundary_specs
        vel = bad.velocities[bspec.name]
        ensure_layout!(vel.components[1], :g)

        vel_mag = sqrt.(get_grid_data(vel.components[1]).^2 .+ grid_data!(vel.components[2]).^2)
        # `maximum` on a PencilArray is COLLECTIVE; reduce LOCAL storage (parent) so
        # the Allreduce below is the only collective (was a redundant double-reduce).
        max_vel = max(max_vel, maximum(parent(vel_mag)))
    end

    if MPI.Initialized()
        # Use velocity field's communicator, not COMM_WORLD
        first_bspec = first(bad.boundary_specs)
        comm = bad.velocities[first_bspec.name].components[1].dist.comm
        max_vel = MPI.Allreduce(max_vel, MPI.MAX, comm)
    end

    return max_vel
end

"""
    bad_cfl_dt(bad::BoundaryAdvectionDiffusion; safety=0.5)

Compute CFL-limited timestep.
"""
function bad_cfl_dt(bad::BoundaryAdvectionDiffusion; safety::Float64=0.5)
    max_vel = bad_max_velocity(bad)

    if max_vel == 0.0
        return Inf
    end

    # Grid spacing
    Lx = bad.params["Lx"]
    Ly = bad.params["Ly"]
    Nx = bad.bases[1].meta.size
    Ny = bad.bases[2].meta.size

    dx = Lx / Nx
    dy = Ly / Ny
    dmin = min(dx, dy)

    return safety * dmin / max_vel
end

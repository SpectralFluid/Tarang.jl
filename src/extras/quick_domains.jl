"""
Quick domain creation utilities

Zero-boilerplate constructors for common domain configurations.
For full control, use `CartesianCoordinates`, `Distributor`, basis constructors,
and `Domain` directly.
"""

# ============================================================================
# Zero-Boilerplate API — one-line domain + field creation
# ============================================================================

"""
    PeriodicDomain(N...; L=ntuple(_->2π, length(N)), dtype=Float64, arch=CPU(), dealias=3/2)

Create a periodic Fourier domain with a single call. Returns a `Domain` with
all coordinates, distributor, and bases fully configured.

# Examples
```julia
# 2D periodic domain, 128×128, default [0,2π)²
domain = PeriodicDomain(128, 128)
u = VectorField(domain, "u")
p = ScalarField(domain, "p")

# 3D periodic domain, 64³, custom box size
domain = PeriodicDomain(64, 64, 64; L=(1.0, 1.0, 1.0))

# GPU
domain = PeriodicDomain(256, 256; device=GPU())
```
"""
function PeriodicDomain(N::Integer...; L=nothing,
                        device::Union{AbstractArchitecture, Nothing}=nothing,
                        arch::AbstractArchitecture=CPU(),
                        dtype::Type=_default_field_dtype(something(device, arch)), dealias::Real=3/2)
    arch = device !== nothing ? device : arch
    ndim = length(N)
    if ndim < 1 || ndim > 3
        throw(ArgumentError("PeriodicDomain supports 1D, 2D, or 3D (got $(ndim)D)"))
    end

    L_vals = L === nothing ? ntuple(_ -> 2π, ndim) : Tuple(L)
    if length(L_vals) != ndim
        throw(ArgumentError("Length of L=$(length(L_vals)) must match number of dimensions=$ndim"))
    end

    coord_names = ("x", "y", "z")[1:ndim]
    coords = CartesianCoordinates(coord_names...)
    dist = Distributor(coords; dtype=dtype, architecture=arch)

    bases = ntuple(ndim) do i
        RealFourier(coords[coord_names[i]]; size=Int(N[i]),
                    bounds=(0.0, Float64(L_vals[i])),
                    dealias=Float64(dealias), dtype=dtype)
    end

    return Domain(dist, bases)
end

"""
    ChebyshevDomain(N...; bounds=ntuple(_->(-1.0, 1.0), length(N)), dtype=Float64, arch=CPU())

Create a Chebyshev domain with a single call.

# Examples
```julia
# 1D Chebyshev on [-1, 1]
domain = ChebyshevDomain(64)

# 2D Chebyshev box
domain = ChebyshevDomain(64, 64; bounds=((0.0, 1.0), (0.0, 2.0)))
```
"""
function ChebyshevDomain(N::Integer...; bounds=nothing, arch::AbstractArchitecture=CPU(),
                         dtype::Type=_default_field_dtype(arch), dealias::Real=1.0)
    ndim = length(N)
    if ndim < 1 || ndim > 3
        throw(ArgumentError("ChebyshevDomain supports 1D, 2D, or 3D (got $(ndim)D)"))
    end

    bounds_vals = bounds === nothing ? ntuple(_ -> (-1.0, 1.0), ndim) : Tuple(bounds)

    coord_names = ("x", "y", "z")[1:ndim]
    coords = CartesianCoordinates(coord_names...)
    dist = Distributor(coords; dtype=dtype, architecture=arch)

    bases = ntuple(ndim) do i
        ChebyshevT(coords[coord_names[i]]; size=Int(N[i]),
                   bounds=Float64.(bounds_vals[i]),
                   dealias=Float64(dealias), dtype=dtype)
    end

    return Domain(dist, bases)
end

"""
    ChannelDomain(Nx, Nz; Lx=2π, Lz=2.0, dtype=Float64, arch=CPU(), dealias=3/2)

Create a 2D channel domain: periodic in x (Fourier), bounded in z (Chebyshev).
Common setup for Rayleigh-Bénard, Poiseuille flow, etc.

# Example
```julia
domain = ChannelDomain(256, 64; Lx=4.0, Lz=1.0)
u = VectorField(domain, "u")
T = ScalarField(domain, "T")
```
"""
function ChannelDomain(Nx::Integer, Nz::Integer; Lx::Real=2π, Lz::Real=2.0,
                       arch::AbstractArchitecture=CPU(), dtype::Type=_default_field_dtype(arch),
                       dealias::Real=3/2)
    coords = CartesianCoordinates("x", "z")
    dist = Distributor(coords; dtype=dtype, architecture=arch)

    x_basis = RealFourier(coords["x"]; size=Int(Nx), bounds=(0.0, Float64(Lx)),
                          dealias=Float64(dealias), dtype=dtype)
    z_basis = ChebyshevT(coords["z"]; size=Int(Nz), bounds=(0.0, Float64(Lz)),
                         dealias=Float64(dealias), dtype=dtype)

    return Domain(dist, (x_basis, z_basis))
end

"""
    ChannelDomain3D(Nx, Ny, Nz; Lx=4π, Ly=2π, Lz=2.0, ...)

Create a 3D channel periodic in x and y, with Chebyshev walls at `-Lz/2` and `Lz/2`.
"""
function ChannelDomain3D(Nx::Integer, Ny::Integer, Nz::Integer;
                         Lx::Real=4π, Ly::Real=2π, Lz::Real=2.0,
                         arch::AbstractArchitecture=CPU(), dtype::Type=_default_field_dtype(arch),
                         dealias::Real=3/2)
    half_height = Float64(Lz) / 2
    isfinite(half_height) && half_height > 0 || throw(ArgumentError("Lz must be positive and finite"))
    coords = CartesianCoordinates("x", "y", "z")
    dist = Distributor(coords; dtype=dtype, architecture=arch)

    x_basis = RealFourier(coords["x"]; size=Int(Nx), bounds=(0.0, Float64(Lx)),
                          dealias=Float64(dealias), dtype=dtype)
    y_basis = RealFourier(coords["y"]; size=Int(Ny), bounds=(0.0, Float64(Ly)),
                          dealias=Float64(dealias), dtype=dtype)
    z_basis = ChebyshevT(coords["z"]; size=Int(Nz), bounds=(-half_height, half_height),
                         dealias=Float64(dealias), dtype=dtype)

    return Domain(dist, (x_basis, y_basis, z_basis))
end

# Convenience field constructors that take Domain instead of (dist, bases) pair
"""
    ScalarField(domain::Domain, name::String; dtype=domain.dist.dtype)

Create a ScalarField directly from a Domain.
"""
ScalarField(domain::Domain, name::String; dtype::Type=domain.dist.dtype) =
    ScalarField(domain.dist, name, domain.bases, dtype)

"""
    VectorField(domain::Domain, name::String; dtype=domain.dist.dtype)

Create a VectorField directly from a Domain.
"""
VectorField(domain::Domain, name::String; dtype::Type=domain.dist.dtype) =
    VectorField(domain.dist, domain.dist.coordsys, name, domain.bases, dtype)

"""
    TensorField(domain::Domain, name::String; dtype=domain.dist.dtype)

Create a TensorField directly from a Domain.
"""
TensorField(domain::Domain, name::String; dtype::Type=domain.dist.dtype) =
    TensorField(domain.dist, domain.dist.coordsys, name, domain.bases, dtype)

# ============================================================================
# Auto-transforming data access
# ============================================================================

"""
    grid_data(field)

Return grid-space data, automatically transforming if needed.

This is the recommended way to access field data in grid space.
For raw access without transforming, use `get_grid_data(field)`.
For MPI-local data, use `field["g"]`.

# Examples
```julia
T = ScalarField(domain, "T")
data = grid_data(T)           # auto-transforms to grid space

u = VectorField(domain, "u")
ux, uz = grid_data(u)         # returns array of component data
```
"""
function grid_data(field::ScalarField)
    return grid_data!(field)
end

function grid_data(field::VectorField)
    for c in field.components
        ensure_layout!(c, :g)
    end
    return [get_grid_data(c) for c in field.components]
end

function grid_data(field::TensorField)
    for i in axes(field.components, 1), j in axes(field.components, 2)
        ensure_layout!(field.components[i,j], :g)
    end
    return [get_grid_data(field.components[i,j])
            for i in axes(field.components, 1), j in axes(field.components, 2)]
end

"""
    coeff_data(field)

Return coefficient-space data, automatically transforming if needed.

This is the recommended way to access field data in coefficient space.
For raw access without transforming, use `get_coeff_data(field)`.
For MPI-local data, use `field["c"]`.

# Examples
```julia
T = ScalarField(domain, "T")
coeffs = coeff_data(T)        # auto-transforms to coefficient space
```
"""
function coeff_data(field::ScalarField)
    return coeff_data!(field)
end

function coeff_data(field::VectorField)
    for c in field.components
        ensure_layout!(c, :c)
    end
    return [get_coeff_data(c) for c in field.components]
end

function coeff_data(field::TensorField)
    for i in axes(field.components, 1), j in axes(field.components, 2)
        ensure_layout!(field.components[i,j], :c)
    end
    return [get_coeff_data(field.components[i,j])
            for i in axes(field.components, 1), j in axes(field.components, 2)]
end

# ============================================================================
# Ergonomic initial condition setting
# ============================================================================

"""
    set!(field::ScalarField, f::Function)

Set field data from a function of grid coordinates.
The function should accept as many arguments as the domain has dimensions.

# Examples
```julia
set!(T, (x,) -> sin(x))                    # 1D
set!(T, (x, y) -> sin(x) * cos(y))         # 2D
set!(T, (x, y, z) -> exp(-x^2 - y^2 - z^2)) # 3D
```
"""
function set!(field::ScalarField, f::Function)
    grid = get_local_data(grid_data!(field))
    if isempty(field.bases)
        fill!(grid, field.dtype(f()))
        return field
    end
    coordinates = local_grids(field.dist, field.bases...; scales=field.scales, move_to_arch=false)
    grids = ntuple(length(coordinates)) do axis
        reshape(coordinates[axis], ntuple(i -> i == axis ? length(coordinates[axis]) : 1, length(coordinates)))
    end
    # User initializers can contain ordinary host Julia code. Upload their
    # completed local slab once, including on devices without Float64 arithmetic.
    data = field.dtype.(f.(grids...))
    copyto!(grid, data)
    return field
end

"""
    set!(field::ScalarField, value::Number)

Set all grid points to a constant value.
"""
function set!(field::ScalarField, value::Number)
    # fill! converts `value` to the storage eltype on the host; a broadcast would
    # send a Float64 into the kernel, which Metal cannot compile.
    fill!(grid_data!(field), value)
    return field
end

"""
    set!(field::VectorField, fs::Tuple{Vararg{Function}})

Set each component of a vector field from a tuple of functions.

# Example
```julia
set!(u, ((x,y) -> sin(y), (x,y) -> -sin(x)))  # 2D velocity
```
"""
function set!(field::VectorField, fs::Tuple{Vararg{Function}})
    if length(fs) != length(field.components)
        throw(ArgumentError("Expected $(length(field.components)) functions, got $(length(fs))"))
    end
    for (comp, f) in zip(field.components, fs)
        set!(comp, f)
    end
    return field
end

# ============================================================================
# Declarative callback helpers
# ============================================================================

"""
    on_interval(f, n::Integer)

Create a callback that fires every `n` iterations.

# Example
```julia
run!(solver; stop_time=10.0, callbacks=[
    on_interval(100) do solver
        @info "Step \$(solver.iteration), t=\$(solver.sim_time)"
    end
])
```
"""
on_interval(f::Function, n::Integer) = Pair(n, f)

"""
    on_sim_time(f, dt::Real)

Create a callback that fires every `dt` simulation time units.

# Example
```julia
run!(solver; stop_time=10.0, callbacks=[
    on_sim_time(0.5) do solver
        @info "t = \$(solver.sim_time)"
    end
])
```
"""
on_sim_time(f::Function, dt::Real) = Pair(Float64(dt), f)

# ============================================================================
# MPI convenience macros
# ============================================================================

"""
    @root_only expr

Execute `expr` only on MPI rank 0. Useful for printing, file I/O, etc.

# Example
```julia
@root_only @info "Simulation starting..."
@root_only begin
    println("Results: \$energy")
    save_data(output)
end
```
"""
macro root_only(expr)
    quote
        if !MPI.Initialized() || MPI.Comm_rank(MPI.COMM_WORLD) == 0
            $(esc(expr))
        end
    end
end

# ============================================================================
# Bulk parameter substitution
# ============================================================================

"""
    add_parameters!(problem; kwargs...)

Add multiple parameter substitutions at once.

# Example
```julia
# Instead of:
add_substitution!(problem, "nu", 1e-3)
add_substitution!(problem, "kappa", 1e-4)
add_substitution!(problem, "Ra", 1e6)

# Write:
add_parameters!(problem, nu=1e-3, kappa=1e-4, Ra=1e6)
```
"""
function add_parameters!(problem::Problem; kwargs...)
    for (name, value) in kwargs
        add_substitution!(problem, String(name), value; _internal=true)
    end
    return problem
end

# ============================================================================
# Boundary condition helpers
#
# These are the recommended high-level API for common boundary conditions.
# For custom BCs, use add_bc!(problem, bc) with a BC object, or spectral-style
# string syntax via add_bc!(problem, "u(z=0) = 0").
# ============================================================================

"""
    no_slip!(problem, field_name, coord, position)

No-slip wall: sets velocity to zero (Dirichlet BC).

# Example
```julia
no_slip!(problem, "u", "z", 0.0)   # u = 0 at z = 0
no_slip!(problem, "u", "z", Lz)    # u = 0 at z = Lz
```

See also: [`fixed_value!`](@ref), [`free_slip!`](@ref), [`add_bc!`](@ref)
"""
function no_slip!(problem::Problem, field_name::String, coord::String, position::Real)
    bc = dirichlet_bc(field_name, coord, Float64(position), 0.0)
    add_bc!(problem, bc)
    return bc
end

"""
    fixed_value!(problem, field_name, coord, position, value)

Fixed-value (Dirichlet) boundary condition.

# Example
```julia
fixed_value!(problem, "T", "z", 0.0, 1.0)   # T = 1 at z = 0 (hot)
fixed_value!(problem, "T", "z", Lz, 0.0)    # T = 0 at z = Lz (cold)
```

See also: [`no_slip!`](@ref), [`free_slip!`](@ref), [`insulating!`](@ref)
"""
function fixed_value!(problem::Problem, field_name::String, coord::String,
                      position::Real, value)
    bc = dirichlet_bc(field_name, coord, Float64(position), value)
    add_bc!(problem, bc)
    return bc
end

"""
    free_slip!(problem, field_name, coord, position)

Free-slip wall: zero normal derivative (Neumann BC).

For a vector field this applies to every component. Use `stress_free_bc` to
also impose zero normal velocity at an impermeable wall.

# Example
```julia
free_slip!(problem, "u", "z", 0.0)  # ∂u/∂z = 0 at z = 0
free_slip!(problem, "u", "z", Lz)   # ∂u/∂z = 0 at z = Lz
```

See also: [`no_slip!`](@ref), [`insulating!`](@ref), [`add_bc!`](@ref)
"""
function free_slip!(problem::Problem, field_name::String, coord::String, position::Real)
    bc = neumann_bc(field_name, coord, Float64(position), 0.0)
    add_bc!(problem, bc)
    return bc
end

"""
    insulating!(problem, field_name, coord, position)

Insulating wall: zero normal flux (Neumann BC) for a scalar field.

# Example
```julia
insulating!(problem, "T", "z", 0.0)  # ∂T/∂z = 0 at z = 0
insulating!(problem, "T", "z", Lz)   # ∂T/∂z = 0 at z = Lz
```

See also: [`fixed_value!`](@ref), [`free_slip!`](@ref), [`add_bc!`](@ref)
"""
function insulating!(problem::Problem, field_name::String, coord::String, position::Real)
    bc = neumann_bc(field_name, coord, Float64(position), 0.0)
    add_bc!(problem, bc)
    return bc
end

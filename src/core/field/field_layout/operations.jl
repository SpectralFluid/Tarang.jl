"""
    Field layout operations

This file contains random-fill helpers, integration, and the VectorField /
TensorField convenience accessors that sit on top of layout-aware storage.
"""

# Field operations
"""
    fill_random!(field, layout="g"; seed=nothing, distribution="normal", scale=1.0, reproducible=true)

Fill field with random data in the specified layout.
Follows fill_random API for familiar usage.

# Arguments
- `field`: ScalarField or VectorField to fill
- `layout`: Layout to fill ("g" for grid, "c" for coefficient)
- `seed`: Random seed for reproducibility (optional)
- `distribution`: Distribution type - "normal", "uniform", or "standard_normal"
- `scale`: Scale factor to multiply random values
- `reproducible`: If true (default), generates identical global random field regardless
  of MPI decomposition. Each grid point gets a deterministic random value based on its
  global index. Seeded vector components draw from disjoint counters. If false,
  uses rank-local seeding (faster but MPI-dependent).

A complex `"normal"` fill has unit total variance (each component N(0, 1/2)), as
`randn(ComplexF64)`. With `reproducible=false`, `seed` seeds the host RNG and, for a
GPU field, the device RNG that `randn!`/`rand!` draw from there, so a seeded run
repeats on the same architecture. In either mode the same seed gives DIFFERENT
values on CPU and GPU: the two use different generators.

# Example
```julia
# Fill with reproducible random noise (same result with 1 or 4 MPI ranks)
fill_random!(b, "g"; seed=42, distribution="normal", scale=1e-3)

# Fill with rank-local random noise (faster, but result varies with MPI configuration)
fill_random!(b, "g"; seed=42, distribution="normal", scale=1e-3, reproducible=false)
```
"""
function fill_random!(field::ScalarField, layout::String="g";
                      seed::Union{Int, Nothing}=nothing,
                      distribution::String="normal",
                      scale::Real=1.0,
                      reproducible::Bool=true)
    return _fill_random!(field, layout, seed, distribution, scale, reproducible, (0, 1))
end

function _fill_random!(field::ScalarField, layout::String, seed, distribution::String,
                       scale::Real, reproducible::Bool, stream::Tuple{Int,Int})
    ensure_layout!(field, Symbol(layout))
    data = layout == "g" ? get_grid_data(field) : get_coeff_data(field)

    if seed !== nothing && reproducible
        # Reproducible mode: global index-based seeding — produces identical results
        # regardless of MPI decomposition, INCLUDING np=1 (must use the SAME algorithm
        # as np>1, else the serial result diverges from the distributed one).
        _fill_random_reproducible!(data, field, layout, seed, distribution, scale, stream)
    else
        # Each rank and vector component has its own repeatable local stream.
        if seed !== nothing
            local_seed = seed + _field_random_counter(field.dist.rank, stream) * 1000003
            Random.seed!(local_seed)
            # `Random.seed!` reaches only the host RNG; a device array draws from
            # the backend's own generator.
            _seed_device_rng!(field.dist.architecture, local_seed)
        end
        _fill_random_local!(data, distribution, scale)
    end

    return field
end

# Rank-local draw from the array's own generator (the backend RNG for device
# arrays). Constants use the widest precision the device supports, so CPU and
# CUDA results are unchanged and a Float32-only device (Metal) never receives a
# Float64 kernel argument.
function _fill_random_local!(data::AbstractArray, distribution::String, scale::Real)
    W = _widest_real_type(data)
    if distribution == "normal" || distribution == "standard_normal"
        _randn_device!(data)
    elseif distribution == "uniform"
        rand!(data)
        center = eltype(data) <: Complex ? complex(W(0.5), W(0.5)) : W(0.5)
        data .= (data .- center) .* W(2)
    else
        throw(ArgumentError("Unknown distribution: $distribution. Use 'normal' or 'uniform'."))
    end
    data .*= W(scale)
    return data
end

"""
    _randn_device!(data)

`randn!` for field storage. A backend whose library lacks complex normals
(rocRAND) adds a method that draws the real and imaginary parts separately.
"""
_randn_device!(data::AbstractArray) = randn!(data)

@inline function _splitmix64(x::UInt64)
    z = x + UInt64(0x9e3779b97f4a7c15)
    z = xor(z, z >> 30) * UInt64(0xbf58476d1ce4e5b9)
    z = xor(z, z >> 27) * UInt64(0x94d049bb133111eb)
    return xor(z, z >> 31)
end

# Retain the seeded Float32/Float64 sequences. Float16 can represent the
# leading eleven random bits and their scale exactly, including zero.
@inline _uniform_from_bits(bits::UInt64, ::Type{Float16}) = Float16(bits >> 53) * Float16(0x1p-11)
@inline _uniform_from_bits(bits::UInt64, ::Type{T}) where T = T(bits >> 11) * T(0x1p-53)

@inline function _field_random_uniform(seed::UInt64, counter::UInt64, ::Type{T}) where T
    return _uniform_from_bits(_splitmix64(xor(seed, counter)), T)
end

# Interleave vector counters to keep them disjoint, even for grids of different sizes.
@inline _field_random_counter(global_index, stream) = global_index * stream[2] + stream[1]

@kernel function _fill_reproducible_random_kernel!(data, seed::UInt64,
                                                     offsets, global_sizes,
                                                     normal::Bool, scale, stream)
    i = @index(Global, Linear)
    if i <= length(data)
        linear_local = i - 1
        remainder = linear_local
        global_linear = 0
        stride = 1
        for dim in 1:ndims(data)
            local_coord = remainder % size(data, dim)
            remainder ÷= size(data, dim)
            global_linear += (local_coord + offsets[dim]) * stride
            stride *= global_sizes[dim]
        end

        ET = eltype(data)
        RT = typeof(real(zero(ET)))
        counter = UInt64(_field_random_counter(global_linear, stream) + 1)
        u1 = _field_random_uniform(seed, 2counter - 1, RT)
        u2 = _field_random_uniform(seed, 2counter, RT)
        if normal
            # Box–Muller. A complex normal has unit TOTAL variance, each component
            # N(0, 1/2), like `randn(ComplexF64)` on the host path; the radius
            # therefore uses -log(u1) for complex storage, not the real -2log(u1),
            # which gave E|c|² = 2.
            log_u1 = log(max(u1, eps(RT)))
            if ET <: Complex
                radius = sqrt(-log_u1)
                re = radius * cos(RT(2π) * u2)
                imv = radius * sin(RT(2π) * u2)
                @inbounds data[i] = ET(re, imv) * scale
            else
                radius = sqrt(-RT(2) * log_u1)
                re = radius * cos(RT(2π) * u2)
                @inbounds data[i] = re * scale
            end
        else
            re = RT(2) * u1 - one(RT)
            if ET <: Complex
                imv = RT(2) * u2 - one(RT)
                @inbounds data[i] = ET(re, imv) * scale
            else
                @inbounds data[i] = re * scale
            end
        end
    end
end

function _fill_random_reproducible_device!(arch::AbstractArchitecture,
                                            data::AbstractArray, seed::Int,
                                            offsets::Tuple, global_sizes::Tuple,
                                            distribution::String, scale::Real,
                                            stream::Tuple{Int,Int}=(0, 1))
    normal = distribution == "normal" || distribution == "standard_normal"
    (normal || distribution == "uniform") || throw(ArgumentError(
        "Unknown distribution: $distribution. Use 'normal' or 'uniform'."))
    seed_bits = reinterpret(UInt64, Int64(seed))
    _enqueue_kernel!(arch, _fill_reproducible_random_kernel!, data, seed_bits,
            offsets, global_sizes, normal, eltype(data)(scale), stream;
            ndrange=length(data))
    return data
end

"""Fill a scalar field from global indices, independently of MPI decomposition."""
function _fill_random_reproducible!(data::AbstractArray, field::ScalarField,
                                    layout::String, seed::Int,
                                    distribution::String, scale::Real,
                                    stream::Tuple{Int,Int}=(0, 1))
    dist = field.dist

    # Get global shape from domain
    if field.domain === nothing
        # No domain info - fall back to standard random fill
        component_seed = seed + stream[1] * 1000003
        Random.seed!(component_seed)
        _seed_device_rng!(dist.architecture, component_seed)
        _fill_random_local!(data, distribution, scale)
        return
    end

    local_size = size(data)
    ndims_data = ndims(data)

    # The offsets and global sizes must describe THE ARRAY BEING FILLED, not
    # the unscaled grid: a coeff-layout fill lives on a different pencil (other
    # decomposed axis, rfft-halved first Fourier axis, permuted storage) and a
    # scaled grid has a different global shape. Using the grid pencil for both
    # made "c"/scaled fills decomposition-DEPENDENT — the one property this
    # mode exists to guarantee.
    if data isa PencilArrays.PencilArray
        # The pencil knows its own LOGICAL global geometry, whatever the
        # layout, scale, or permutation. Logical CartesianIndex access below
        # handles permuted storage correctly.
        ax = PencilArrays.range_local(data)
        global_offsets = ntuple(d -> first(ax[d]) - 1, ndims_data)
        global_sizes = PencilArrays.size_global(data)
    elseif dist.size <= 1
        # Serial: the local array IS the global array, for every layout and
        # scale factor.
        global_offsets = ntuple(_ -> 0, ndims_data)
        global_sizes = local_size
    else
        if layout == "c"
            global_sizes, ranges, _ = _coefficient_geometry(field, data)
        else
            global_sizes = get_scaled_shape(field)
            ranges = ntuple(d -> local_indices(dist, d, global_sizes[d]), ndims_data)
        end
        global_offsets = map(r -> first(r) - 1, ranges)
    end

    # Host vs device is resolved by dispatch on the architecture, not by an
    # `is_gpu` branch: a GPU distributor with no device implementation raises a
    # MethodError here instead of falling through to the host method.
    return _fill_random_global_indexed!(dist.architecture, data, seed,
                                        global_offsets, global_sizes,
                                        distribution, scale, stream)
end

function _fill_random_global_indexed!(arch::GPU, data::AbstractArray, seed::Int,
                                      global_offsets::Tuple, global_sizes::Tuple,
                                      distribution::String, scale::Real,
                                      stream::Tuple{Int,Int}=(0, 1))
    _fill_random_reproducible_device!(arch, data, seed, global_offsets,
                                      global_sizes, distribution, scale, stream)
    return nothing
end

function _fill_random_global_indexed!(::CPU, cpu_data::AbstractArray, seed::Int,
                                      global_offsets::Tuple, global_sizes::Tuple,
                                      distribution::String, scale::Real,
                                      stream::Tuple{Int,Int}=(0, 1))
    ndims_data = ndims(cpu_data)

    # Fill each point using deterministic RNG based on global index
    for I in CartesianIndices(cpu_data)
        # Compute global linear index using column-major ordering
        global_idx = 0
        stride = 1
        for dim in 1:ndims_data
            global_coord = I[dim] + global_offsets[dim] - 1  # 0-based global coordinate
            global_idx += global_coord * stride
            stride *= global_sizes[dim]
        end

        # Use deterministic seed for this point
        point_seed = seed + _field_random_counter(global_idx, stream)
        Random.seed!(point_seed)

        T = eltype(cpu_data)
        if distribution == "normal" || distribution == "standard_normal"
            # `randn(T)` supplies both components for complex storage. Assigning
            # one real draw, as before, silently left every imaginary part zero.
            cpu_data[I] = T <: Complex ? randn(T) * scale : randn() * scale
        elseif distribution == "uniform"
            if T <: Complex
                cpu_data[I] = T(rand() - 0.5, rand() - 0.5) * (2.0 * scale)
            else
                cpu_data[I] = (rand() - 0.5) * 2.0 * scale
            end
        else
            throw(ArgumentError("Unknown distribution: $distribution. Use 'normal' or 'uniform'."))
        end
    end

end

function fill_random!(field::VectorField, layout::String="g";
                      seed::Union{Int, Nothing}=nothing,
                      distribution::String="normal",
                      scale::Real=1.0,
                      reproducible::Bool=true)
    for (i, component) in enumerate(field.components)
        stream = (i - 1, length(field.components))
        _fill_random!(component, layout, seed, distribution, scale, reproducible, stream)
    end
    return field
end

"""
Integrate a field over the specified axes (default: all axes → a scalar).

Delegates to the operator-path `integrate`/`evaluate_integrate`, which applies the
basis quadrature weights to each rank's LOCAL slab and reduces collectively across
MPI ranks. The previous direct implementation multiplied a per-rank local slab by
GLOBAL-length weight vectors (DimensionMismatch on decomposed axes) and never
reduced across ranks (each rank returned only its partial sum), and returned a
1×1×… array instead of a scalar for full integration.
"""
# `axes` is constrained to axis specifiers (Colon / integer indices) ONLY. Without
# this, the untyped `axes` also matched a `Coordinate`/`CartesianCoordinates`, making
# `integrate(field, coord)` ambiguous with the operator-path `integrate(::Operand, ::Coordinate)`
# (constructors.jl) — neither method is more specific (ScalarField wins arg 1, Coordinate
# wins arg 2). Constraining the type routes Coordinate/coordsys calls to the operator path.
function integrate(field::ScalarField,
                   axes::Union{Colon,Integer,AbstractVector{<:Integer},Tuple{Vararg{Integer}}}=:)
    if field.domain === nothing
        return 0.0
    end

    coords_all = map(b -> b.meta.coordsys[b.meta.element_label], field.bases)
    sel = if axes === Colon()
        coords_all
    else
        tuple((coords_all[i] for i in axes)...)
    end
    # Build the lazy Integrate operator directly (constructing it via the 2-arg
    # `integrate` would be ambiguous with this very method); evaluate_integrate
    # performs the MPI-correct weighted reduction over each rank's local slab.
    # Returns a scalar for full integration, or a ScalarField over the remaining
    # axes for partial integration.
    result = evaluate_integrate(Integrate(field, sel), :g)
    ensure_layout!(field, :g)   # restore the input field to grid layout (post-condition)
    return result
end

# Vector field operations
"""Get component field"""
function Base.getindex(field::VectorField, i::Int)
    return field.components[i]
end

"""Set component field"""
function Base.setindex!(field::VectorField, value, i::Int)
    field.components[i] = value
end

"""Get all components in specified layout"""
function Base.getindex(field::VectorField, layout::String)
    return [comp[layout] for comp in field.components]
end

"""
    Base.getproperty(field::VectorField, name::Symbol)

Access vector field components by coordinate name.

# Examples
```julia
u = VectorField(domain, "u")   # 2D field with coordinates (x, z)
u.x                             # first component (same as u[1] or u.components[1])
u.z                             # second component
```
"""
function Base.getproperty(field::VectorField, name::Symbol)
    if hasfield(typeof(field), name)
        return getfield(field, name)
    end
    # Look up coordinate name in coordsys
    cs = getfield(field, :coordsys)
    for (i, cname) in enumerate(cs.names)
        if Symbol(cname) == name
            return getfield(field, :components)[i]
        end
    end
    throw(ArgumentError(
        "VectorField '$(getfield(field, :name))' has no component '$name'. " *
        "Available components: $(join(cs.names, ", "))"))
end

function Base.propertynames(field::VectorField, private::Bool=false)
    coord_syms = Symbol.(getfield(field, :coordsys).names)
    if private
        return (fieldnames(typeof(field))..., coord_syms...)
    else
        return (fieldnames(typeof(field))..., coord_syms...)
    end
end

# Tensor field operations  
"""Get tensor component"""
function Base.getindex(field::TensorField, i::Int, j::Int)
    return field.components[i, j]
end

"""Set tensor component"""
function Base.setindex!(field::TensorField, value, i::Int, j::Int)
    field.components[i, j] = value
end

# Static name for temporary arithmetic fields — avoids string allocation per operation

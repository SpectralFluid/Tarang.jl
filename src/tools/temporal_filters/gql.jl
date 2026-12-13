# GQL spectral decomposition and combined GQL + wave-mean helpers.

# ============================================================================
# Generalized Quasi-Linear (GQL) Wavenumber Decomposition
# ============================================================================

"""
    GQLDecomposition

Split a Fourier spectrum by zonal wavenumber for the generalized quasi-linear
(GQL) approximation. The low group (`large`) contains all modes with |kₓ| ≤ Λ.
The high group (`small`) contains the rest. The split retains all kᵧ and k_z
at each kₓ.

At Λ = 0 the low group is the average along the first dimension (QL).
At Λ = Inf it contains the entire field (fully nonlinear limit).

For a quadratic term B(f, f), split f = L + H with `decompose!`. Use
`project_large!` on the spectrum of B(L, L) + B(H, H) and `project_small!`
on the spectrum of B(L, H) + B(H, L). The caller computes these products
and applies the projections when evaluating the right-hand side.

See [Marston, Chini and Tobias (2016)](https://doi.org/10.1103/PhysRevLett.116.214501).
"""
mutable struct GQLDecomposition{T<:AbstractFloat, N, AMask<:AbstractArray{Bool, N}, AComplex<:AbstractArray{Complex{T}, N}}
    # Cutoff wavenumber
    Λ::T

    # Wavenumber arrays (stored on CPU for wavenumber lookups)
    kx::Vector{T}
    ky::Vector{T}

    # Precomputed mask: true for |kₓ| ≤ Λ (large scale)
    large_scale_mask::AMask

    # Work arrays for decomposition (spectral space, complex)
    f_large::AComplex
    f_small::AComplex

    # Grid info
    field_size::NTuple{N, Int}
    spectral_size::NTuple{N, Int}  # Size after rfft
end

"""
    GQLDecomposition(field_size, domain_size; Λ, array_like=nothing, dtype)

Create a zonal wavenumber mask and work arrays for `rfft(f)`.

- `field_size` is the physical size of a real 1D, 2D or 3D field.
- `domain_size` gives the periodic lengths `(Lx,)` in 1D or `(Lx, Ly)`
  in 2D and 3D. Only `Lx` affects the split.
- `Λ` is the inclusive cutoff in angular wavenumber units. The stored
  first-axis wavenumbers are `2π*m/Lx` for `m = 0:Nx÷2`.
- `array_like` is an optional prototype for allocating work arrays on the
  same device. The real `dtype` defaults to the precision of a floating-point
  prototype, or `Float64` without one.

```julia
using Tarang, FFTW

f = rand(64, 64)
gql = GQLDecomposition(size(f), (2π, 2π); Λ=2)
lo, hi = decompose!(gql, rfft(f))
@assert irfft(lo + hi, size(f, 1)) ≈ f
```
"""
function GQLDecomposition(
    field_size::NTuple{N, Int},
    domain_size::NTuple{M, Real};
    Λ::Real,
    array_like::Union{AbstractArray, Nothing} = nothing,
    dtype::Type{T} = _filter_dtype(array_like)
) where {T<:AbstractFloat, N, M}

    # Validate domain_size dimensions
    # For N=1: need M >= 1 (Lx)
    # For N=2: need M >= 2 (Lx, Ly)
    # For N=3: need M >= 2 (Lx, Ly) - only Lx affects the cutoff
    if N >= 2 && M < 2
        throw(ArgumentError("For $(N)D fields, domain_size must have at least 2 elements (Lx, Ly), got $M"))
    end
    if N == 1 && M < 1
        throw(ArgumentError("For 1D fields, domain_size must have at least 1 element (Lx), got $M"))
    end

    # Compute wavenumber arrays for horizontal dimensions
    # Assuming rfft along first dimension
    Nx = field_size[1]
    Lx = T(domain_size[1])

    # For rfft: kx = [0, 1, 2, ..., Nx/2] * 2π/Lx
    nkx = Nx ÷ 2 + 1
    kx = T[(2π / Lx) * i for i in 0:nkx-1]

    # For second dimension (if exists): full FFT wavenumbers
    if N >= 2 && M >= 2
        Ny = field_size[2]
        Ly = T(domain_size[2])
        # ky = [0, 1, ..., Ny/2, -Ny/2+1, ..., -1] * 2π/Ly
        ky = zeros(T, Ny)
        for j in 0:Ny-1
            if j <= Ny ÷ 2
                ky[j+1] = (2π / Ly) * j
            else
                ky[j+1] = (2π / Ly) * (j - Ny)
            end
        end
    else
        ky = T[0]
    end

    # Spectral size (after rfft along first dim)
    spectral_size = if N == 2
        (nkx, field_size[2])
    elseif N == 3
        (nkx, field_size[2], field_size[3])
    else
        (nkx,)
    end

    # Build the low-mode mask on the CPU using |kₓ| ≤ Λ.
    Λ_T = T(Λ)
    large_scale_mask_cpu = zeros(Bool, spectral_size...)

    if N == 1
        for i in 1:nkx
            k_mag = abs(kx[i])
            large_scale_mask_cpu[i] = (k_mag <= Λ_T)
        end
    elseif N == 2
        # At Λ = 0 the low group is the entire kₓ = 0 column.
        Ny = field_size[2]
        for j in 1:Ny, i in 1:nkx
            large_scale_mask_cpu[i, j] = (abs(kx[i]) <= Λ_T)
        end
    elseif N == 3
        Ny = field_size[2]
        Nz = field_size[3]
        # 3D: zonal cutoff on kₓ only (full kᵧ, k_z retained).
        for k in 1:Nz, j in 1:Ny, i in 1:nkx
            large_scale_mask_cpu[i, j, k] = (abs(kx[i]) <= Λ_T)
        end
    end

    # Allocate work arrays (GPU-compatible if array_like provided)
    if array_like === nothing
        # CPU arrays
        large_scale_mask = large_scale_mask_cpu
        f_large = zeros(Complex{T}, spectral_size...)
        f_small = zeros(Complex{T}, spectral_size...)
    else
        # Match array type (GPU-compatible)
        # Copy mask to GPU
        large_scale_mask = similar(array_like, Bool, spectral_size...)
        copyto!(large_scale_mask, large_scale_mask_cpu)
        f_large = similar_zeros(array_like, Complex{T}, spectral_size...)
        f_small = similar_zeros(array_like, Complex{T}, spectral_size...)
    end

    GQLDecomposition{T, N, typeof(large_scale_mask), typeof(f_large)}(
        Λ_T,
        kx, ky,
        large_scale_mask,
        f_large, f_small,
        field_size,
        spectral_size
    )
end

"""
    decompose!(gql::GQLDecomposition, f_hat) -> (f_large, f_small)

Split `f_hat = rfft(f)` into low (|kₓ| ≤ Λ) and high (|kₓ| > Λ) spectra,
leaving the input unchanged. Both results share storage with `gql`. Copy
them before calling `decompose!` again on the same object.
"""
function decompose!(gql::GQLDecomposition{T, N, AMask, AComplex}, f_hat::AbstractArray{Complex{T}, N}) where {T, N, AMask, AComplex}
    mask = gql.large_scale_mask
    z = zero(Complex{T})

    # GPU-compatible: use broadcasting with ifelse
    @. gql.f_large = ifelse(mask, f_hat, z)
    @. gql.f_small = ifelse(mask, z, f_hat)

    return gql.f_large, gql.f_small
end

"""
    project_large!(gql::GQLDecomposition, f_hat) -> f_large

Keep modes with |kₓ| ≤ Λ in `f_hat`, zero the rest in place and return `f_hat`.
"""
function project_large!(gql::GQLDecomposition{T, N, AMask, AComplex}, f_hat::AbstractArray{Complex{T}, N}) where {T, N, AMask, AComplex}
    mask = gql.large_scale_mask
    z = zero(Complex{T})

    # GPU-compatible: zero out small-scale modes using broadcasting
    @. f_hat = ifelse(mask, f_hat, z)

    return f_hat
end

"""
    project_small!(gql::GQLDecomposition, f_hat) -> f_small

Keep modes with |kₓ| > Λ in `f_hat`, zero the rest in place and return `f_hat`.
"""
function project_small!(gql::GQLDecomposition{T, N, AMask, AComplex}, f_hat::AbstractArray{Complex{T}, N}) where {T, N, AMask, AComplex}
    mask = gql.large_scale_mask
    z = zero(Complex{T})

    # GPU-compatible: zero out large-scale modes using broadcasting
    @. f_hat = ifelse(mask, z, f_hat)

    return f_hat
end

"""
    get_cutoff(gql::GQLDecomposition) -> Λ

Return the zonal wavenumber cutoff.
"""
get_cutoff(gql::GQLDecomposition) = gql.Λ

"""
    set_cutoff!(gql::GQLDecomposition, Λ_new)

Rebuild the zonal mask. Call `decompose!` again to refresh the two spectra.
"""
function set_cutoff!(gql::GQLDecomposition{T, N, AMask, AComplex}, Λ_new::Real) where {T, N, AMask, AComplex}
    gql.Λ = T(Λ_new)

    kx, ky = gql.kx, gql.ky
    mask = gql.large_scale_mask
    Λ_T = gql.Λ

    # Build mask on CPU first (GPU-compatible)
    mask_size = size(mask)
    mask_cpu = zeros(Bool, mask_size...)

    if N == 1
        for i in eachindex(kx)
            mask_cpu[i] = (abs(kx[i]) <= Λ_T)
        end
    elseif N == 2
        # Zonal cutoff |kₓ| ≤ Λ (full kᵧ retained); see constructor / docstring.
        Ny = mask_size[2]
        for j in 1:Ny, i in eachindex(kx)
            mask_cpu[i, j] = (abs(kx[i]) <= Λ_T)
        end
    elseif N == 3
        Ny, Nz = mask_size[2], mask_size[3]
        for k in 1:Nz, j in 1:Ny, i in eachindex(kx)
            mask_cpu[i, j, k] = (abs(kx[i]) <= Λ_T)
        end
    end

    # Copy to device (handles both CPU and GPU)
    copyto!(mask, mask_cpu)

    return gql
end

"""
    count_large_modes(gql::GQLDecomposition) -> Int

Count stored `rfft` coefficients with |kₓ| ≤ Λ.
"""
count_large_modes(gql::GQLDecomposition) = sum(gql.large_scale_mask)

"""
    count_small_modes(gql::GQLDecomposition) -> Int

Count stored `rfft` coefficients with |kₓ| > Λ.
"""
count_small_modes(gql::GQLDecomposition) = sum(.!gql.large_scale_mask)


# ============================================================================
# GQL + Temporal Filter Combined System
# ============================================================================

"""
    GQLWaveMeanSystem

Analyze wave–mean flow interactions with a zonal split and temporal filters.
Register the fields with `add_field!` and their flux products with `add_flux!`.
Call `update!(sys, fields_hat, fields_phys, dt)` with matching spectra and
physical fields at each sample.

- `get_large` and `get_small` return the most recent low and high spectra.
- `get_mean` returns the filtered horizontal average of a full physical field.
- `get_flux` returns the filtered horizontal average of the product of two
  high components in physical space.

The caller advances the equations of motion separately.
"""
mutable struct GQLWaveMeanSystem{T<:AbstractFloat, N, M, AField<:AbstractArray{T, N}, AComplex<:AbstractArray{Complex{T}, N}}
    # GQL spectral decomposition
    gql::GQLDecomposition{T, N, <:AbstractArray{Bool, N}, AComplex}

    # Temporal filter for mean extraction
    decomp::WaveMeanDecomposition{T, N, M, AField}

    # Registered fields
    field_names::Vector{Symbol}

    # Flux specifications
    flux_specs::Dict{Symbol, Tuple{Symbol, Symbol}}

    # Cached spectral decompositions (matches GQL device)
    large_fields::Dict{Symbol, AComplex}
    small_fields::Dict{Symbol, AComplex}

    # Physical space wave fields (for flux computation, matches input device)
    wave_fields_phys::Dict{Symbol, AField}

    # Parameters
    field_size::NTuple{N, Int}
    spectral_size::NTuple{N, Int}
end

"""
    GQLWaveMeanSystem(field_size, domain_size; Λ, α, horizontal_dims, array_like=nothing, dtype)

Create a `GQLDecomposition` with zonal cutoff `Λ` and a `WaveMeanDecomposition`
with temporal cutoff `α`. Use `horizontal_dims` to specify the averaging axes,
leaving one axis for the profile. Defaults are `(1,)` in 2D and `(1, 2)` in 3D.
The sizes, `array_like` and `dtype` follow `GQLDecomposition`.
"""
function GQLWaveMeanSystem(
    field_size::NTuple{N, Int},
    domain_size::NTuple{M, Real};
    Λ::Real,
    α::Real,
    horizontal_dims::NTuple{P, Int} = N == 3 ? (1, 2) : (1,),
    array_like::Union{AbstractArray, Nothing} = nothing,
    dtype::Type{T} = _filter_dtype(array_like)
) where {T<:AbstractFloat, N, M, P}

    gql = GQLDecomposition(field_size, domain_size; Λ=Λ, dtype=dtype, array_like=array_like)
    decomp = WaveMeanDecomposition(field_size; α=α, horizontal_dims=horizontal_dims, dtype=dtype, array_like=array_like)

    # Determine array types
    AFieldType = typeof(decomp.hmean.broadcast_buffer)
    AComplexType = typeof(gql.f_large)

    GQLWaveMeanSystem{T, N, P, AFieldType, AComplexType}(
        gql,
        decomp,
        Symbol[],
        Dict{Symbol, Tuple{Symbol, Symbol}}(),
        Dict{Symbol, AComplexType}(),
        Dict{Symbol, AComplexType}(),
        decomp.fluctuations,
        field_size,
        gql.spectral_size
    )
end

"""
    add_field!(sys::GQLWaveMeanSystem, name::Symbol)

Register a field for GQL decomposition.
"""
function add_field!(sys::GQLWaveMeanSystem{T, N, M, AField, AComplex}, name::Symbol) where {T, N, M, AField, AComplex}
    if !(name in sys.field_names)
        push!(sys.field_names, name)
        # Create arrays matching the device of existing arrays
        sys.large_fields[name] = similar_zeros(sys.gql.f_large, Complex{T}, sys.spectral_size...)
        sys.small_fields[name] = similar_zeros(sys.gql.f_large, Complex{T}, sys.spectral_size...)
        sys.wave_fields_phys[name] = similar_zeros(sys.decomp.hmean.broadcast_buffer, T, sys.field_size...)
        add_mean_field!(sys.decomp, name)
    end
    return sys
end

"""
    add_flux!(sys::GQLWaveMeanSystem, flux_name::Symbol, field1::Symbol, field2::Symbol)

Register the flux of the two high fields. For single-letter fields such as
`:u` and `:w`, `add_flux!(sys, :uw)` infers the pair from the flux name.
"""
function add_flux!(sys::GQLWaveMeanSystem, flux_name::Symbol, field1::Symbol, field2::Symbol)
    sys.flux_specs[flux_name] = (field1, field2)
    add_flux_field!(sys.decomp, flux_name)
    return sys
end

function add_flux!(sys::GQLWaveMeanSystem, flux_name::Symbol)
    name_str = string(flux_name)
    if length(name_str) == 2
        return add_flux!(sys, flux_name, Symbol(name_str[1]), Symbol(name_str[2]))
    else
        throw(ArgumentError("Cannot infer fields from flux name :$flux_name"))
    end
end

"""
    setup!(sys::GQLWaveMeanSystem, dt)

Initialize ETD coefficients.
"""
function setup!(sys::GQLWaveMeanSystem, dt::Real)
    setup_etd!(sys.decomp, dt)
    return sys
end

"""
    update!(sys::GQLWaveMeanSystem, fields_hat::Dict, fields_phys::Dict, dt)

Update GQL decomposition and temporal filters.

# Arguments
- `fields_hat`: Dict of spectral fields after `rfft(field)` over all dimensions
- `fields_phys`: Dict of full physical space fields (for mean profiles)
- `dt`: Timestep

Wave fluxes are computed from inverse transforms of the small-scale spectra;
the full physical fields supply the horizontal means. Pass all registered
fields at each update. The physical-only overload skips the spectral split
and leaves the cached high components unchanged.
"""
function update!(
    sys::GQLWaveMeanSystem{T, N, M, AField, AComplex},
    fields_hat::Dict{Symbol, <:AbstractArray{Complex{T}, N}},
    fields_phys::Dict{Symbol, <:AbstractArray{T, N}},
    dt::Real
) where {T, N, M, AField, AComplex}

    # Ensure setup
    if sys.decomp.etd_coeffs === nothing
        setup!(sys, dt)
    end

    # Step 1: GQL decomposition in spectral space
    for name in sys.field_names
        if haskey(fields_hat, name)
            f_L, f_S = decompose!(sys.gql, fields_hat[name])
            sys.large_fields[name] .= f_L
            sys.small_fields[name] .= f_S
            # Invert the same all-axis rfft used by fields_hat. Dispatch through
            # AbstractFFTs so device-backed spectra use their device FFT backend.
            sys.wave_fields_phys[name] .= irfft(sys.small_fields[name], sys.field_size[1])
        end
    end

    # Step 2: Temporal filtering for mean profiles
    for name in sys.field_names
        if haskey(fields_phys, name)
            _update_mean_profile!(sys.decomp, name, fields_phys[name], dt)
        end
    end

    # Step 3: Filter flux products (using physical space small-scale)
    for (flux_name, (f1, f2)) in sys.flux_specs
        if haskey(sys.wave_fields_phys, f1) && haskey(sys.wave_fields_phys, f2)
            w1 = sys.wave_fields_phys[f1]
            w2 = sys.wave_fields_phys[f2]
            update_flux!(sys.decomp, flux_name, w1 .* w2, dt)
        end
    end

    return sys
end

# Physical-only updates reuse the existing spectral and wave field caches.
function update!(
    sys::GQLWaveMeanSystem{T, N, M, AField, AComplex},
    fields_phys::Dict{Symbol, <:AbstractArray{T, N}},
    dt::Real
) where {T, N, M, AField, AComplex}

    if sys.decomp.etd_coeffs === nothing
        setup!(sys, dt)
    end

    # Only temporal filtering (no spectral decomposition)
    for name in sys.field_names
        if haskey(fields_phys, name)
            decompose!(sys.decomp, name, fields_phys[name], dt)
        end
    end

    for (flux_name, (f1, f2)) in sys.flux_specs
        if haskey(sys.wave_fields_phys, f1) && haskey(sys.wave_fields_phys, f2)
            w1 = sys.wave_fields_phys[f1]
            w2 = sys.wave_fields_phys[f2]
            update_flux!(sys.decomp, flux_name, w1 .* w2, dt)
        end
    end

    return sys
end

"""
    get_large(sys::GQLWaveMeanSystem, name::Symbol) -> Array{Complex}

Return the cached low spectrum (|kₓ| ≤ Λ) from the latest spectral update.
"""
function get_large(sys::GQLWaveMeanSystem, name::Symbol)
    return sys.large_fields[name]
end

"""
    get_small(sys::GQLWaveMeanSystem, name::Symbol) -> Array{Complex}

Return the cached high spectrum (|kₓ| > Λ) from the latest spectral update.
"""
function get_small(sys::GQLWaveMeanSystem, name::Symbol)
    return sys.small_fields[name]
end

"""
    get_mean(sys::GQLWaveMeanSystem, name::Symbol) -> Vector

Return the time-filtered horizontal mean of the full physical field.
"""
function get_mean(sys::GQLWaveMeanSystem, name::Symbol)
    return get_mean_profile(sys.decomp, name)
end

"""
    get_flux(sys::GQLWaveMeanSystem, flux_name::Symbol) -> Vector

Return the time-filtered horizontal mean of the product of two high fields.
"""
function get_flux(sys::GQLWaveMeanSystem, flux_name::Symbol)
    return get_filtered_flux(sys.decomp, flux_name)
end

"""
    get_cutoff(sys::GQLWaveMeanSystem) -> Real

Return the zonal wavenumber cutoff Λ.
"""
get_cutoff(sys::GQLWaveMeanSystem) = get_cutoff(sys.gql)

"""
    set_cutoff!(sys::GQLWaveMeanSystem, Λ_new)

Change the zonal cutoff for the next spectral update. Temporal filter history is preserved.
"""
set_cutoff!(sys::GQLWaveMeanSystem, Λ_new::Real) = set_cutoff!(sys.gql, Λ_new)

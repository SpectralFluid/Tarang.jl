# Spectral diagnostics and wavenumber helpers used by flow analysis tools.

# Energy spectra (for Fourier bases)
"""
    energy_spectrum(velocity::VectorField; max_wavenumber=nothing, radial_average=true, binning=LinearBinning())

Calculate kinetic energy spectrum E(k) from velocity field.

Computes the kinetic energy spectrum E(k) = ∫∫ |û_i(k)|² dA(k) where the integral
is over a spherical (3D) or circular (2D) shell of radius k in wavenumber space.

Based on standard spectral turbulence analysis methods and follows Tarang patterns
for spectral field processing with PencilArrays/PencilFFTs integration.

# Arguments
- `velocity::VectorField`: Velocity field with Fourier bases
- `max_wavenumber::Union{Int,Nothing}=nothing`: Maximum wavenumber (default: Nyquist limit)
- `radial_average::Bool=true`: Whether to perform radial averaging in wavenumber space
- `binning::SpectrumBinning=LinearBinning()`: Binning configuration for smoothing

# Returns
- If radial_average=true: NamedTuple (k=wavenumbers, power=spectrum values, bin_counts=modes per bin)
- If radial_average=false: Dict{Tuple, Float64} with (kx, ky, ...) → E(k)

# Examples
```julia
# Standard energy spectrum
result = energy_spectrum(velocity)
plot(result.k, result.power, xscale=:log10, yscale=:log10)

# Smoothed with logarithmic bins
result = energy_spectrum(velocity, binning=LogBinning(bins_per_decade=8))

# Linear bins with width 2
result = energy_spectrum(velocity, binning=LinearBinning(bin_width=2.0))
```
"""
function energy_spectrum(velocity::VectorField;
                         max_wavenumber::Union{Real,Nothing}=nothing,
                         radial_average::Bool=true,
                         binning::SpectrumBinning=LinearBinning())
    # Validate Fourier bases
    fourier_axes, fourier_bases = validate_fourier_bases(velocity)

    if isempty(fourier_axes)
        throw(ArgumentError("Energy spectrum requires at least one Fourier basis"))
    end

    # Ensure all velocity components are in spectral space
    for component in velocity.components
        ensure_layout!(component, :c)  # Coefficient space
    end

    # Get wavenumber grid information
    wavenumber_info = get_wavenumber_info(velocity, fourier_axes, fourier_bases)

    # Determine maximum wavenumber if not specified. The vector path bins PHYSICAL
    # wavenumbers (k = 2π·n/L), so the ceiling must also be physical: `wavenumber_info.kmax`
    # is only a MODE COUNT (N/2), which on a non-2π domain undershoots the physical
    # Nyquist (L<2π) and silently discards every mode with physical |k| > N/2 → lost
    # energy. Use the physical radial Nyquist (min over axes of each axis's max |k|).
    # Pass the field's distributor so the ceiling is reduced GLOBALLY across ranks
    # (identical num_bins on every rank -> matched MPI.Allreduce buffers below).
    if !radial_average
        return calculate_full_energy_spectrum(velocity, wavenumber_info, something(max_wavenumber, Inf))
    end
    phys_kmax = _physical_radial_kmax(wavenumber_info, velocity.components[1].dist)
    if max_wavenumber === nothing
        max_wavenumber = phys_kmax
    else
        max_wavenumber = min(float(max_wavenumber), phys_kmax)
    end

    # Calculate energy spectrum
    return calculate_radial_energy_spectrum(velocity, wavenumber_info, max_wavenumber, binning)
end

"""Validate and extract Fourier basis information"""
function validate_fourier_bases(velocity::VectorField)
    fourier_axes = Int[]
    fourier_bases = []
    
    for (i, basis) in enumerate(velocity.bases)
        if isa(basis, RealFourier) || isa(basis, ComplexFourier)
            push!(fourier_axes, i)
            push!(fourier_bases, basis)
        end
    end
    
    return fourier_axes, fourier_bases
end

"""
    Extract wavenumber grid information from velocity field and bases.
    Handles both 2D and 3D cases with proper PencilArrays integration.

    IMPORTANT: For MPI mode with PencilArrays, this function computes GLOBAL
    wavenumber values for each local grid point using the PencilArray offsets.
    """
function get_wavenumber_info(velocity::VectorField, fourier_axes::Vector{Int}, fourier_bases::Vector)
    return _spectrum_geometry(first(velocity.components), fourier_axes, fourier_bases, false)
end

"""
    _physical_radial_kmax(wi::WavenumberInfo) -> Float64

Largest physical radial wavenumber for which the spherical/circular shells are
complete: the MINIMUM over Fourier axes of each axis's maximum |k| (its physical
Nyquist (N/2)·2π/L). The per-axis grids already hold physical wavenumbers, so this
is just `min(maximum|kx|, maximum|ky|[, maximum|kz|])`. On a 2π domain k0=1 and
this equals the old mode-count N/2, so the common case is unchanged; on L≠2π it is
the physical ceiling so no resolved mode is binned past it and dropped.
"""
function _physical_radial_kmax(wi::WavenumberInfo, dist=nothing)
    # Min over axes of max|k_axis| (the largest radius whose shell is fully
    # resolved on every axis). Skip empty/absent axis grids so the 1D scalar
    # power-spectrum path (ky_grid = empty, kz_grid = nothing) is also handled.
    #
    # MPI: the per-axis k-grids are LOCAL slabs, so each rank's max|k_axis| (and
    # hence the resulting `num_bins`) differs. That makes the per-bin MPI.Allreduce
    # buffers mismatched in length and crashes ALL distributed spectra. Reduce each
    # axis's max with MAX over the field communicator so every rank derives the SAME
    # global physical ceiling (and identical num_bins). Reducing per-axis BEFORE the
    # min-over-axes is exact (= min of the per-axis GLOBAL maxima), unlike reducing
    # the already-min'd local value. Every rank issues exactly three Allreduce calls
    # (grid dimensionality is global), so the collective stays in lock-step.
    use_mpi = dist !== nothing && MPI.Initialized() && dist.size > 1
    _axis_kmax = function (grid)
        axis = grid isa _WavenumberAxis ? grid.vector : grid
        m = (axis === nothing || isempty(axis)) ? -Inf : Float64(maximum(abs, axis))
        return use_mpi ? MPI.Allreduce(m, MPI.MAX, dist.comm) : m
    end
    kmaxes = Float64[]
    mx = _axis_kmax(wi.kx_grid); isfinite(mx) && push!(kmaxes, mx)
    my = _axis_kmax(wi.ky_grid); isfinite(my) && push!(kmaxes, my)
    mz = _axis_kmax(wi.kz_grid); isfinite(mz) && push!(kmaxes, mz)
    isempty(kmaxes) && return 0.0
    return minimum(kmaxes)
end

"""
    _get_global_coeff_shape(velocity::VectorField, fourier_bases::Vector)

Get the global coefficient shape for the velocity field.
For serial execution, this is the same as the local shape.
For MPI execution with PencilArrays, this is retrieved from the pencil metadata.
"""
function _get_global_coeff_shape(velocity::VectorField, fourier_bases::Vector)
    return _get_global_coeff_shape_internal(first(velocity.components))
end

"""
    calculate_kmax_global(global_shape::Tuple, fourier_bases=nothing)

Calculate maximum wavenumber (Nyquist limit) from global coefficient shape.

IMPORTANT: For RFFT (first RealFourier axis), the coefficient shape is N/2+1,
so kmax = shape - 1. For FFT axes, kmax = shape ÷ 2.

# Arguments
- `global_shape`: Global coefficient shape (may have RFFT size on first axis)
- `fourier_bases`: Optional vector of Fourier basis objects to determine RFFT usage

If `fourier_bases` is provided, the function correctly handles RFFT sizing.
Otherwise, it uses the legacy formula (which may be incorrect for RFFT).
"""
function calculate_kmax_global(global_shape::Tuple, fourier_bases=nothing)
    if isempty(global_shape)
        return 0
    end

    # Determine kmax for each dimension
    kmaxes = Int[]

    for i in 1:min(length(global_shape), 3)  # Consider up to 3 dimensions
        shape_i = global_shape[i]

        # Check if this dimension uses RFFT (first RealFourier axis)
        uses_rfft = false
        if fourier_bases !== nothing && i <= length(fourier_bases)
            basis = fourier_bases[i]
            if isa(basis, RealFourier)
                # Check if this is the FIRST RealFourier axis (only first uses RFFT)
                first_rf_idx = findfirst(b -> isa(b, RealFourier), fourier_bases)
                uses_rfft = (first_rf_idx == i)
            end
        end

        if uses_rfft
            # RFFT: coefficient shape is N/2+1, so kmax = shape - 1
            push!(kmaxes, shape_i - 1)
        else
            # FFT: coefficient shape is N, so kmax = N/2
            push!(kmaxes, shape_i ÷ 2)
        end
    end

    if isempty(kmaxes)
        return 0
    elseif length(kmaxes) == 1
        return kmaxes[1]
    else
        return minimum(kmaxes)
    end
end

"""
    Calculate wavenumber grids for each Fourier dimension (serial version).
    DEPRECATED: Use calculate_wavenumber_grids_global for MPI compatibility.
    """
function calculate_wavenumber_grids(fourier_bases::Vector, fourier_shape::Tuple{Vararg{Int}}, domain_size::Tuple{Vararg{Float64}})
    # Call global version with zero offsets for backward compatibility
    offsets = Tuple(zeros(Int, length(fourier_shape)))
    return calculate_wavenumber_grids_global(fourier_bases, fourier_shape, domain_size, offsets, fourier_shape)
end

"""
    calculate_wavenumber_grids_global(fourier_bases, fourier_shape, domain_size, offsets, global_shape)

Calculate wavenumber grids for each Fourier dimension using GLOBAL indexing.

For MPI execution with PencilArrays, this function computes the correct global
wavenumber values for each local grid point by accounting for the local rank's
offset in the global domain.

Arguments:
- fourier_bases: Vector of Fourier basis objects
- fourier_shape: Local shape of the Fourier coefficient array (LOCAL size per dimension)
- domain_size: Physical domain size (L) for each dimension
- offsets: Global index offset for each dimension (from PencilArrays.axes_local)
- global_shape: Global shape of the coefficient array

For RFFT (first RealFourier axis): wavenumbers are [0, 1, 2, ..., N/2], no negative frequencies.
For FFT axes: wavenumbers follow standard FFT ordering [0, 1, ..., N/2-1, -N/2, ..., -1].

In MPI mode, each rank computes wavenumbers for its local portion of the global domain.
"""
function calculate_wavenumber_grids_global(fourier_bases::Vector, fourier_shape::Tuple{Vararg{Int}},
                                            domain_size::Tuple{Vararg{Float64}}, offsets::Tuple,
                                            global_shape::Tuple; first_rfft=nothing)
    kx_grid = nothing
    ky_grid = nothing
    kz_grid = nothing

    # X-direction (first Fourier basis)
    if length(fourier_bases) >= 1
        basis_x = fourier_bases[1]
        nx_local = fourier_shape[1]  # LOCAL size
        nx_global = length(global_shape) >= 1 ? global_shape[1] : nx_local
        offset_x = length(offsets) >= 1 ? offsets[1] : 0
        Lx = domain_size[1]
        N_x = basis_x.meta.size  # GLOBAL grid size
        k0_x = 2π / Lx

        kx_1d = zeros(Float64, nx_local)

        if isa(basis_x, RealFourier)
            # Check if this is RFFT layout
            rfft_size = N_x ÷ 2 + 1
            if something(first_rfft, nx_global == rfft_size)
                # RFFT layout: global wavenumbers are [0, 1, 2, ..., N/2]
                # Each local index i maps to global index (i-1 + offset_x), giving wavenumber k
                for i in 1:nx_local
                    global_idx = (i - 1) + offset_x  # 0-based global index
                    kx_1d[i] = k0_x * global_idx
                end
            else
                # FFT fallback (full size N): compute global wavenumber from global index
                for i in 1:nx_local
                    global_idx = (i - 1) + offset_x  # 0-based global index in array
                    k = _fft_index_to_wavenumber(global_idx, nx_global)
                    kx_1d[i] = k0_x * k
                end
            end
        else  # ComplexFourier
            # FFT ordering with global indexing
            for i in 1:nx_local
                global_idx = (i - 1) + offset_x
                k = _fft_index_to_wavenumber(global_idx, nx_global)
                kx_1d[i] = k0_x * k
            end
        end
        kx_grid = reshape(kx_1d, length(kx_1d), 1)
    end

    # Y-direction (second Fourier basis)
    if length(fourier_bases) >= 2
        basis_y = fourier_bases[2]
        ny_local = fourier_shape[2]
        ny_global = length(global_shape) >= 2 ? global_shape[2] : ny_local
        offset_y = length(offsets) >= 2 ? offsets[2] : 0
        Ly = domain_size[2]
        k0_y = 2π / Ly

        ky_1d = zeros(Float64, ny_local)

        # Y-direction uses FFT ordering in PencilFFTs (even for RealFourier)
        for j in 1:ny_local
            global_idx = (j - 1) + offset_y
            k = _fft_index_to_wavenumber(global_idx, ny_global)
            ky_1d[j] = k0_y * k
        end
        ky_grid = reshape(ky_1d, 1, length(ky_1d))
    end

    # Z-direction (third Fourier basis, if present)
    if length(fourier_bases) >= 3
        basis_z = fourier_bases[3]
        nz_local = fourier_shape[3]
        nz_global = length(global_shape) >= 3 ? global_shape[3] : nz_local
        offset_z = length(offsets) >= 3 ? offsets[3] : 0
        Lz = domain_size[3]
        k0_z = 2π / Lz

        kz_1d = zeros(Float64, nz_local)

        # Z-direction uses FFT ordering
        for k in 1:nz_local
            global_idx = (k - 1) + offset_z
            wavenum = _fft_index_to_wavenumber(global_idx, nz_global)
            kz_1d[k] = k0_z * wavenum
        end
        kz_grid = reshape(kz_1d, 1, 1, length(kz_1d))
    end

    return kx_grid, ky_grid, kz_grid
end

"""
    _fft_index_to_wavenumber(idx, N)

Convert 0-based FFT array index to wavenumber.

Standard FFT ordering for an N-point transform:
- Indices 0 to N/2-1 (or (N-1)/2 for odd N): k = idx (non-negative frequencies)
- Indices N/2 to N-1: k = idx - N (negative frequencies)

This is the standard numpy/FFTW convention where:
- output[0] is DC (k=0)
- output[1:N/2] are positive frequencies k=1,2,...,N/2-1
- output[N/2] is Nyquist (k=N/2 or k=-N/2, depending on convention)
- output[N/2+1:N-1] are negative frequencies k=-N/2+1,...,-1
"""
function _fft_index_to_wavenumber(idx::Int, N::Int)
    half_N = N ÷ 2
    if idx <= half_N
        return idx
    else
        return idx - N
    end
end

"""Calculate wavenumber magnitudes |k| = √(kx² + ky² + kz²)"""
function calculate_k_magnitudes(kx_grid::AbstractArray{Float64}, ky_grid::AbstractArray{Float64}, kz_grid::Union{AbstractArray{Float64}, Nothing})
    
    if kz_grid !== nothing
        # 3D case
        k_magnitudes = sqrt.(kx_grid.^2 .+ ky_grid.^2 .+ kz_grid.^2)
    else
        # 2D case
        k_magnitudes = sqrt.(kx_grid.^2 .+ ky_grid.^2)
    end
    
    return k_magnitudes
end

"""Calculate maximum wavenumber (Nyquist limit)"""
function calculate_kmax(fourier_shape::Tuple{Vararg{Int}})
    return min(fourier_shape[1]÷2, fourier_shape[2]÷2)
end

"""
    calculate_radial_energy_spectrum(velocity, wavenumber_info, max_wavenumber, binning)

Calculate radially-averaged energy spectrum E(k) with configurable binning.
Bins energy by wavenumber magnitude and performs proper averaging.

Returns a NamedTuple with:
- `k`: Vector of bin center wavenumbers
- `power`: Vector of energy spectrum values E(k)
- `bin_counts`: Vector of mode counts per bin
- `bin_edges`: Vector of bin edges used
"""
function calculate_radial_energy_spectrum(velocity::VectorField, wavenumber_info::WavenumberInfo,
                                          max_wavenumber::Real, binning::SpectrumBinning=LinearBinning())
    return _radial_spectrum(Tuple(velocity.components), wavenumber_info, max_wavenumber, binning, 0.5)
end

# Full mode dictionaries are returned to the caller on the host.
_host_density(density::AbstractArray) = _host_density(architecture(density), density)
_host_density(::CPU, density::AbstractArray) = density
_host_density(::GPU, density::AbstractArray) = on_architecture(CPU(), density)

# A host multiplier laid out in the LOGICAL index order of `coeffs`, made ready to
# broadcast against it: uploaded once for a device array; presented in storage
# order for a PencilArray, whose broadcasts run in MEMORY order (perm[memory] =
# logical, as in `_matched_forcing_view`).
_logical_multiplier(coeffs::AbstractArray, host::AbstractArray) =
    to_architecture(architecture(coeffs), host)
function _logical_multiplier(coeffs::PencilArrays.PencilArray, host::AbstractArray)
    perm = Tuple(PencilArrays.permutation(coeffs))
    return perm === nothing ? host : PermutedDimsArray(host, perm)
end

# Store the coefficient indices contiguously by shell. A negative index marks
# an RFFT mode whose conjugate partner must also contribute to its power.
function _make_shell_plan(magnitudes::AbstractArray{T,N}, edges, max_wavenumber, perm, rfft_n, offset, arch, data) where {T,N}
    sorted_edges = issorted(edges)
    counts = zeros(Int, length(edges) - 1)
    for idx in CartesianIndices(magnitudes)
        shell = _find_bin(magnitudes[idx], edges, sorted_edges, max_wavenumber)
        shell > 0 && (counts[shell] += 1)
    end
    Index = length(magnitudes) < typemax(Int32) ? Int32 : Int
    starts = ones(Index, length(counts) + 1)
    for shell in eachindex(counts)
        starts[shell + 1] = starts[shell] + counts[shell]
    end
    indices = Vector{Index}(undef, starts[end] - 1)
    next = copy(starts)
    linear = LinearIndices(ntuple(d -> size(magnitudes, perm[d]), Val(N)))
    last_interior = (rfft_n - 1) ÷ 2
    for idx in CartesianIndices(magnitudes)
        shell = _find_bin(magnitudes[idx], edges, sorted_edges, max_wavenumber)
        shell == 0 && continue
        i = linear[ntuple(d -> idx[perm[d]], Val(N))...]
        k = idx[1] - 1 + offset
        has_partner = 1 <= k <= last_interior
        indices[next[shell]] = has_partner ? -i : i
        # The offsets address stored coefficients. Shell averages count every
        # physical mode, including the conjugate represented by this entry.
        counts[shell] += has_partner
        next[shell] += 1
    end
    buffers = if arch isa GPU
        W = _widest_real_type(data)
        (; partial=similar(data, W, 64, length(counts)), out=similar(data, W, length(counts)),
           lock=ReentrantLock())
    end
    # Retain the geometry whose identity is used for the bounded cache key.
    return (; geometry=magnitudes, starts=to_architecture(arch, starts),
            indices=to_architecture(arch, indices), counts, buffers)
end

@inline function _weighted_mode(components, signed_index, ::Type{W}) where W
    i = abs(signed_index)
    power = sum(map(a -> abs2(Complex{W}(@inbounds a[i])), components))
    return signed_index < 0 ? power + power : power
end

function _sum_spectrum_shells(::CPU, plan, components, factor)
    spectrum = zeros(Float64, length(plan.counts))
    for shell in eachindex(spectrum)
        total = 0.0
        @inbounds for j in plan.starts[shell]:(plan.starts[shell + 1] - 1)
            total += _weighted_mode(components, plan.indices[j], Float64)
        end
        spectrum[shell] = factor * total
    end
    return spectrum
end

# Each lane accumulates disjoint coefficients. The second kernel reduces the
# partials, leaving only one scalar per shell to transfer to the host.
@kernel function _spectrum_shell_partials!(partial, components, starts, indices)
    lane, shell = @index(Global, NTuple)
    total = zero(eltype(partial))
    @inbounds for j in (starts[shell] + lane - 1):size(partial, 1):(starts[shell + 1] - 1)
        total += _weighted_mode(components, indices[j], eltype(partial))
    end
    @inbounds partial[lane, shell] = total
end

@kernel function _spectrum_shell_totals!(out, partial, factor)
    shell = @index(Global, Linear)
    total = zero(eltype(out))
    @inbounds for lane in axes(partial, 1)
        total += partial[lane, shell]
    end
    @inbounds out[shell] = factor * total
end

function _sum_spectrum_shells(arch::GPU, plan, components, factor)
    partial, out = plan.buffers.partial, plan.buffers.out
    isempty(out) && return Float64[]
    lock(plan.buffers.lock) do
        _enqueue_kernel!(arch, _spectrum_shell_partials!, partial, components, plan.starts, plan.indices;
                ndrange=size(partial))
        _enqueue_kernel!(arch, _spectrum_shell_totals!, out, partial, eltype(out)(factor); ndrange=length(out))
        return convert(Vector{Float64}, on_architecture(CPU(), out))
    end
end

function _normalize_1d_shells!(spectrum, counts, edges, max_wavenumber, n, period)
    sorted_edges = issorted(edges)
    dc = _find_bin(0.0, edges, sorted_edges, max_wavenumber)
    nyquist = iseven(n) ? _find_bin((2π / period) * (n ÷ 2), edges, sorted_edges, max_wavenumber) : 0
    for i in eachindex(spectrum)
        # Fold the two signed modes at each radius, then average those powers
        # across the bin. DC and the even-grid Nyquist each occur only once.
        radii = (counts[i] + (i == dc) + (i == nyquist)) ÷ 2
        radii > 0 && (spectrum[i] /= radii)
    end
end

function _radial_spectrum(fields::Tuple, info::WavenumberInfo, max_wavenumber, binning, factor)
    field = first(fields)
    coeffs = map(coeff_data!, fields)
    components = map(get_local_data, coeffs)
    coeff = first(coeffs)
    size(info.k_magnitudes) == size(coeff) || throw(DimensionMismatch(
        "wavenumber geometry must match the coefficient grid"))
    for other in Base.tail(coeffs)
        size(other) == size(coeff) || throw(DimensionMismatch("velocity coefficient grids must match"))
        if coeff isa PencilArrays.PencilArray && !_same_pencil_geometry(
            PencilArrays.pencil(coeff), PencilArrays.pencil(other))
            throw(DimensionMismatch("velocity coefficient pencils must use the same layout"))
        end
    end
    raw_perm = coeff isa PencilArrays.PencilArray ? Tuple(PencilArrays.permutation(coeff)) : nothing
    perm = something(raw_perm, ntuple(identity, ndims(coeff)))
    global_nx = first(_get_global_coeff_shape_internal(field))
    rfft_n = _spectrum_rfft_grid_size(field, 1, global_nx)
    offset = first(_get_pencil_array_offsets_internal(field))
    arch = architecture(first(components))
    bin_edges = _build_bin_edges(binning, max_wavenumber)
    num_bins = length(bin_edges) - 1
    # Keep only the latest shell layout. Copy edges because callers own their
    # custom binning and the vectors returned with each spectrum.
    data = first(components)
    make_plan() = _make_shell_plan(info.k_magnitudes, bin_edges, max_wavenumber, perm, rfft_n, offset, arch, data)
    plan = if info.k_magnitudes isa _WavenumberMagnitudes
        key = (objectid(info.k_magnitudes), perm, rfft_n, offset, max_wavenumber, copy(bin_edges), arch,
               _device_cache_token(data), _widest_real_type(data))
        slot = length(fields) == 1 ? :scalar_shell_plan : :vector_shell_plan
        _cached_spectrum_value(make_plan, field.domain, slot, key)
    else
        # An explicitly supplied WavenumberInfo may hold mutable user data.
        make_plan()
    end
    spectrum = _sum_spectrum_shells(arch, plan, components, factor)
    bin_counts = copy(plan.counts)
    if MPI.Initialized() && field.dist.size > 1
        MPI.Allreduce!(spectrum, MPI.SUM, field.dist.comm)
        MPI.Allreduce!(bin_counts, MPI.SUM, field.dist.comm)
    end
    bin_centers = _calculate_bin_centers(bin_edges, binning.mode)
    if ndims(coeff) == 1
        n = iszero(rfft_n) ? global_nx : rfft_n
        _normalize_1d_shells!(spectrum, bin_counts, bin_edges, max_wavenumber, n, first(info.domain_size))
    else
        for i in 1:num_bins
            iszero(bin_counts[i]) && continue
            spectrum[i] /= bin_counts[i]
            k_center = bin_centers[i]
            if k_center > 0
                spectrum[i] *= ndims(coeff) == 3 ? 4π * k_center^2 : 2π * k_center
            end
        end
    end

    return (k=bin_centers, power=spectrum, bin_counts=bin_counts, bin_edges=bin_edges)
end

# Double only the locally owned interior half-spectrum modes. DC and even-N
# Nyquist modes count once; the highest odd-N mode remains an interior mode.
# Applied as one broadcast of a per-row weight, so a device density is never
# scalar-indexed and a permuted PencilArray is weighted along its logical axis 1.
function _apply_rfft_weights!(density::AbstractArray, N::Int, offset_k::Int)
    max_interior_k = iseven(N) ? (N ÷ 2 - 1) : (N ÷ 2)
    n1 = size(density, 1)
    # Local row i holds global rfft mode k = i - 1 + offset_k. The weights take
    # the density's precision, so a Float32-only device never receives Float64.
    W = real(eltype(density))
    weights = W[1 <= i - 1 + offset_k <= max_interior_k ? 2 : 1 for i in 1:n1]
    shape = ntuple(d -> d == 1 ? n1 : 1, ndims(density))
    density .*= _logical_multiplier(density, reshape(weights, shape))
    return density
end

"""
    Calculate kinetic energy density in spectral space.
    Returns |û|² + |v̂|² + |ŵ|² with proper normalization.

    IMPORTANT: For RFFT (RealFourier on first axis), the spectral coefficients only
    represent non-negative frequencies. Due to conjugate symmetry, modes with k>0 and k<N/2
    should be counted twice (they represent both +k and -k). This function applies
    the factor-of-2 correction when apply_conjugate_symmetry=true (default).

    - k=0 (DC mode): count once
    - k=1 to k=N/2-1 (interior modes): count twice
    - k=N/2 (Nyquist, only if N even): count once
    """
function calculate_spectral_kinetic_energy(velocity::VectorField; apply_conjugate_symmetry::Bool=true, apply_half::Bool=true)

    # Get first component to determine array size (GPU-compatible allocation)
    first_component = velocity.components[1]
    first_coeffs = coeff_data!(first_component)
    W = _widest_real_type(first_coeffs)   # Float64, except on a Float32-only device
    ke_spectral = similar(first_coeffs, W)
    fill!(ke_spectral, zero(W))

    # Sum |û_i|² over all velocity components
    for component in velocity.components
        ke_spectral .+= abs2.(Complex{W}.(coeff_data!(component)))
    end

    apply_conjugate_symmetry && _weight_real_spectrum!(ke_spectral, first_component)

    # Apply normalization factor (accounts for FFT scaling)
    # Factor of 0.5 for kinetic energy definition: KE = (1/2)|u|².
    # Callers computing a plain squared magnitude Σ|v̂_i|² (e.g. enstrophy spectrum
    # of the vorticity vector) pass apply_half=false to skip the ½.
    if apply_half
        ke_spectral .*= W(0.5)
    end

    return ke_spectral
end

"""
Return the local kinetic-energy density keyed by physical wavevector.
"""
function calculate_full_energy_spectrum(velocity::VectorField, wavenumber_info::WavenumberInfo, max_wavenumber::Real)
    density = calculate_spectral_kinetic_energy(velocity)
    return _full_power_spectrum(density, wavenumber_info, max_wavenumber)
end

# ============================================================================
# Power Spectrum Functions for Scalar and Vector Fields
# ============================================================================

"""
    power_spectrum(field::ScalarField; max_wavenumber=nothing, radial_average=true, binning=LinearBinning())

Calculate power spectrum P(k) of a scalar field.

Computes the power spectrum P(k) = |f̂(k)|² where the spectral coefficients are
binned by wavenumber magnitude (if radial_average=true) or returned as a full
multi-dimensional spectrum.

Properly handles:
- 2D and 3D fields
- MPI distributed data (global reduction across ranks)
- RFFT conjugate symmetry (interior modes counted twice)
- Flexible binning options for spectrum smoothing

# Arguments
- `field::ScalarField`: Scalar field with Fourier bases
- `max_wavenumber::Union{Int,Nothing}=nothing`: Maximum wavenumber (default: Nyquist limit)
- `radial_average::Bool=true`: Whether to perform radial (shell) averaging
- `binning::SpectrumBinning=LinearBinning()`: Binning configuration for smoothing

# Returns
- If radial_average=true: NamedTuple (k=wavenumbers, power=spectrum values, bin_counts=modes per bin)
- If radial_average=false: a dictionary from physical wavenumber tuples (kx, ky, ...) to P(k)

# Examples
```julia
# Standard integer-binned spectrum
result = power_spectrum(temperature_field)
plot(result.k, result.power, xscale=:log10, yscale=:log10)

# Smoothed with linear bins of width 2
result = power_spectrum(field, binning=LinearBinning(bin_width=2.0))

# Logarithmic bins for turbulence spectra
result = power_spectrum(field, binning=LogBinning(bins_per_decade=8))

# Custom bin edges
result = power_spectrum(field, binning=CustomBinning([1,2,4,8,16,32,64]))

# Full 2D spectrum (no binning)
P_full = power_spectrum(scalar_field, radial_average=false)
```
"""
function power_spectrum(field::ScalarField;
                        max_wavenumber::Union{Real,Nothing}=nothing,
                        radial_average::Bool=true,
                        binning::SpectrumBinning=LinearBinning())
    # Validate Fourier bases
    fourier_axes, fourier_bases = validate_fourier_bases_scalar(field)

    if isempty(fourier_axes)
        throw(ArgumentError("Power spectrum requires at least one Fourier basis"))
    end

    # Ensure field is in spectral space
    ensure_layout!(field, :c)

    # Get wavenumber grid information
    wavenumber_info = get_wavenumber_info_scalar(field, fourier_axes, fourier_bases)

    # Determine maximum wavenumber if not specified. The grids hold PHYSICAL
    # wavenumbers (k = 2π·n/L), so the ceiling must be the physical radial Nyquist —
    # wavenumber_info.kmax is only a MODE COUNT and would drop modes on L<2π domains
    # (same fix already applied to energy_spectrum).
    # Reduce the ceiling globally so num_bins matches across ranks (see line ~1013).
    if !radial_average
        return calculate_full_power_spectrum(field, wavenumber_info, something(max_wavenumber, Inf))
    end
    phys_kmax = _physical_radial_kmax(wavenumber_info, field.dist)
    if max_wavenumber === nothing
        max_wavenumber = phys_kmax
    else
        max_wavenumber = min(float(max_wavenumber), phys_kmax)
    end

    # Calculate power spectrum
    return calculate_radial_power_spectrum(field, wavenumber_info, max_wavenumber, binning)
end

"""
    enstrophy_spectrum(velocity::VectorField; max_wavenumber=nothing, radial_average=true, binning=LinearBinning())

Calculate enstrophy spectrum Z(k) = |ω̂(k)|² from velocity field.

For 2D flows, computes the spectrum of the scalar vorticity ω = ∂v/∂x - ∂u/∂y.
For 3D flows, computes the spectrum of vorticity magnitude |ω|² = |ωx|² + |ωy|² + |ωz|².

Properly handles:
- 2D and 3D velocity fields
- MPI distributed data (global reduction across ranks)
- RFFT conjugate symmetry
- Flexible binning options for spectrum smoothing

# Arguments
- `velocity::VectorField`: Velocity field with Fourier bases
- `max_wavenumber::Union{Int,Nothing}=nothing`: Maximum wavenumber (default: Nyquist limit)
- `radial_average::Bool=true`: Whether to perform radial (shell) averaging
- `binning::SpectrumBinning=LinearBinning()`: Binning configuration for smoothing

# Returns
- If radial_average=true: NamedTuple (k=wavenumbers, power=spectrum values, bin_counts=modes per bin)
- If radial_average=false: Dict{Tuple, Float64} with (kx, ky, ...) → Z(k)

# Examples
```julia
# Standard enstrophy spectrum
result = enstrophy_spectrum(velocity)
plot(result.k, result.power, xscale=:log10, yscale=:log10)

# Logarithmic bins for smoother spectrum
result = enstrophy_spectrum(velocity, binning=LogBinning(bins_per_decade=8))
```
"""
function enstrophy_spectrum(velocity::VectorField;
                            max_wavenumber::Union{Real,Nothing}=nothing,
                            radial_average::Bool=true,
                            binning::SpectrumBinning=LinearBinning())
    dim = velocity.coordsys.dim

    if dim == 2
        # 2D: vorticity is a scalar, ω = ∂v/∂x - ∂u/∂y
        vorticity_field = evaluate_operator(curl(velocity))
        return power_spectrum(vorticity_field; max_wavenumber=max_wavenumber,
                             radial_average=radial_average, binning=binning)

    elseif dim == 3
        # 3D: vorticity is a vector, compute |ω|² = |ωx|² + |ωy|² + |ωz|²
        vorticity = evaluate_operator(curl(velocity))

        # Validate Fourier bases
        fourier_axes, fourier_bases = validate_fourier_bases(velocity)
        if isempty(fourier_axes)
            throw(ArgumentError("Enstrophy spectrum requires at least one Fourier basis"))
        end

        # Ensure vorticity components are in spectral space
        for component in vorticity.components
            ensure_layout!(component, :c)
        end

        # Get wavenumber info
        wavenumber_info = get_wavenumber_info(velocity, fourier_axes, fourier_bases)

        # Physical radial Nyquist ceiling (k_magnitudes are PHYSICAL k = 2π·n/L).
        # wavenumber_info.kmax is a mode count and would discard resolved vorticity
        # modes on L<2π domains — mirror the energy_spectrum fix.
        # Reduce globally for identical num_bins across ranks (vector Allreduce ~1208).
        if !radial_average
            return calculate_full_vector_spectrum(vorticity, wavenumber_info, something(max_wavenumber, Inf))
        end
        phys_kmax = _physical_radial_kmax(wavenumber_info, velocity.components[1].dist)
        if max_wavenumber === nothing
            max_wavenumber = phys_kmax
        else
            max_wavenumber = min(float(max_wavenumber), phys_kmax)
        end

        return calculate_radial_vector_spectrum(vorticity, wavenumber_info, max_wavenumber, binning)
    else
        throw(ArgumentError("Enstrophy spectrum requires 2D or 3D velocity field, got $(dim)D"))
    end
end

"""
    scalar_spectrum(field::ScalarField; max_wavenumber=nothing, radial_average=true, quantity_name="scalar")

Alias for power_spectrum with optional quantity name for logging.
"""
scalar_spectrum(field::ScalarField; kwargs...) = power_spectrum(field; kwargs...)

# ============================================================================
# Helper Functions for Scalar Field Spectra
# ============================================================================

"""
    validate_fourier_bases_scalar(field::ScalarField)

Validate and extract Fourier basis information for a scalar field.
"""
function validate_fourier_bases_scalar(field::ScalarField)
    fourier_axes = Int[]
    fourier_bases = []

    for (i, basis) in enumerate(field.bases)
        if isa(basis, RealFourier) || isa(basis, ComplexFourier)
            push!(fourier_axes, i)
            push!(fourier_bases, basis)
        end
    end

    return fourier_axes, fourier_bases
end

# A scaled field can carry either coefficients from its current grid or a
# retained base-grid spectrum. Match the inverse transform's size convention.
function _spectrum_rfft_grid_size(field::ScalarField, axis::Int, coeff_size::Int)
    _axis_uses_rfft(_field_transform_bundle(field), axis) || return 0
    base_size = field.bases[axis].meta.size
    grid_size = ceil(Int, _axis_scale(field.scales, axis) * base_size)
    coeff_size == rfft_len(grid_size) && return grid_size
    return coeff_size == rfft_len(base_size) ? base_size : 0
end

"""
    get_wavenumber_info_scalar(field::ScalarField, fourier_axes, fourier_bases)

Get wavenumber grid information for a scalar field.
"""
function get_wavenumber_info_scalar(field::ScalarField, fourier_axes::Vector{Int}, fourier_bases::Vector)
    return _spectrum_geometry(field, fourier_axes, fourier_bases, true)
end

const _SPECTRUM_CACHE_LOCK = ReentrantLock()

# Keep the most recent geometry for each convention on its owning domain.
function _cached_spectrum_value(make, domain, slot, key)
    lock(_SPECTRUM_CACHE_LOCK) do
        cached = get(domain.attribute_cache, slot, nothing)
        if cached === nothing || cached[1] != key
            cached = domain.attribute_cache[slot] = (key, make())
        end
        return cached[2]
    end
end

function _spectrum_geometry(field, axes, bases, scalar)
    shape = size(get_coeff_data(field))
    N = length(shape)
    N == length(axes) && 1 <= N <= 3 ||
        throw(ArgumentError("Spectrum requires one to three Fourier dimensions"))
    global_shape = _get_global_coeff_shape_internal(field)
    offsets = _get_pencil_array_offsets_internal(field)
    lengths = _get_domain_size_from_bases(bases)
    half = ntuple(d -> _spectrum_rfft_grid_size(field, axes[d], global_shape[d]) > 0, N)
    slot = scalar ? :scalar_spectrum_geometry : :vector_spectrum_geometry
    key = (shape, global_shape, offsets, half, lengths)
    return _cached_spectrum_value(field.domain, slot, key) do
        vectors = ntuple(N) do d
            n = global_shape[d]
            k0 = 2π / lengths[d]
            map(offsets[d]:(offsets[d] + shape[d] - 1)) do j
                # Scalar FFT grids use fftfreq's negative even Nyquist.
                mode = if half[d]
                    j
                elseif scalar && 2j == n
                    -j
                else
                    _fft_index_to_wavenumber(j, n)
                end
                k0 * mode
            end
        end
        grids = ntuple(N) do d
            if scalar
                _WavenumberAxis{d,N}(vectors[d], shape)
            else
                rank = N == 1 ? 1 : max(2, d)
                dims = ntuple(i -> i == d ? shape[d] : 1, rank)
                _WavenumberAxis{d,rank}(vectors[d], dims)
            end
        end
        kmax = scalar ? calculate_kmax_from_bases(bases, global_shape) :
                        calculate_kmax_global(global_shape, bases)
        WavenumberInfo(kmax, _WavenumberMagnitudes(vectors), grids[1],
                       N >= 2 ? grids[2] : Float64[], N == 3 ? grids[3] : nothing,
                       lengths, shape)
    end
end

"""
    _get_domain_size_from_bases(fourier_bases)

Extract domain size from Fourier basis metadata.
"""
function _get_domain_size_from_bases(fourier_bases)
    sizes = Float64[]
    for basis in fourier_bases
        bounds = basis.meta.bounds
        if bounds !== nothing && length(bounds) >= 2
            push!(sizes, Float64(bounds[2] - bounds[1]))
        else
            @warn "Basis $(typeof(basis)) has no bounds; using 2π for its extent" maxlog=1
            push!(sizes, 2π)
        end
    end
    return Tuple(sizes)
end

"""
    calculate_spectral_power(field::ScalarField; apply_conjugate_symmetry=true)

Calculate power density |f̂|² in spectral space with proper RFFT handling.
"""
function calculate_spectral_power(field::ScalarField; apply_conjugate_symmetry::Bool=true)
    coeff_data = coeff_data!(field)

    # Compute |f̂|²
    W = _widest_real_type(coeff_data)
    power_spectral = similar(coeff_data, W)
    power_spectral .= abs2.(Complex{W}.(coeff_data))

    apply_conjugate_symmetry && _weight_real_spectrum!(power_spectral, field)
    return power_spectral
end

function _weight_real_spectrum!(density, field::ScalarField)
    isempty(field.bases) && return density
    coeff_size = first(_get_global_coeff_shape_internal(field))
    grid_size = _spectrum_rfft_grid_size(field, 1, coeff_size)
    if grid_size > 0
        offset = first(_get_pencil_array_offsets_internal(field))
        _apply_rfft_weights!(density, grid_size, offset)
    end
    return density
end

"""
    calculate_radial_power_spectrum(field, wavenumber_info, max_wavenumber, binning)

Calculate radially-averaged power spectrum P(k) for a scalar field with configurable binning.

Returns a NamedTuple with:
- `k`: Vector of bin center wavenumbers
- `power`: Vector of power spectrum values P(k)
- `bin_counts`: Vector of mode counts per bin
- `bin_edges`: Vector of bin edges used
"""
function calculate_radial_power_spectrum(field::ScalarField, wavenumber_info::WavenumberInfo,
                                         max_wavenumber::Real, binning::SpectrumBinning=LinearBinning())
    return _radial_spectrum((field,), wavenumber_info, max_wavenumber, binning, 1.0)
end

"""
    _build_bin_edges(binning, max_wavenumber)

Build bin edges based on binning configuration.
"""
function _build_bin_edges(binning::SpectrumBinning, max_wavenumber::Real)
    if binning.mode == :linear
        # Linear bins with specified width
        bin_width = binning.bin_width
        edges = collect(0.0:bin_width:(max_wavenumber + bin_width))
        return edges

    elseif binning.mode == :log
        # Logarithmic bins
        if max_wavenumber <= 1
            return [0.0, 0.5, 1.0]
        end
        if binning.num_bins < 0
            # Negative means bins_per_decade was specified
            bins_per_decade = -binning.num_bins
            num_decades = log10(max_wavenumber)
            num_bins = max(1, round(Int, bins_per_decade * num_decades))
        else
            num_bins = binning.num_bins
        end

        # Log-spaced edges from 1 to max_wavenumber (k=0 handled separately)
        log_edges = 10.0 .^ range(0, log10(max_wavenumber), length=num_bins+1)
        log_edges[end] = max_wavenumber
        return vcat([0.0, 0.5], log_edges[2:end])

    elseif binning.mode == :custom
        return binning.bin_edges

    else
        error("Unknown binning mode: $(binning.mode)")
    end
end

"""
    _find_bin(k, bin_edges)

Find which bin index a wavenumber k belongs to.
Returns 0 if k is outside all bins.
"""
function _find_bin(k::Real, bin_edges::Vector{Float64}, sorted_edges::Bool=issorted(bin_edges),
                   max_wavenumber::Real=Inf)
    n = length(bin_edges)
    if n < 2
        return 0
    end

    if k > max_wavenumber || !(bin_edges[1] <= k <= bin_edges[end])
        return 0
    end

    k == bin_edges[end] && return n - 1
    sorted_edges && return searchsortedlast(bin_edges, k)
    # Retain first-matching-interval behavior for irregular custom edges.
    for i in 1:(n-1)
        if k >= bin_edges[i] && k < bin_edges[i+1]
            return i
        end
    end

    return 0
end

"""
    _calculate_bin_centers(bin_edges, mode)

Calculate bin center wavenumbers.
Uses geometric mean for log bins, arithmetic mean for linear/custom.
"""
function _calculate_bin_centers(bin_edges::Vector{Float64}, mode::Symbol)
    n = length(bin_edges) - 1
    centers = zeros(Float64, n)

    for i in 1:n
        if mode == :log && bin_edges[i] > 0 && bin_edges[i+1] > 0
            # Geometric mean for log bins
            centers[i] = sqrt(bin_edges[i] * bin_edges[i+1])
        else
            # Arithmetic mean for linear/custom bins
            centers[i] = (bin_edges[i] + bin_edges[i+1]) / 2
        end
    end

    return centers
end

"""
    calculate_full_power_spectrum(field::ScalarField, wavenumber_info, max_wavenumber)

Calculate full (non-averaged) power spectrum for a scalar field.
"""
function calculate_full_power_spectrum(field::ScalarField, wavenumber_info::WavenumberInfo, max_wavenumber::Real)
    power_spectral = calculate_spectral_power(field)

    # Preserve MPI metadata validation; result keys use the physical grids below.
    if field.dist.use_pencil_arrays && field.dist.size > 1
        _get_pencil_array_offsets_internal(field)
    end

    return _full_power_spectrum(power_spectral, wavenumber_info, max_wavenumber)
end

function _full_power_spectrum(density::AbstractArray{<:Real, N}, wavenumber_info::WavenumberInfo, max_wavenumber::Real) where N
    density = _host_density(density)
    full_spectrum = Dict{NTuple{N, Float64}, Float64}()
    grids = (wavenumber_info.kx_grid, wavenumber_info.ky_grid, wavenumber_info.kz_grid)

    for idx in CartesianIndices(density)
        # Vector diagnostics keep singleton dimensions in each axis grid.
        k = ntuple(Val(N)) do axis
            grid = grids[axis]
            indices = ntuple(d -> size(grid, d) == 1 ? 1 : idx[d], Val(N))
            grid[indices...]
        end
        sqrt(sum(abs2, k)) <= max_wavenumber && (full_spectrum[k] = density[idx])
    end

    return full_spectrum
end

"""
    calculate_radial_vector_spectrum(vector_field, wavenumber_info, max_wavenumber, binning)

Calculate radially-averaged spectrum of a vector field magnitude |v̂|² = Σ|v̂_i|².
Used for 3D enstrophy spectrum. Supports configurable binning for smoothing.

Returns a NamedTuple with:
- `k`: Vector of bin center wavenumbers
- `power`: Vector of spectrum values
- `bin_counts`: Vector of mode counts per bin
- `bin_edges`: Vector of bin edges used
"""
function calculate_radial_vector_spectrum(vector_field::VectorField, wavenumber_info::WavenumberInfo,
                                          max_wavenumber::Real, binning::SpectrumBinning=LinearBinning())
    return _radial_spectrum(Tuple(vector_field.components), wavenumber_info, max_wavenumber, binning, 1.0)
end

"""
    calculate_full_vector_spectrum(vector_field::VectorField, wavenumber_info, max_wavenumber)

Calculate full (non-averaged) spectrum of a vector field magnitude.
"""
function calculate_full_vector_spectrum(vector_field::VectorField, wavenumber_info::WavenumberInfo, max_wavenumber::Real)
    # apply_half=false: plain squared magnitude Σ|v̂_i|², not kinetic energy.
    vector_spectral = calculate_spectral_kinetic_energy(vector_field, apply_conjugate_symmetry=true, apply_half=false)

    # Preserve MPI metadata validation; result keys use the physical grids below.
    first_component = vector_field.components[1]
    if first_component.dist.use_pencil_arrays && first_component.dist.size > 1
        _get_pencil_array_offsets(vector_field)
    end

    return _full_power_spectrum(vector_spectral, wavenumber_info, max_wavenumber)
end

"""
    calculate_kmax_from_bases(fourier_bases, global_shape)

Calculate maximum wavenumber (Nyquist limit) from Fourier bases.
"""
function calculate_kmax_from_bases(fourier_bases, global_shape)
    if isempty(fourier_bases)
        return 0
    end

    # `global_shape` is the COEFFICIENT shape. Only the FIRST RealFourier axis is
    # stored as an rfft half-spectrum (length N/2+1); every other Fourier axis
    # keeps the full complex spectrum (length N). Mirrors calculate_kmax_global.
    first_rf_idx = findfirst(b -> isa(b, RealFourier), fourier_bases)
    kmaxes = Int[]
    for (i, basis) in enumerate(fourier_bases)
        if i <= length(global_shape)
            N = global_shape[i]
            if isa(basis, RealFourier) && i == first_rf_idx
                # rfft axis: coeff length N/2+1 ⇒ kmax = (N/2+1) - 1 = N/2.
                # The old `N ÷ 2` here used the coeff length, giving (N/2+1)÷2 ≈ N/4
                # and silently discarding every mode above a quarter of Nyquist.
                push!(kmaxes, N - 1)
            else
                # Full-FFT axis: coeff length N ⇒ kmax = N/2.
                push!(kmaxes, N ÷ 2)
            end
        end
    end

    return isempty(kmaxes) ? 0 : minimum(kmaxes)
end

"""
    _get_pencil_array_offsets(velocity::VectorField)

Get the global index offsets for this rank's portion of the PencilArray.
Returns a tuple of offsets (one per dimension). For serial execution or
non-PencilArrays, returns zeros.

In PencilArrays, axes_local contains the global index ranges for each dimension
on this rank. The offset is first(range) - 1 for 1-based indexing.
"""
function _get_pencil_array_offsets(velocity::VectorField)
    return _get_pencil_array_offsets_internal(first(velocity.components))
end

# Pencil transpose helpers and transpose-buffer cache.

# ============================================================================
# Pencil Transpose Support for Multi-dimensional FFTs
# Following PencilArrays transpose API for efficient parallel transforms
# ============================================================================

"""
    create_transpose_pencil(dist::Distributor, source_pencil::PencilArrays.Pencil, new_decomp_dims::Tuple)

Create a new Pencil with different decomposition dimensions for transpose operations.
This is essential for multi-dimensional FFTs where we need to change which dimensions
are local vs distributed.

# Arguments
- `dist`: Distributor with MPI configuration
- `source_pencil`: Original Pencil configuration
- `new_decomp_dims`: New dimensions to decompose (e.g., (1, 3) instead of (2, 3))

# Returns
- New Pencil object with the specified decomposition
"""
function create_transpose_pencil(dist::Distributor, source_pencil::PencilArrays.Pencil,
                                 new_decomp_dims::Tuple)
    if dist.size == 1
        return source_pencil  # No transpose needed for serial
    end

    try
        # Create new Pencil with different decomposition using PencilArrays API
        # Pencil(pen; decomp_dims=new_dims) shares memory buffers with original
        new_pencil = PencilArrays.Pencil(source_pencil; decomp_dims=new_decomp_dims)
        return new_pencil
    catch e
        # CRITICAL: Transpose pencils are required for correct distributed FFT operation.
        # Returning the original pencil would silently produce incorrect results.
        @error "Failed to create transpose pencil" exception=e new_decomp_dims=new_decomp_dims
        error("Failed to create transpose pencil with decomposition $new_decomp_dims. " *
              "This is required for correct distributed FFT operation with $(dist.size) processes. " *
              "Please check your PencilArrays installation or use serial execution.")
    end
end

"""
    transpose_pencil_data!(dest::PencilArrays.PencilArray, src::PencilArrays.PencilArray)

Perform MPI transpose operation between two PencilArrays with different decompositions.
Uses PencilArrays' optimized transpose! function.

# Arguments
- `dest`: Destination PencilArray (different decomposition than src)
- `src`: Source PencilArray

# Note
This is a key operation for multi-dimensional FFTs:
1. FFT along local dimension
2. Transpose to make another dimension local
3. FFT along new local dimension
4. Transpose back
"""
function transpose_pencil_data!(dest::PencilArrays.PencilArray, src::PencilArrays.PencilArray,
                                dist::Distributor)
    start_time = time()

    try
        # Use PencilArrays transpose! for optimized MPI communication
        PencilArrays.transpose!(dest, src)

        dist.performance_stats.transpose_time += time() - start_time
        dist.performance_stats.mpi_operations += 1
    catch e
        # CRITICAL: MPI transpose is essential for correct parallel FFT operation
        # A simple copy would produce incorrect results
        @error "PencilArrays transpose failed" exception=e
        error("MPI transpose operation failed with $(dist.size) processes. " *
              "This operation is essential for correct parallel FFT computation. " *
              "Please check your PencilArrays/MPI installation or use serial execution.")
    end

    return dest
end

# ============================================================================
# Transpose Buffer Cache for Zero-Allocation Transforms
# ============================================================================

"""
    TransposeBufferCache

Pre-allocated buffer cache for transpose operations during spectral transforms.
Avoids repeated allocations during time-stepping loop.
"""
mutable struct TransposeBufferCache
    # Cached PencilArrays for different configurations
    pencil_buffers::Dict{Tuple, PencilArrays.PencilArray}
    # Alternate grid endpoints only live while the field is reachable.
    field_grids::WeakKeyDict{Any, Dict{Tuple, PencilArrays.PencilArray}}
    # Statistics
    hits::Int
    misses::Int

    function TransposeBufferCache()
        new(Dict{Tuple, PencilArrays.PencilArray}(),
            WeakKeyDict{Any, Dict{Tuple, PencilArrays.PencilArray}}(), 0, 0)
    end
end

# Standalone callers can use the default cache. Field transforms use an owner-scoped cache.
const TRANSPOSE_CACHE = TransposeBufferCache()
const _DISTRIBUTOR_TRANSPOSE_CACHES = WeakKeyDict{Distributor, TransposeBufferCache}()

# Hard cap on distinct cached transpose buffers, mirroring `_SP_MEMO_CAP` (=256) in
# subsystems/subproblem_types.jl. The `:solve`/`:coupled_dct` keys are objectid- or
# shape-based; on the interpreted-RHS fallback (churning field objectids) the Dict would
# otherwise grow without bound — each miss allocs a full solve-pencil PencilArray and
# keeps it forever. On overflow we evict wholesale; subsequent steps repopulate the few
# buffers that are actually live.
const _TRANSPOSE_CACHE_CAP = 256

get_transpose_cache() = TRANSPOSE_CACHE

function get_transpose_cache(dist::Distributor)
    dist.closed && throw(ArgumentError("cannot transpose with a closed Distributor"))
    return get!(TransposeBufferCache, _DISTRIBUTOR_TRANSPOSE_CACHES, dist)
end

function _release_transpose_cache!(dist::Distributor)
    cache = pop!(_DISTRIBUTOR_TRANSPOSE_CACHES, dist, nothing)
    isnothing(cache) || _clear_transpose_buffers!(cache)
    return nothing
end

"""
    get_transpose_buffer!(cache::TransposeBufferCache, pencil::PencilArrays.Pencil,
                          dtype::Type, key::Tuple)

Get or create a transpose buffer for the given pencil configuration.
"""
function get_transpose_buffer!(cache::TransposeBufferCache, pencil::PencilArrays.Pencil,
                               dtype::Type, key::Tuple)
    full_key = (key..., dtype)

    if haskey(cache.pencil_buffers, full_key)
        cache.hits += 1
        return cache.pencil_buffers[full_key]
    end

    cache.misses += 1

    # Bound the cache (see `_TRANSPOSE_CACHE_CAP`): evict wholesale on overflow. Any
    # buffer still in use stays alive via the field/stash that references it — `empty!`
    # only drops the Dict's reference, exactly the `_SP_MEMO_CAP` memo-cache pattern.
    length(cache.pencil_buffers) >= _TRANSPOSE_CACHE_CAP && empty!(cache.pencil_buffers)

    # Create new PencilArray buffer
    buf = PencilArrays.PencilArray{dtype}(undef, pencil)
    fill!(buf, zero(dtype))

    cache.pencil_buffers[full_key] = buf
    return buf
end

"""
    transpose_multistep!(dest, src, cache, key) -> dest

`PencilArrays.transpose!` between two pencils whose decompositions differ in MORE
than one slot, by hopping through intermediate pencils that each differ from the
previous one in exactly one slot — the only difference `transpose!` accepts.

A 3-D mixed Fourier×Chebyshev field on a 2-D process mesh needs this: the PencilFFT
output pencil decomposes (Chebyshev, first Fourier) while `dist.pencil_solve`
decomposes the two trailing Fourier axes, so the two differ in BOTH slots and the
single direct transpose the solve-layout code used threw "pencil decompositions must
differ in at most one dimension". A 1-D process mesh has only one decomposed slot, so
it never hit this — which is why 3-D Chebyshev-Fourier ran on a slab and crashed on a
pencil mesh.

Falls through to a plain `transpose!` in the common ≤1-slot case, so the hot path is
unchanged. The hop sequence is derived from replicated pencil metadata, so every rank
performs the same collectives in the same order.
"""
function transpose_multistep!(dest::PencilArrays.PencilArray, src::PencilArrays.PencilArray,
                              cache::TransposeBufferCache, key::Tuple)
    spen  = PencilArrays.pencil(src)
    sdecT = Tuple(PencilArrays.decomposition(spen))
    ddecT = Tuple(PencilArrays.decomposition(PencilArrays.pencil(dest)))
    # Fast path (every ≤1-slot transpose, i.e. all serial-equivalent and all 1-D
    # process meshes): tuple compare only — no `collect`, so this stays allocation
    # free in the per-step solve-layout hot path.
    if length(sdecT) != length(ddecT) ||
       count(i -> sdecT[i] != ddecT[i], eachindex(ddecT)) <= 1
        PencilArrays.transpose!(dest, src)
        return dest
    end

    sdec  = collect(sdecT)
    ddec  = collect(ddecT)
    topo  = PencilArrays.topology(spen)
    gsize = PencilArrays.size_global(spen)
    D     = length(gsize)
    dtype = eltype(src)
    cur  = src
    cdec = sdec
    step = 0
    function hop!(next_dec)
        step += 1
        pen = PencilArrays.Pencil(topo, gsize, Tuple(next_dec);
                                  permute=PencilArrays.NoPermutation())
        buf = get_transpose_buffer!(cache, pen, dtype, (key..., :hop, step, Tuple(next_dec)))
        PencilArrays.transpose!(buf, cur)
        cur = buf
        cdec = next_dec
        return nothing
    end

    for i in eachindex(ddec)
        cdec[i] == ddec[i] && continue
        if ddec[i] in cdec
            # The axis we want in slot i is decomposed elsewhere: swap it out for a
            # currently-local axis first. One slot changes, so the transpose is legal.
            l = first(setdiff(1:D, cdec))
            hop!([d == ddec[i] ? l : d for d in cdec])
        end
        hop!([j == i ? ddec[i] : cdec[j] for j in eachindex(cdec)])
    end
    # Same decomposition now; this last transpose only reconciles the permutation.
    PencilArrays.transpose!(dest, cur)
    return dest
end

"""
    transpose_pencil_cached!(dest, src, dist::Distributor; cache=nothing)

Cached version of transpose_pencil_data! that reuses buffers.
"""
function transpose_pencil_cached!(dest::PencilArrays.PencilArray, src::PencilArrays.PencilArray,
                                  dist::Distributor)
    start_time = time()

    try
        # Use PencilArrays transpose! (already optimized)
        PencilArrays.transpose!(dest, src)

        dist.performance_stats.transpose_time += time() - start_time
        dist.performance_stats.mpi_operations += 1
    catch e
        # CRITICAL: MPI transpose is essential for correct parallel FFT operation
        # A simple copy would produce incorrect results (copyto! is NOT a transpose!)
        @error "PencilArrays cached transpose failed" exception=e
        error("MPI transpose operation failed with $(dist.size) processes. " *
              "This operation is essential for correct parallel FFT computation. " *
              "Please check your PencilArrays/MPI installation or use serial execution.")
    end

    return dest
end

function _clear_transpose_buffers!(cache::TransposeBufferCache)
    empty!(cache.pencil_buffers)
    empty!(cache.field_grids)
    cache.hits = cache.misses = 0
    return nothing
end

"""
    clear_transpose_cache!()

Clear the transpose buffer cache (useful for memory reclamation).
"""
function clear_transpose_cache!()
    _clear_transpose_buffers!(get_transpose_cache())
    foreach(_clear_transpose_buffers!, values(_DISTRIBUTOR_TRANSPOSE_CACHES))
    return nothing
end

"""
    transpose_cache_stats()

Get statistics about the transpose buffer cache.
"""
function transpose_cache_stats()
    hits = misses = num_buffers = memory_bytes = 0
    for cache in Iterators.flatten(((get_transpose_cache(),), values(_DISTRIBUTOR_TRANSPOSE_CACHES)))
        hits += cache.hits
        misses += cache.misses
        num_buffers += length(cache.pencil_buffers)
        memory_bytes += sum(sizeof ∘ parent, values(cache.pencil_buffers); init=0)
    end
    total = hits + misses
    return (; hits, misses, hit_rate = iszero(total) ? 0.0 : hits / total, num_buffers, memory_bytes)
end

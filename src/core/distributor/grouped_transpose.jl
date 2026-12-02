# Grouped PencilArray transpose support for CPU parallel execution.

# ============================================================================
# Grouped PencilArray Transposes (GROUP_TRANSPOSES for CPU)
# ============================================================================

"""
    GroupedPencilTransposeConfig

Configuration for grouped PencilArray transpose operations.
"""
mutable struct GroupedPencilTransposeConfig
    enabled::Bool
    min_fields::Int
    sync_before_transpose::Bool

    function GroupedPencilTransposeConfig()
        new(true, 2, false)
    end
end

const GROUPED_PENCIL_TRANSPOSE_CONFIG = GroupedPencilTransposeConfig()

"""
    set_grouped_pencil_transposes!(enabled::Bool; min_fields::Int=2, sync::Bool=false)

Enable or disable grouped PencilArray transposes for CPU parallelization.
"""
function set_grouped_pencil_transposes!(enabled::Bool; min_fields::Int=2, sync::Bool=false)
    GROUPED_PENCIL_TRANSPOSE_CONFIG.enabled = enabled
    GROUPED_PENCIL_TRANSPOSE_CONFIG.min_fields = min_fields
    GROUPED_PENCIL_TRANSPOSE_CONFIG.sync_before_transpose = sync
    return nothing
end

"""
    group_pencil_transpose!(dest_arrays::Vector{<:PencilArrays.PencilArray},
                            src_arrays::Vector{<:PencilArrays.PencilArray},
                            dist::Distributor)

Transpose multiple PencilArrays together using grouped MPI communication.

For CPU parallelization, this batches multiple PencilArray transposes into
fewer MPI calls by:
1. Stacking source data from all arrays
2. Performing grouped MPI.Alltoallv
3. Unstacking to destination arrays

Following GROUP_TRANSPOSES pattern but using PencilArrays infrastructure.
"""
function group_pencil_transpose!(dest_arrays::Vector{<:PencilArrays.PencilArray},
                                 src_arrays::Vector{<:PencilArrays.PencilArray},
                                 dist::Distributor)
    dist.closed && throw(ArgumentError("cannot transpose with a closed Distributor"))
    n = length(src_arrays)
    if n == 0
        return
    end

    @assert length(dest_arrays) == n "Destination and source arrays must have same length"

    # Optional synchronization
    if GROUPED_PENCIL_TRANSPOSE_CONFIG.sync_before_transpose
        MPI.Barrier(dist.comm)
    end

    # If grouping disabled or too few arrays, transpose individually
    if !GROUPED_PENCIL_TRANSPOSE_CONFIG.enabled || n < GROUPED_PENCIL_TRANSPOSE_CONFIG.min_fields
        for i in 1:n
            PencilArrays.transpose!(dest_arrays[i], src_arrays[i])
        end
        return
    end

    # Group by compatible pencil configurations
    groups = _group_pencil_arrays(src_arrays, dest_arrays)

    # Process groups in a RANK-INVARIANT order. Each `transpose!` is a collective
    # over the shared topology comm and is matched purely by program order on
    # every rank, so all ranks MUST issue the per-field transposes in the same
    # sequence. `Dict` iteration order is not a cross-rank contract, so sort the
    # groups by their (rank-invariant) minimum field index, and process the
    # field indices within each group in ascending order.
    ordered_groups = sort!(collect(values(groups)); by = minimum)

    for indices in ordered_groups
        sorted_indices = sort(indices)
        if length(sorted_indices) == 1
            i = sorted_indices[1]
            PencilArrays.transpose!(dest_arrays[i], src_arrays[i])
        else
            _batched_pencil_transpose!(dest_arrays, src_arrays, sorted_indices, dist)
        end
    end
end

"""
    _group_pencil_arrays(src_arrays, dest_arrays)

Group PencilArrays by compatible configurations for batched transpose.
"""
function _group_pencil_arrays(src_arrays::Vector{<:PencilArrays.PencilArray},
                              dest_arrays::Vector{<:PencilArrays.PencilArray})
    groups = Dict{Tuple, Vector{Int}}()

    for i in eachindex(src_arrays)
        src = src_arrays[i]
        dest = dest_arrays[i]

        # Key by GLOBAL source/dest pencil shapes and element type.
        # Global shapes are identical on every rank, so all ranks form the SAME
        # groups. Keying on rank-local `size_local` is unsafe: under an uneven
        # decomposition two fields can collide to the same local size on one
        # rank but not another, so ranks would partition the field list
        # differently and desynchronise the per-field collective `transpose!`
        # calls (hang/corruption). See group_pencil_transpose! for ordering.
        src_pencil = PencilArrays.pencil(src)
        dest_pencil = PencilArrays.pencil(dest)

        key = (
            PencilArrays.size_global(src_pencil),
            PencilArrays.size_global(dest_pencil),
            eltype(src), eltype(dest), typeof(parent(src)), typeof(parent(dest)),
            objectid(PencilArrays.topology(src_pencil)),
            objectid(PencilArrays.topology(dest_pencil)),
            PencilArrays.decomposition(src_pencil),
            PencilArrays.decomposition(dest_pencil),
            typeof(PencilArrays.permutation(src_pencil)),
            typeof(PencilArrays.permutation(dest_pencil)),
            PencilArrays.extra_dims(src), PencilArrays.extra_dims(dest),
        )

        if haskey(groups, key)
            push!(groups[key], i)
        else
            groups[key] = [i]
        end
    end

    return groups
end

"""
    _batched_pencil_transpose!(dest_arrays, src_arrays, indices, dist)

Perform batched transpose for a group of compatible PencilArrays.
"""
function _batched_pencil_transpose!(dest_arrays::Vector{<:PencilArrays.PencilArray},
                                    src_arrays::Vector{<:PencilArrays.PencilArray},
                                    indices::Vector{Int},
                                    dist::Distributor)
    if isempty(indices)
        return
    end

    dist.closed && throw(ArgumentError("cannot transpose with a closed Distributor"))
    source = src_arrays[first(indices)]
    destination = dest_arrays[first(indices)]
    # CPU/PencilArrays' trailing extra dimension is local and passes unchanged
    # through packing, exchange, and permutation. It coalesces the fields into
    # one Alltoallv without reproducing uneven-rank indexing in Tarang.
    if !(parent(source) isa Array && parent(destination) isa Array)
        for i in indices
            PencilArrays.transpose!(dest_arrays[i], src_arrays[i])
        end
        return
    end
    cache = _grouped_pencil_transpose_cache!(dist)
    key = (PencilArrays.pencil(source), PencilArrays.pencil(destination),
           eltype(source), PencilArrays.extra_dims(source), length(indices))
    workspace = get(cache, key, nothing)
    if workspace === nothing
        length(cache) >= _GROUPED_PENCIL_TRANSPOSE_CACHE_CAP && empty!(cache)
        workspace = _build_grouped_transpose_workspace(destination, source, length(indices))
        cache[key] = workspace
    end
    _execute_grouped_transpose!(workspace, dest_arrays, src_arrays, indices)
    return nothing
end

# Coordinator-owned, like Distributor planning: concurrent execution on the same
# distributor is unsupported. Weak keys do not keep finished simulations alive;
# close(dist) also releases these potentially large stacks immediately.
const _GROUPED_PENCIL_TRANSPOSE_CACHE = WeakKeyDict{Distributor, Dict{Tuple, Any}}()
const _GROUPED_PENCIL_TRANSPOSE_CACHE_LOCK = ReentrantLock()
const _GROUPED_PENCIL_TRANSPOSE_CACHE_CAP = 32

function _grouped_pencil_transpose_cache!(dist::Distributor)
    lock(_GROUPED_PENCIL_TRANSPOSE_CACHE_LOCK) do
        cache = get!(() -> Dict{Tuple, Any}(), _GROUPED_PENCIL_TRANSPOSE_CACHE, dist)
        return cache
    end
end

function _clear_grouped_pencil_transpose_cache!(dist::Distributor)
    lock(_GROUPED_PENCIL_TRANSPOSE_CACHE_LOCK) do
        delete!(_GROUPED_PENCIL_TRANSPOSE_CACHE, dist)
    end
    return nothing
end

struct GroupedPencilTransposeWorkspace{S,D,P}
    source::S
    destination::D
    transposition::P
end

function _build_grouped_transpose_workspace(destination, source, nfields)
    T = eltype(source)
    packed_source = PencilArrays.PencilArray{T}(undef, PencilArrays.pencil(source),
                                               PencilArrays.extra_dims(source)..., nfields)
    packed_destination = PencilArrays.PencilArray{T}(undef, PencilArrays.pencil(destination),
                                                    PencilArrays.extra_dims(destination)..., nfields)
    transposition = PencilArrays.Transpositions.Transposition(packed_destination, packed_source;
        method=PencilArrays.Transpositions.Alltoallv())
    return GroupedPencilTransposeWorkspace(packed_source, packed_destination, transposition)
end

function _execute_grouped_transpose!(workspace::GroupedPencilTransposeWorkspace,
                                     destinations, sources, indices)
    src = parent(workspace.source)
    dst = parent(workspace.destination)
    for (slot, index) in enumerate(indices)
        copyto!(selectdim(src, ndims(src), slot), parent(sources[index]))
    end
    PencilArrays.transpose!(workspace.transposition)
    for (slot, index) in enumerate(indices)
        copyto!(parent(destinations[index]), selectdim(dst, ndims(dst), slot))
    end
    return nothing
end

function _matching_transpose_grid(dest, src)
    dst_pen, src_pen = PencilArrays.pencil(dest), PencilArrays.pencil(src)
    return eltype(dest) === eltype(src) &&
           PencilArrays.extra_dims(dest) == PencilArrays.extra_dims(src) &&
           PencilArrays.size_global(dst_pen) == PencilArrays.size_global(src_pen) &&
           PencilArrays.topology(dst_pen) === PencilArrays.topology(src_pen) &&
           PencilArrays.permutation(dst_pen) === PencilArrays.permutation(src_pen)
end

"""
    group_transpose_fields!(fields::Vector, dist::Distributor, source_decomp::Tuple, dest_decomp::Tuple)

Transpose multiple fields together using grouped PencilArray operations.

This is a higher-level interface that works with field objects (e.g., ScalarField)
and their underlying PencilArrays. Fields must support `get_grid_data` and `set_grid_data!`.
"""
function group_transpose_fields!(fields::Vector, dist::Distributor,
                                 source_decomp::Tuple, dest_decomp::Tuple)
    if isempty(fields)
        return
    end

    # This function requires PencilArrays (MPI+CPU path)
    if !dist.use_pencil_arrays
        error("group_transpose_fields! requires PencilArrays (MPI+CPU). " *
              "For GPU or non-PencilArrays paths, use individual field transposes instead.")
    end

    dist.closed && throw(ArgumentError("cannot transpose with a closed Distributor"))
    src_arrays = PencilArrays.PencilArray[]
    dest_arrays = PencilArrays.PencilArray[]
    included_field_indices = Int[]
    field_grids = get_transpose_cache(dist).field_grids

    for (field_idx, field) in enumerate(fields)
        grid = get_grid_data(field)
        grid === nothing && continue
        field.domain === nothing && error("group_transpose_fields! requires fields with domain set")
        src = grid
        if !(grid isa PencilArrays.PencilArray)
            src = create_pencil(dist, global_shape(field.domain), source_decomp; dtype=eltype(grid))
            copyto!(parent(src), grid)
        end
        src_pen = PencilArrays.pencil(src)
        PencilArrays.decomposition(src_pen) == source_decomp ||
            throw(ArgumentError("source decomposition does not match the field's grid pencil"))
        if source_decomp == dest_decomp
            src === grid || set_grid_data!(field, src)
            continue
        end

        # Keep both endpoints private to the field. Restoring a layout
        # also restores its original PencilArray and any plan tied to that pencil.
        endpoints = Dict{Tuple, PencilArrays.PencilArray}
        grids = Base.ismutable(field) ? get!(endpoints, field_grids, field) : endpoints()
        grids[source_decomp] = src
        dest = get(grids, dest_decomp, nothing)
        if dest === nothing || !_matching_transpose_grid(dest, src)
            dest_pen = create_transpose_pencil(dist, src_pen, dest_decomp)
            dest = grids[dest_decomp] = PencilArrays.PencilArray{eltype(src)}(undef, dest_pen, PencilArrays.extra_dims(src)...)
        end
        push!(src_arrays, src)
        push!(dest_arrays, dest)
        push!(included_field_indices, field_idx)
    end

    # Perform grouped transpose
    group_pencil_transpose!(dest_arrays, src_arrays, dist)

    # Copy results back to fields using tracked indices
    # IMPORTANT: Preserve the PencilArray wrapper to maintain MPI distribution metadata.
    # Using copy(parent(...)) would strip the PencilArray wrapper, causing subsequent
    # PencilFFT/MPI operations to fail or produce incorrect results.
    for (dest_idx, field_idx) in enumerate(included_field_indices)
        # Keep the PencilArray - it contains MPI distribution info needed for PencilFFTs
        set_grid_data!(fields[field_idx], dest_arrays[dest_idx])
    end
end

# ============================================================================

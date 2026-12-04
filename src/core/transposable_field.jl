"""
    TransposableField - Efficient GPU+MPI distributed spectral transforms

This module implements the TransposableField pattern inspired by Oceananigans.jl
to enable efficient 2D pencil decomposition for distributed GPU computing.

## Design

TransposableField wraps a ScalarField and provides multi-layout transpose
capabilities for distributed FFTs. Each layout corresponds to a different
dimension being "local" (not decomposed):

- XLocal: x-dimension is local, y and z are distributed
- YLocal: y-dimension is local, x and z are distributed
- ZLocal: z-dimension is local, x and y are distributed

## 2D Decomposition (Oceananigans-style)

For a domain of size (Nx, Ny, Nz) with topology Rx × Ry:
- Each rank is identified by (rx, ry) where 0 ≤ rx < Rx and 0 ≤ ry < Ry
- Pencil transposes happen along rows (Ry processes) or columns (Rx processes)

## Async Communication Overlap

The module supports overlapping communication with computation:
1. Start async transpose (non-blocking MPI)
2. Compute interior FFT (data not involved in transpose)
3. Wait for transpose completion
4. Compute boundary FFT (data just received)

## Algorithm

Forward transform (physical → spectral):
1. Start in ZLocal layout [Nx/Rx, Ny/Ry, Nz]
2. FFT in z (local)
3. Transpose Z→Y: Pack → MPI.Ialltoallv! → Unpack (async possible)
4. Now in YLocal layout [Nx/Rx, Ny, Nz/Ry]
5. FFT in y (local)
6. Transpose Y→X: Pack → MPI.Ialltoallv! → Unpack (async possible)
7. Now in XLocal layout [Nx, Ny/Rx, Nz/Ry]
8. FFT in x (local)

Backward transform reverses this process.

## References
- Oceananigans.jl distributed GPU implementation
- 2DECOMP&FFT library concepts

## File Organization

This module is split into multiple files for maintainability:
- types.jl: Core type definitions
- shapes.jl: Local shape computation
- buffers.jl: Buffer allocation
- counts.jl: MPI count computation
- pack_unpack.jl: Data packing operations
- mpi.jl: MPI communication helpers
- sync.jl: Synchronous transpose operations
- async.jl: Asynchronous transpose operations
- transforms.jl: Distributed FFT operations
"""

# MPI, FFTW already in Tarang.jl

# Include all the split files
include("transpose/types.jl")
include("transpose/shapes.jl")
include("transpose/buffers.jl")
include("transpose/counts.jl")
include("transpose/pack_unpack.jl")
include("transpose/mpi.jl")
include("transpose/sync.jl")
include("transpose/async.jl")
include("transpose/transforms.jl")

# ============================================================================
# TransposableFieldStorage (deferred from field.jl due to type dependencies)
# ============================================================================

"""
    TransposableFieldStorage{G,C} <: AbstractFieldStorage

Storage marker for a distributed GPU field (GPU architecture, more than one
rank — see `_uses_transpose_storage`). Carries exactly the same fields
as `SerialFieldStorage` (`architecture`, `grid::G`, `coeff::C`, `current_layout`) — the field
accessors (`get_grid_data`, `set_grid_data!`, `get_coeff_data`,
`set_coeff_data!`) reach `:grid`/`:coeff` by hardcoded `getfield`/`setfield!`,
not by dispatch, so this struct needs no forwarding methods to be a fully
working storage backend.

Its only remaining job is to be a TYPE distinct from `SerialFieldStorage`, so
`storage_mode` can route a field to the explicit-transpose transform path
instead of PencilFFTs (which is CPU-only):

    storage_mode(::ScalarField{T, <:SerialFieldStorage})       = SerialStorage()
    storage_mode(::ScalarField{T, <:TransposableFieldStorage}) = TransposableStorage()

The actual transpose buffers, counts, communicators, topology and FFT plans
used to live here, one set per field. They now live on a Distributor-side
cache keyed by (global_shape, eltype) — see `transpose_workspace!` below —
because a `TransposableField` owns MPI sub-communicators (`MPI.Comm_split` is
collective), so per-field ownership would multiply that cost by field count
and force construction order to match across ranks. Keeping this struct to
just the arrays and their validity metadata means building a distributed GPU field performs no
collective MPI calls; the workspace is created lazily on first transform.
"""
mutable struct TransposableFieldStorage{G<:AbstractArray, C<:AbstractArray} <: AbstractFieldStorage
    architecture::AbstractArchitecture
    grid::G
    coeff::C
    current_layout::Symbol
end

# Preserve the three-argument construction API, as for SerialFieldStorage.
TransposableFieldStorage{G,C}(arch, grid, coeff) where {G,C} =
    TransposableFieldStorage{G,C}(arch, grid, coeff, :g)
TransposableFieldStorage(arch, grid::G, coeff::C) where {G<:AbstractArray,C<:AbstractArray} =
    TransposableFieldStorage{G,C}(arch, grid, coeff)

# Deferred storage_mode dispatch (TransposableFieldStorage is now defined).
# Stays in this file (rather than types.jl, which is loaded first) only
# for locality with the rest of the transpose subsystem it marks — it no
# longer depends on any type defined by the transpose/*.jl includes above.
storage_mode(::ScalarField{T, <:TransposableFieldStorage}) where T = TransposableStorage()

# ============================================================================
# Constructor
# ============================================================================

"""
    TransposableField(field::ScalarField; topology=nothing)

Create a TransposableField from an existing ScalarField.
Sets up buffers, counts, and communicators for distributed transpose operations.

# Arguments
- `field`: The ScalarField to wrap
- `topology`: Optional (Rx, Ry) tuple for 2D topology. If not provided, uses distributor mesh.
"""
function TransposableField(field::ScalarField; topology=nothing)
    dist = field.dist

    # Validate before the first collective (the topology split below): the basis
    # families, then the fixed-shape buffer rule, which rejects an rfft-halved
    # RealFourier axis. Both read only values every rank shares, so every rank
    # refuses identically instead of some failing while others enter MPI calls.
    if dist.size > 1 && field.domain !== nothing
        bases = field.domain.bases
        validate_mpi_fourier_only(bases, dist.size; use_pencil_arrays=false)
        _require_transposable_layout(field)
    end

    # Get global shape from field's domain
    gshape = if field.domain !== nothing
        global_shape(field.domain)
    else
        size(field["g"])
    end

    return _build_transpose_workspace(field, gshape, topology; check_field_grid=true)
end

# Padded grid products use the same transpose geometry at intermediate resolutions.
function _build_transpose_workspace(field::ScalarField, gshape, topology; check_field_grid=false)
    dist = field.dist
    arch = dist.architecture
    N = length(gshape)

    # TransposableField is designed for multi-dimensional distributed
    # transposes. Tarang's spectral Domain contract requires one process in 1D.
    if N == 1 && dist.size > 1
        error("TransposableField is not supported for 1D domains with MPI (nprocs=$(dist.size)). " *
              "1D domains have only one dimension which cannot be transposed. " *
              "Use a single process for 1D spectral transforms.")
    end
    # Spectral transforms use complex storage at the wrapped field's precision.
    # A Distributor may own fields with a dtype different from its default dtype.
    T = field.dtype <: Complex ? field.dtype : Complex{field.dtype}

    # Settle transport capability across the parent communicator. A check on
    # only a row or column could leave the other subgroups in a later transpose.
    if dist.size > 1 && is_gpu(arch)
        _require_device_aware_mpi(arch, dist.comm)
    end

    # Create 2D topology
    topo = if topology !== nothing
        Rx, Ry = topology
        create_topology_2d(dist.comm, Rx, Ry)
    elseif dist.mesh !== nothing && length(dist.mesh) >= 2
        create_topology_2d(dist.comm, dist.mesh[1], dist.mesh[2])
    elseif dist.size > 1 && dist.mesh !== nothing && length(dist.mesh) == 1
        create_topology_2d(dist.comm, dist.mesh[1], 1)
    elseif dist.size > 1
        # Auto-determine topology
        Rx, Ry = auto_topology(dist.size, N)
        create_topology_2d(dist.comm, Rx, Ry)
    else
        Topology2D()
    end

    # Every operation after the communicator split belongs to this constructor.
    # Capture local failures, agree over the parent communicator, then have every
    # rank release its sub-communicators in the same order before throwing.
    tf = nothing
    construction_error = nothing
    try
        buffers = TransposeBuffers{T,N}(arch)

        # Create counts with correct sizes for each transpose operation.
        if N >= 3
            zy_nprocs = max(topo.row_size, 1)
            yx_nprocs = max(topo.col_size, 1)
        else
            if topo.Rx > 1 && topo.Ry > 1
                zy_nprocs = max(topo.row_size, 1)
            else
                zy_nprocs = topo.row_size > 1 ? topo.row_size : max(topo.col_size, 1)
            end
            yx_nprocs = max(topo.col_size, 1)
        end
        counts = TransposeCounts(zy_nprocs, yx_nprocs)
        comms = TransposeComms(topo)
        local_shapes = compute_local_shapes_2d(gshape, topo)

        if dist.size > 1 && check_field_grid
            field_shape = size(field["g"])
            expected_shape = local_shapes[ZLocal]
            if field_shape != expected_shape
                error("TransposableField layout mismatch: field storage shape $field_shape " *
                      "does not match expected ZLocal shape $expected_shape for topology " *
                      "(Rx=$(topo.Rx), Ry=$(topo.Ry)). " *
                      "Ensure field allocation uses ZLocal decomposition: " *
                      "x decomposed by Rx, y decomposed by Ry, z local (for 3D); " *
                      "or use serial execution (nprocs=1).")
            end

            if N == 2 && topo.Rx > 1 && topo.Ry > 1
                @warn "TransposableField for 2D domain with 2D true mesh (Rx=$(topo.Rx), Ry=$(topo.Ry)): " *
                      "async transposes are NOT supported. Use blocking transposes " *
                      "(transpose_z_to_y!, transpose_y_to_x!) or distributed_forward_transform! " *
                      "with overlap=false. Async functions will error at runtime." maxlog=1
            end
        end

        async_state = AsyncTransposeState()
        fft_plans = Dict{TransposeLayout, Any}()
        tf = TransposableField{typeof(field), T, N}(
            field, buffers, counts, comms, topo, gshape, local_shapes, async_state, fft_plans,
            0.0, 0.0, 0.0, 0.0, 0, false
        )
        allocate_transpose_buffers!(tf)
        compute_transpose_counts!(tf)
    catch err
        construction_error = err
    end

    construction_failed = construction_error !== nothing
    if dist.size > 1 && MPI.Initialized() && !MPI.Finalized()
        construction_failed = MPI.Allreduce(construction_failed ? 1 : 0, MPI.MAX, dist.comm) != 0
    end

    if construction_failed
        free_topology_2d!(topo)
        construction_error === nothing && error(
            "TransposableField construction failed on another MPI rank; " *
            "all ranks released their transpose communicators.")
        throw(construction_error)
    end

    return tf
end

"""
    _transposable_field_unsupported_reason(bases, dtype) -> Union{Nothing, String}

Why a multi-rank `TransposableField` cannot transform a field with these bases
and element type, or `nothing` when it can. Its transposes and per-axis FFT/DCT
run on fixed full-size complex buffers whose result is copied straight into the
field's coefficient buffer, so every axis must keep its length. An rfft-halved
axis — a real field's RealFourier dim 1 (the first Fourier axis) — does not:
Tarang stores `rfft_len(N)` coefficients there. `validate_mpi_fourier_only`
cannot catch this (it is dtype-blind, and accepts the 3D layouts of the
multi-GPU DCT-I path), so the copy failed with a BoundsError on ranks whose
blocks disagreed while ranks whose blocks happened to match entered the
collectives and hung. A complex field's RealFourier axis is full-length C2C and
is supported.
"""
function _transposable_field_unsupported_reason(bases, dtype::Type)
    complex_now = dtype <: Complex
    for axis in eachindex(bases)
        basis = bases[axis]
        n = basis.meta.size
        op = forward_axis_op(basis, n, complex_now)
        if op.out_len != n
            return "axis $axis ($(nameof(typeof(basis))), $n points) stores $(op.out_len) " *
                   "coefficients for $dtype data (the rfft half spectrum), but TransposableField " *
                   "moves full-length complex spectra and needs every axis to keep its length. " *
                   "Use ComplexFourier, or a complex dtype. Under device=GPU() a 3D " *
                   "Fourier x Chebyshev field with RealFourier only on dim 1 is transformed by " *
                   "the dedicated multi-GPU DCT-I path, which forward_transform!/" *
                   "backward_transform! select automatically"
        end
        complex_now = op.out_complex
    end
    return nothing
end

"""
    _require_transposable_layout(field)

Throw if a multi-rank `TransposableField` cannot transform `field` (see
`_transposable_field_unsupported_reason`). Depends only on the bases and dtype,
which every rank shares, so it raises on every rank or on none — call it before
the first collective.
"""
function _require_transposable_layout(field::ScalarField)
    domain = field.domain
    domain === nothing && return nothing
    reason = _transposable_field_unsupported_reason(domain.bases, field.dtype)
    reason === nothing && return nothing
    error("TransposableField (nprocs=$(field.dist.size)) cannot transform field " *
          "$(repr(field.name)): $reason.")
end

"""
    transpose_workspace!(dist::Distributor, field::ScalarField) -> TransposableField

Cached transpose workspace for `field`'s global shape and element type.

A `TransposableField` owns two MPI sub-communicators (`MPI.Comm_split` is
collective), so one per field would consume `2 * nfields` communicators and
require every rank to allocate the same fields in the same order. Keying on
shape and eltype makes the workspace shared and the construction rank-uniform.

The wrapped `field` reference is repointed on each call: buffers, counts, and
communicators depend only on shape, but the transform reads and writes through
`tf.field`. Errors if the cached workspace still has an async transpose in
flight (`async_state.in_progress`) — repointing `tf.field` while a previous
field's async pack/transpose/unpack is unfinished would corrupt both fields'
staging buffers. Call `wait_transpose!` on the returned workspace before
starting a new async transpose on it.
"""
function transpose_workspace!(dist::Distributor, field::ScalarField)
    # Matches create_pencil's guard (core.jl): without it, a
    # transform reached after `close` would repopulate
    # transpose_workspace_cache and MPI.Comm_split fresh sub-communicators on
    # a Distributor that has already told every rank it is done — the exact
    # kind of post-close collective call `close` exists to make impossible.
    dist.closed && throw(ArgumentError("cannot create a transpose workspace from a closed Distributor"))
    gshape = field.domain !== nothing ? global_shape(field.domain) : size(field["g"])
    key = (gshape, field.dtype)
    ws = get!(dist.transpose_workspace_cache, key) do
        TransposableField(field)
    end
    # The workspace is shared by every field with this (shape, eltype), and
    # `ws.field` is about to be repointed below. If an async transpose is
    # still in flight on whichever field currently owns it, its staging
    # buffers (`ws.buffers`, `ws.async_state.request`) are live MPI state —
    # repointing `ws.field` out from under it would let the eventual
    # `wait_transpose!`/pack/unpack finish into (or read from) the WRONG
    # field, corrupting both. Nothing calls this outside a test today, but
    # the ordinary `forward_transform!`/`backward_transform!` dispatch now
    # reaches it, so a loud refusal here is load-bearing rather than
    # defensive dead code.
    if ws.async_state.in_progress
        error("transpose_workspace!: cannot repoint the cached workspace for shape $gshape " *
              "($(field.dtype)) to field $(repr(field.name)) — an async transpose is still " *
              "in flight on field $(repr(ws.field.name)), which shares this workspace. " *
              "Call wait_transpose!(ws) to complete the pending transpose before requesting " *
              "this workspace for a different field.")
    end
    ws.field = field
    return ws
end

"""
    make_transposable(field::ScalarField; kwargs...)

Helper function to create a TransposableField from a ScalarField.
"""
make_transposable(field::ScalarField; kwargs...) = TransposableField(field; kwargs...)

"""
    close(tf::TransposableField)

Collectively release the MPI sub-communicators owned by `tf`. Every rank in the
field's distributor must call `close` in the same order before `MPI.Finalize`.
The operation is idempotent. Garbage collection never performs this collective.
"""
function Base.close(tf::TransposableField)
    tf.closed && return nothing

    if tf.async_state.in_progress && MPI.Initialized() && !MPI.Finalized()
        wait_transpose!(tf)
    end

    empty!(tf.buffers.gpu_metadata)
    free_topology_2d!(tf.topology)
    tf.comms.zy_comm = nothing
    tf.comms.yx_comm = nothing
    tf.closed = true
    return nothing
end

Base.isopen(tf::TransposableField) = !tf.closed

@inline function _require_open(tf::TransposableField, operation::AbstractString)
    tf.closed && throw(ArgumentError(
        "$operation cannot use a closed TransposableField; construct a new wrapper."))
    return nothing
end

# ============================================================================
# MPI Communicator Creation (Legacy wrapper)
# ============================================================================

"""
    create_transpose_comms(dist::Distributor)

Create MPI sub-communicators for transpose operations.
This is a wrapper that creates a 2D topology internally.

WARNING: This function is deprecated. Prefer using `TransposableField` and call
`close(tf)` collectively when it is no longer needed. If you must use this function,
call `free_comms!(comms)` collectively when done to avoid MPI resource leaks.
"""
function create_transpose_comms(dist::Distributor)
    if dist.size == 1
        return TransposeComms()
    end

    if dist.mesh !== nothing && length(dist.mesh) >= 2
        topo = create_topology_2d(dist.comm, dist.mesh[1], dist.mesh[2])
    else
        Rx, Ry = auto_topology(dist.size, 3)
        topo = create_topology_2d(dist.comm, Rx, Ry)
    end

    return TransposeComms(topo)
end

# ============================================================================
# Accessor Functions
# ============================================================================

"""Get the current active layout"""
active_layout(tf::TransposableField) = tf.buffers.active_layout[]

"""Get the authoritative data array for the wrapper's current layout."""
function current_data(tf::TransposableField)
    # A one-rank distributed transform delegates to ScalarField's ordinary
    # basis-aware transform because grid and coefficient shapes can differ
    # (for example, a RealFourier half spectrum). No transpose buffer can
    # represent both shapes, so the wrapped field remains authoritative.
    if tf.field.dist.size == 1
        if tf.field.current_layout === :g
            return get_grid_data(tf.field)
        elseif tf.field.current_layout === :c
            return get_coeff_data(tf.field)
        end
        error("TransposableField has unsupported serial field layout " *
              "$(repr(tf.field.current_layout))")
    end

    layout = active_layout(tf)
    if layout == ZLocal
        return tf.buffers.z_local_data
    elseif layout == YLocal
        return tf.buffers.y_local_data
    else
        return tf.buffers.x_local_data
    end
end

"""Get local shape for specified layout"""
local_shape(tf::TransposableField, layout::TransposeLayout) = tf.local_shapes[layout]

"""Get global shape"""
global_shape(tf::TransposableField) = tf.global_shape

"""Get performance statistics"""
function get_transpose_stats(tf::TransposableField)
    return (
        total_transpose_time = tf.total_transpose_time,
        total_fft_time = tf.total_fft_time,
        total_pack_time = tf.total_pack_time,
        total_unpack_time = tf.total_unpack_time,
        num_transposes = tf.num_transposes,
        avg_transpose_time = tf.num_transposes > 0 ? tf.total_transpose_time / tf.num_transposes : 0.0
    )
end

"""Reset performance statistics"""
function reset_transpose_stats!(tf::TransposableField)
    tf.total_transpose_time = 0.0
    tf.total_fft_time = 0.0
    tf.total_pack_time = 0.0
    tf.total_unpack_time = 0.0
    tf.num_transposes = 0
end

# ============================================================================
# Exports
# ============================================================================

export TransposeLayout, XLocal, YLocal, ZLocal
export Topology2D, create_topology_2d, auto_topology, free_topology_2d!
export AsyncTransposeState
export TransposeBuffers, TransposeCounts, TransposeComms
export TransposableField
export make_transposable
export transpose_z_to_y!, transpose_y_to_z!, transpose_y_to_x!, transpose_x_to_y!
export async_transpose_z_to_y!, async_transpose_y_to_x!, wait_transpose!, is_transpose_complete
export distributed_forward_transform!, distributed_backward_transform!
export active_layout, current_data, local_shape
export pack_for_transpose!, unpack_from_transpose!
export compute_local_shapes, compute_local_shapes_2d, divide_evenly, local_range
export create_transpose_comms, free_comms!
export get_transpose_stats, reset_transpose_stats!
export get_active_buffers, swap_buffers!
# Basis-aware transform helpers
export transform_in_dim!, fft_in_dim!, dct_in_dim!, get_basis_for_dim

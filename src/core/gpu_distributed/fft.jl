# ============================================================================
# Distributed GPU FFT
# ============================================================================

"""
    DistributedGPUFFT

Distributed FFT using GPU computation and MPI communication.

For a domain decomposed along dimension `decomp_dim`:
- FFTs along other dimensions use the active GPU backend
- FFT along decomp_dim requires distributed transpose
- A distributed vector is gathered on rank zero's device for its FFT and scattered back
"""
mutable struct DistributedGPUFFT
    config::DistributedGPUConfig
    execution_lock::ReentrantLock
    workspace_queue::Union{Nothing, Tuple}

    # CPU FFTW plans and per-device/queue GPU transform workspaces
    local_plans::Dict{Tuple, Any}

    # Transpose buffers
    transpose_send::Union{Nothing, AbstractVector}
    transpose_recv::Union{Nothing, AbstractVector}
    transpose_work::Union{Nothing, AbstractArray}
    transform_work::Union{Nothing, AbstractArray}

    function DistributedGPUFFT(config::DistributedGPUConfig)
        new(config, ReentrantLock(), nothing, Dict{Tuple, Any}(), nothing, nothing, nothing, nothing)
    end
end

# Bare backend transforms borrow scratch through the active workspace scope.
# Give each distributed plan its own cache, partitioned by execution queue.
function _with_distributed_fft_workspace(transform!::F, output, input, dfft) where F
    lock(dfft.execution_lock) do
        arch = architecture(input)
        is_gpu(arch) || return transform!(output, input, dfft)
        ensure_device!(arch)
        key = (:gpu, arch.device, _gpu_workspace_queue(arch))
        if dfft.workspace_queue != key
            # A previous queue can still be unpacking into the output. Its
            # in-flight commands keep their buffers; this queue gets its own.
            dfft.transpose_send = dfft.transpose_recv = nothing
            dfft.transpose_work = dfft.transform_work = nothing
            dfft.workspace_queue = key
        end
        workspace = get!(IdDict{Any,Any}, dfft.local_plans, key)
        return task_local_storage(() -> transform!(output, input, dfft), _GPU_WORKSPACE_SCOPE,
                                  (current_task(), workspace))
    end
end

# Complex-to-complex transforms can use the destination as their working array.
# A destination with another precision or storage layout needs a separate buffer
# so that every dimension is computed in the input's transform precision.
function _distributed_fft_input!(output, input, dfft)
    size(output) == size(input) || throw(DimensionMismatch("distributed FFT input and output sizes must match"))
    arch = architecture(input)
    T = complex(promote_type(Float32, float(eltype(input))))
    if output isa array_type(arch, T) && _device_cache_token(output) == _device_cache_token(input)
        work = output
    else
        work = dfft.transform_work
        if !_matches_fft_work(work, input, T, size(input))
            work = dfft.transform_work = similar(input, T, size(input))
        end
    end
    if work !== input
        if eltype(work) === eltype(input)
            copyto!(work, input)
        else
            work .= input
        end
    end
    return work
end

function _matches_fft_work(work, input, T, dims)
    return work isa array_type(architecture(input), T) && size(work) == dims &&
           _device_cache_token(work) == _device_cache_token(input)
end

"""
    distributed_fft_forward!(output, input, dfft::DistributedGPUFFT)

Perform forward distributed FFT.

Strategy:
1. Local FFTs on non-distributed dimensions (CUFFT)
2. Distributed transpose to make decomp_dim local
3. Local FFT on decomp_dim (CUFFT)
4. Distributed transpose back to original layout
"""
function distributed_fft_forward!(output, input, dfft::DistributedGPUFFT)
    return _with_distributed_fft_workspace(_distributed_fft_forward!, output, input, dfft)
end

function _distributed_fft_forward!(output, input, dfft)
    config = dfft.config
    ndims_data = ndims(input)
    decomp_dim = config.decomp_dim

    # Step 1: Local FFTs on non-distributed dimensions
    current = _distributed_fft_input!(output, input, dfft)
    for dim in 1:ndims_data
        if dim != decomp_dim
            current = local_fft_dim!(current, dim, dfft)
        end
    end

    # Step 2: Distributed FFT on decomp_dim
    if config.size > 1
        # Need distributed transpose + local FFT + transpose back
        current = distributed_fft_dim!(current, decomp_dim, dfft, :forward)
    else
        # Serial: just do local FFT
        current = local_fft_dim!(current, decomp_dim, dfft)
    end

    if output !== current
        output .= current
    end
    return output
end

"""
    distributed_fft_backward!(output, input, dfft::DistributedGPUFFT)

Perform backward (inverse) distributed FFT.
"""
function distributed_fft_backward!(output, input, dfft::DistributedGPUFFT)
    return _with_distributed_fft_workspace(_distributed_fft_backward!, output, input, dfft)
end

function _distributed_fft_backward!(output, input, dfft)
    config = dfft.config
    ndims_data = ndims(input)
    decomp_dim = config.decomp_dim

    current = _distributed_fft_input!(output, input, dfft)

    # Step 1: Distributed inverse FFT on decomp_dim
    if config.size > 1
        current = distributed_fft_dim!(current, decomp_dim, dfft, :backward)
    else
        current = local_ifft_dim!(current, decomp_dim, dfft)
    end

    # Step 2: Local inverse FFTs on non-distributed dimensions
    for dim in ndims_data:-1:1
        if dim != decomp_dim
            current = local_ifft_dim!(current, dim, dfft)
        end
    end

    if output !== current
        output .= current
    end
    return output
end

"""
    local_fft_dim!(data, dim, dfft)

Perform a local FFT along dimension `dim` using the array’s backend.
"""
function local_fft_dim!(data, dim::Int, dfft::DistributedGPUFFT)
    return _local_distributed_fft!(data, dim, :forward, dfft)
end

"""
    local_ifft_dim!(data, dim, dfft)

Perform local inverse FFT along dimension `dim` using GPU.
"""
function local_ifft_dim!(data, dim::Int, dfft::DistributedGPUFFT)
    return _local_distributed_fft!(data, dim, :backward, dfft)
end

function _local_distributed_fft!(data, dim, direction, dfft)
    work = eltype(data) <: Complex ? data : complex.(data)
    isempty(work) && return work
    arch = architecture(work)
    is_gpu(arch) && return fft_in_dim!(work, dim, direction, arch)
    # Caller-owned output buffers can have different FFTW alignment.
    key = (eltype(work), size(work), strides(work), dim, direction)
    plan = get!(dfft.local_plans, key) do
        flags = FFTW.ESTIMATE | FFTW.UNALIGNED
        direction === :forward ? FFTW.plan_fft!(work, dim; flags) : FFTW.plan_ifft!(work, dim; flags)
    end
    return mul!(work, plan, work)
end

"""
    distributed_fft_dim!(data, dim, dfft, direction)

Perform distributed FFT along decomposed dimension.

Steps:
1. Transpose to make dimension local (all-to-all)
2. Local FFT
3. Transpose back to original layout (all-to-all)
"""
function distributed_fft_dim!(data, dim::Int, dfft::DistributedGPUFFT, direction::Symbol)
    return distributed_fft_cuda_aware!(data, dim, dfft, direction)
end

"""
    distributed_fft_staged!(data, dim, dfft, direction)

Distributed FFT with CPU staging for MPI communication.
"""
function distributed_fft_staged!(data, dim::Int, dfft::DistributedGPUFFT, direction::Symbol)
    is_gpu_array(data) && error(
        "Distributed FFTs on device arrays require GPU-aware MPI.")
    config = dfft.config
    arch = architecture(data)
    ndims(data) == 1 && config.size > 1 && return _distributed_vector_fft!(complex.(data), dfft, direction)

    # Step 1: Copy data to CPU
    cpu_data = on_architecture(CPU(), data)

    # Step 2: MPI all-to-all transpose
    transposed = mpi_alltoall_transpose(cpu_data, dim, config)

    # Step 3: Copy back to GPU for local FFT
    gpu_transposed = arch isa CPU ? transposed : on_architecture(arch, transposed)

    # Step 4: Local FFT on now-local dimension
    if direction == :forward
        result = local_fft_dim!(gpu_transposed, dim, dfft)
    else
        result = local_ifft_dim!(gpu_transposed, dim, dfft)
    end

    # Step 5: Copy to CPU for reverse transpose
    cpu_result = on_architecture(CPU(), result)

    # Step 6: MPI all-to-all reverse transpose
    final_cpu = mpi_alltoall_transpose_reverse(cpu_result, dim, config)

    # Step 7: Copy back to GPU
    return arch isa CPU ? final_cpu : on_architecture(arch, final_cpu)
end

# A vector has no second axis on which to redistribute its slabs. Assemble one
# complete line on rank zero's device, transform it there, then scatter the
# original block lengths. Only the root needs a global-size workspace.
function _distributed_vector_fft!(data, dfft, direction)
    config = dfft.config
    arch = architecture(data)
    gather_buffer = _collectively(config, "distributed vector FFT preparation") do
        size(data) == config.local_shape || throw(DimensionMismatch(
            "expected a local vector of size $(config.local_shape), got $(size(data))"))
        synchronize_device!(arch)
        config.rank == 0 || return nothing
        n = only(config.global_shape)
        work = dfft.transpose_work
        if !_matches_fft_work(work, data, eltype(data), (n,))
            work = dfft.transpose_work = similar(data, n)
        end
        counts = [divide_evenly(n, config.size, rank) for rank in 0:config.size-1]
        return MPI.VBuffer(work, counts)
    end
    MPI.Gatherv!(data, gather_buffer, config.comm)
    scatter_buffer = _collectively(config, "distributed vector FFT") do
        config.rank == 0 || return nothing
        work = gather_buffer.data
        result = direction === :forward ? local_fft_dim!(work, 1, dfft) : local_ifft_dim!(work, 1, dfft)
        synchronize_device!(arch)
        return MPI.VBuffer(result, gather_buffer.counts, gather_buffer.displs)
    end
    MPI.Scatterv!(scatter_buffer, data, config.comm)
    return data
end

function _ensure_transpose_buffers!(dfft::DistributedGPUFFT, data, buf_size)
    send = dfft.transpose_send
    if send === nothing || eltype(send) !== eltype(data) || length(send) < buf_size ||
       architecture(send) != architecture(data) || _device_cache_token(send) != _device_cache_token(data)
        # Allocate both before publishing to leave a usable pair if allocation fails.
        dfft.transpose_send, dfft.transpose_recv = similar(data, buf_size), similar(data, buf_size)
    end
    return nothing
end

"""
    distributed_fft_cuda_aware!(data, dim, dfft, direction)

Distributed FFT with CUDA-aware MPI (direct GPU transfers).

This implementation uses direct GPU buffer MPI operations when CUDA-aware MPI is available,
avoiding costly CPU staging. The algorithm:
1. Pack GPU data into contiguous send buffer
2. Direct MPI.Alltoallv! on GPU buffers
3. Unpack into transposed layout
4. Local FFT on GPU
5. Reverse transpose via MPI
"""
function distributed_fft_cuda_aware!(data, dim::Int, dfft::DistributedGPUFFT, direction::Symbol)
    config = dfft.config
    arch = architecture(data)
    _require_device_aware_mpi(arch, config.comm; enabled=config.cuda_aware_mpi, probe=_verify_device_aware_mpi)
    ndims(data) == 1 && return _distributed_vector_fft!(data, dfft, direction)

    if !is_gpu_array(data)
        @warn "CUDA-aware MPI called with non-GPU data, falling back to staged" maxlog=1
        return distributed_fft_staged!(data, dim, dfft, direction)
    end

    comm = config.comm

    # Get data dimensions
    dims = size(data)

    # Compute transposed dimensions and buffer sizes
    transposed_dims = _compute_transposed_dims(dims, dim, config)
    send_elements = prod(dims)
    recv_elements = prod(transposed_dims)
    buf_size = max(send_elements, recv_elements)

    _ensure_transpose_buffers!(dfft, data, buf_size)

    # Step 1: Pack data into send buffer. The direction is passed explicitly: it
    # cannot be inferred from the shape when global_n == 1 (see the CUDA override).
    _gpu_pack_for_transpose!(dfft.transpose_send, data, dim, config; reverse=false)

    # CRITICAL: Synchronize GPU before MPI to ensure pack kernels have completed
    synchronize_device!(arch)

    # Step 2: Compute send/recv counts for all-to-all
    send_counts, recv_counts, send_displs, recv_displs = _compute_alltoall_counts(dims, dim, config)

    # Step 3: Direct GPU all-to-all via CUDA-aware MPI
    sendbuf = MPI.VBuffer(dfft.transpose_send, send_counts, send_displs)
    recvbuf = MPI.VBuffer(dfft.transpose_recv, recv_counts, recv_displs)
    MPI.Alltoallv!(sendbuf, recvbuf, comm)

    # Step 4: Unpack into transposed layout using GPU kernels
    gpu_transposed = dfft.transpose_work
    if !_matches_fft_work(gpu_transposed, data, eltype(data), transposed_dims)
        gpu_transposed = dfft.transpose_work = similar(data, transposed_dims)
    end
    _gpu_unpack_from_transpose!(gpu_transposed, dfft.transpose_recv, dim, config; reverse=false)

    # Step 5: Local FFT on now-local dimension
    if direction == :forward
        result = local_fft_dim!(gpu_transposed, dim, dfft)
    else
        result = local_ifft_dim!(gpu_transposed, dim, dfft)
    end

    # Step 6: Pack for reverse transpose (result has transposed_dims shape)
    _gpu_pack_for_transpose!(dfft.transpose_send, result, dim, config; reverse=true)

    # CRITICAL: Synchronize GPU before MPI to ensure pack kernels have completed
    synchronize_device!(arch)

    # Step 7: Reverse all-to-all — REVERSE-orientation counts (split along `dim`,
    # assemble along `other_dim`), matching the reverse pack and
    # mpi_alltoall_transpose_reverse. Using the forward `_compute_alltoall_counts`
    # here mis-segments the Alltoallv on nprocs>=4 / non-divisible splits.
    rev_send_counts, rev_recv_counts, rev_send_displs, rev_recv_displs =
        _compute_alltoall_counts_reverse(size(result), dim, config)
    sendbuf_r = MPI.VBuffer(dfft.transpose_send, rev_send_counts, rev_send_displs)
    recvbuf_r = MPI.VBuffer(dfft.transpose_recv, rev_recv_counts, rev_recv_displs)
    MPI.Alltoallv!(sendbuf_r, recvbuf_r, comm)

    # Step 8: Unpack back to original layout using GPU kernels
    _gpu_unpack_from_transpose!(data, dfft.transpose_recv, dim, config; reverse=true)

    return data
end

"""
    _verify_cuda_aware_mpi()

Runtime verification that CUDA-aware MPI actually works.
Performs a small test transfer to verify functionality.
"""
const _CUDA_AWARE_MPI_VERIFIED = Ref{Union{Nothing, Bool}}(nothing)

_verify_device_aware_mpi(::AbstractArchitecture) = _verify_cuda_aware_mpi()

function _verify_cuda_aware_mpi()
    _CUDA_AWARE_MPI_VERIFIED[] !== nothing && return _CUDA_AWARE_MPI_VERIFIED[]

    try
        if !has_cuda()
            _CUDA_AWARE_MPI_VERIFIED[] = false
            return false
        end
        result = check_cuda_aware_mpi()
        _CUDA_AWARE_MPI_VERIFIED[] = result
        return result
    catch e
        @debug "CUDA-aware MPI verification failed: $e"
        _CUDA_AWARE_MPI_VERIFIED[] = false
        return false
    end
end

"""
    _gpu_pack_for_transpose!(send_buf, data, dim, config; reverse=nothing)

Pack data into contiguous buffer for MPI all-to-all transpose.
Default implementation - overridden by CUDA extension for GPU data.
`reverse` names the transpose direction (`nothing`: infer it from the shape).
"""
function _gpu_pack_for_transpose!(send_buf, data, dim::Int, config::DistributedGPUConfig;
                                  reverse::Union{Nothing, Bool}=nothing)
    # Default: simple copy for CPU data
    copyto!(send_buf, vec(data))
end

"""
    _gpu_unpack_from_transpose!(output, recv_buf, dim, config; reverse=nothing)

Unpack received buffer into correctly-shaped output array after MPI all-to-all.
Default implementation - overridden by CUDA extension for GPU data.

For forward transpose: `dim` is the dimension being assembled (now fully local).
For reverse transpose: `dim` is passed as-is from the caller context.
`reverse` names the direction; when `nothing` it is inferred from the output
shape vs config, which is ambiguous for a decomposed axis of length 1.
"""
function _gpu_unpack_from_transpose!(output, recv_buf, dim::Int, config::DistributedGPUConfig;
                                     reverse::Union{Nothing, Bool}=nothing)
    # Default CPU implementation: copy from flat buffer
    copyto!(vec(output), recv_buf)
end

"""
    _compute_alltoall_counts(dims, dim, config)

Compute send/recv counts and displacements for all-to-all transpose.

The transpose makes `dim` fully local (assembling from all ranks) and splits
`other_dim` among ranks. Send counts reflect how much of our local data goes
to each rank (split along other_dim). Recv counts reflect how much each rank
contributes to our transposed array (their portion along dim).
"""
function _compute_alltoall_counts(dims::Tuple, dim::Int, config::DistributedGPUConfig)
    nprocs = config.size
    rank = config.rank
    ndims_data = length(dims)
    global_n = config.global_shape[dim]
    local_n = dims[dim]

    # Determine the dimension that will become distributed after transpose
    other_dim = dim == ndims_data ? 1 : ndims_data
    other_n = dims[other_dim]

    # Product of all dimensions except dim and other_dim
    remaining = _alltoall_slab_extent(dims, dim, other_dim)

    # Our chunk of other_dim after transpose
    chunk_other_me = div(other_n, nprocs) + (rank < mod(other_n, nprocs) ? 1 : 0)

    send_counts = Vector{Int}(undef, nprocs)
    recv_counts = Vector{Int}(undef, nprocs)
    send_displs = Vector{Int}(undef, nprocs)
    recv_displs = Vector{Int}(undef, nprocs)

    send_offset = 0
    recv_offset = 0

    for p in 0:(nprocs-1)
        # Chunk of other_dim that rank p will own after transpose
        chunk_other_p = div(other_n, nprocs) + (p < mod(other_n, nprocs) ? 1 : 0)

        # Chunk of dim that rank p currently owns
        local_n_p = div(global_n, nprocs) + (p < mod(global_n, nprocs) ? 1 : 0)

        # We send chunk_other_p indices of other_dim (with all our local_n and remaining)
        send_counts[p+1] = chunk_other_p * local_n * remaining

        # We receive local_n_p indices of dim from rank p (with our chunk_other_me and remaining)
        recv_counts[p+1] = local_n_p * chunk_other_me * remaining

        send_displs[p+1] = send_offset
        recv_displs[p+1] = recv_offset

        send_offset += send_counts[p+1]
        recv_offset += recv_counts[p+1]
    end

    return send_counts, recv_counts, send_displs, recv_displs
end

"""
    _compute_transposed_dims(dims, dim, config)

Compute dimensions after transpose operation.
"""
function _compute_transposed_dims(dims::Tuple, dim::Int, config::DistributedGPUConfig)
    nprocs = config.size
    rank = config.rank
    global_n = config.global_shape[dim]

    new_dims = collect(dims)
    new_dims[dim] = global_n  # Now fully local

    # Another dimension becomes distributed — use this rank's actual chunk size
    other_dim = dim == length(dims) ? 1 : length(dims)
    other_n = dims[other_dim]
    new_dims[other_dim] = div(other_n, nprocs) + (rank < mod(other_n, nprocs) ? 1 : 0)

    return Tuple(new_dims)
end


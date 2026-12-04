"""
    Transform Transposable - TransposableField transform planning

This file contains functions for planning FFT transforms for
TransposableField layouts.
"""

# ============================================================================
# TransposableField Transform Planning
# ============================================================================

"""
    _plan_local_axis_fft(arch, CT, shape, dim) -> plan

Plan the in-layout FFT along `dim` for a `TransposableField` buffer of element
type `CT` and local `shape`.

Two methods rather than five copies of `if is_gpu(arch) … else … end`: the host
method builds the FFTW plan, and the device method defers to `TarangCUDAExt`,
which creates the plan lazily from the resident array type.
"""
_plan_local_axis_fft(::GPU, ::Type, ::Tuple, ::Int) = :gpu_pending

function _plan_local_axis_fft(::CPU, ::Type{CT}, shape::Tuple, dim::Int) where {CT}
    return FFTW.plan_fft(zeros(CT, shape...), dim; flags=FFTW.MEASURE)
end

"""
    plan_transposable_transforms!(tf)

Create and cache the per-axis FFT plans in `tf.fft_plans`. The keys
`XLocal`, `YLocal`, and `ZLocal` identify transforms in x, y, and z.
Each plan uses the buffer shape at the stage where that axis is local.
"""
function plan_transposable_transforms!(tf)
    # Access the TransposableField's internal shapes
    arch = tf.buffers.architecture
    # Use the field's actual element type for FFTW plans (not always ComplexF64).
    # Extract T from the buffers rather than a type parameter to avoid load-order issues.
    T = eltype(tf.buffers.z_local_data !== nothing ? tf.buffers.z_local_data :
               tf.buffers.y_local_data !== nothing ? tf.buffers.y_local_data :
               tf.buffers.x_local_data)
    CT = T <: Complex ? T : Complex{T}

    # Plan for each layout based on which dimension is local
    ndim = length(tf.global_shape)

    # Plans are keyed by transform axis. On a 2D slab the first local FFT
    # runs on the starting ZLocal buffer and the other uses YLocal.
    plan_buffers = if ndim == 2 && tf.topology.Rx == 1
        (ZLocal, YLocal)
    elseif ndim == 2 && tf.topology.Ry == 1
        (YLocal, ZLocal)
    elseif ndim == 2
        (XLocal, YLocal)
    elseif ndim == 3
        (XLocal, YLocal, ZLocal)
    else
        ()
    end
    keys_by_axis = (XLocal, YLocal, ZLocal)
    for (dim, buffer) in enumerate(plan_buffers)
        key = keys_by_axis[dim]
        haskey(tf.fft_plans, key) && continue
        tf.fft_plans[key] =
            _plan_local_axis_fft(arch, CT, tf.local_shapes[buffer], dim)
    end

    return tf
end

"""
    setup_distributed_transforms!(dist::Distributor, domain::Domain)

Setup distributed transforms using TransposableField for GPU+MPI parallelism.
This is called when using GPU architecture with MPI.
"""
function setup_distributed_transforms!(dist::Distributor, domain::Domain)
    if !is_gpu(dist.architecture) || dist.size == 1
        return  # Only needed for distributed GPU
    end

    # Create DistributedGPUConfig if needed
    if dist.distributed_gpu_config === nothing
        gshape = global_shape(domain)
        config = DistributedGPUConfig(dist.comm, gshape;
                                       cuda_aware_mpi=_device_aware_mpi(dist.architecture))
        dist.distributed_gpu_config = config
    end

    @info "Distributed transforms setup for GPU+MPI" rank=dist.rank size=dist.size
end


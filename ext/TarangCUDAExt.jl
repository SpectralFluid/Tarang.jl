"""
    TarangCUDAExt - CUDA GPU support extension for Tarang.jl

This extension is automatically loaded when CUDA.jl is available.
It provides GPU implementations of:
- Array allocation and data movement
- FFT transforms using CUFFT
- DCT transforms for Chebyshev basis
- Mixed Fourier-Chebyshev transforms
- Element-wise kernels using KernelAbstractions
- Nonlinear term evaluation on GPU

The extension is organized into the following files:
- config.jl: GPU configuration and tensor core support
- memory.jl: Memory pool and pinned memory management
- architecture.jl: GPU architecture implementation and data movement
- transforms.jl: Field transforms and FFT plans
- dct.jl: per-dimension FFT plans + shared plan/scratch caches
- mixed_transforms.jl: Mixed Fourier-Chebyshev transform plans
- kernels.jl: Element-wise and fused GPU kernels
- batched_fft.jl: Batched FFT support
- utils.jl: Utility functions, dealiasing, memory management
- batched_matsolvers.jl: batched dense LU (cuBLAS strided-batched getrf/getrs) for BatchedDenseLU
"""
module TarangCUDAExt

import Tarang
using Tarang: AbstractArchitecture, AbstractSerialArchitecture, GPU, CPU
using Tarang: device, array_type, architecture, on_architecture, workgroup_size, launch!, KernelOperation
using Tarang: synchronize, unsafe_free!, has_cuda
using Tarang: ScalarField, VectorField, Distributor, Domain, Basis
using Tarang: get_local_data, set_local_data!
using Tarang: get_grid_data, get_coeff_data, set_grid_data!, set_coeff_data!
using Tarang: is_gpu_array, should_use_gpu_fft
using Tarang: _gpu_chebyshev_deriv!
using Tarang: RealFourier, ComplexFourier, ChebyshevT, Legendre
using Tarang: DistributedGPUFFT
import Tarang: ensure_device!
# Note: global_shape and coefficient_shape are NOT imported - transform functions
# use local array sizes (size(data_g), size(data_c)) for MPI correctness
# Note: coefficient_eltype, gpu_multiply_fields!, local_fft_dim!, local_ifft_dim!
# are not exported from Tarang - access them via Tarang.function_name prefix

using Random
using MPI
import CUDA
import AbstractFFTs, LinearAlgebra
using CUDA: CUDABackend, CuArray, CuDevice, CuMatrix, CuVector, device!, synchronize as cuda_sync
using CUDA: CuStream, default_stream, @sync
using CUDA.CUFFT
using CUDA.CUBLAS
import KernelAbstractions
using KernelAbstractions: @kernel, @index, @Const

# Bind the shared spectral transform code to the CUDA array and FFT APIs.
using CUDA: CuArray as DeviceArray, CuMatrix as DeviceMatrix, CuDevice as NativeDevice
const DeviceRuntime = CUDA
const DeviceFFT = CUFFT
Tarang._gpu_workspace_queue(::GPU{CuDevice}) = CUDA.stream()
function Tarang._record_kernel_completion(::GPU{CuDevice})
    event = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
    CUDA.record(event)
    return Tarang._KernelCompletion(CUDA.synchronize, event)
end
_transform_cache(cache) = Tarang._gpu_workspace_cache(cache; task_local=false)

# Include sub-modules in dependency order
include("cuda/config.jl")
include("cuda/memory.jl")
include("cuda/architecture.jl")
include("cuda/dct.jl")
include("gpu/fft_plans.jl")
include("gpu/resample.jl")
include("gpu/cheb_deriv.jl")
include("gpu/mixed_transforms.jl")
include("cuda/kernels.jl")
include("cuda/pencil.jl")
include("gpu/transpose.jl")
include("cuda/nccl_transpose.jl")  # NCCL-based transpose for pencil decomposition
include("cuda/dct_distributed.jl")  # Distributed DCT for multi-GPU Chebyshev transforms
include("cuda/transforms.jl")
include("cuda/batched_fft.jl")
include("cuda/utils.jl")
include("cuda/batched_matsolvers.jl")  # BatchedDenseLU GPU methods (batched Fourier-mode LU)
include("cuda/transpose_kernels.jl")  # TransposableField GPU support

# ============================================================================
# Exports
# ============================================================================

# GPU Configuration and Device Management
export ensure_device!  # Multi-GPU device context management
export enable_tensor_cores!, disable_tensor_cores!
export async_copy_to_gpu!, async_copy_to_cpu!

# FFT plans and transforms
export GPUFFTPlan, GPUTransformCache
export plan_gpu_fft, gpu_forward_fft!, gpu_backward_fft!
export get_gpu_fft_plan, clear_gpu_transform_cache!
export gpu_fft_async!, gpu_ifft_async!

# Batched FFT
export BatchedGPUFFTPlan, BATCHED_FFT_CACHE
export plan_batched_gpu_fft, get_batched_fft_plan
export batched_fft!, batched_ifft!, clear_batched_fft_cache!

# Pencil Decomposition for distributed GPU transforms
export PencilDecomposition
export rank_to_grid, grid_to_rank, compute_pencil_shapes
export current_orientation, set_orientation!, current_local_shape

# NCCL Transpose for pencil decomposition
export NCCLTransposeBuffer
export transpose_z_to_y!, transpose_y_to_z!
export transpose_y_to_x!, transpose_x_to_y!
export nccl_alltoall!
export compute_transpose_counts!, finalize_nccl_transpose!

# NOTE: the DCT-**II**/III family (GPUDCTPlan, OptimizedGPUDCTPlan,
# GPUDCTPlanDim, the even-odd reorder kernels and their twiddle kernels) has
# been removed. Tarang's Chebyshev basis is DCT-**I** (REDFT00) on the
# Gauss-Lobatto grid; that transform is `gpu_dct1_along_dim!` in
# ext/gpu/cheb_deriv.jl, which the mixed and distributed drivers both call.

# Distributed DCT (multi-GPU Chebyshev transforms)
export DistributedDCTPlan
export distributed_forward_dct!, distributed_backward_dct!
export finalize_distributed_dct_plan!

# Distributed GPU transform dispatch
export is_distributed_gpu, needs_distributed_dct
export get_or_create_distributed_dct_plan, get_or_create_pencil
export distributed_gpu_forward_transform!, distributed_gpu_backward_transform!
export clear_distributed_dct_plan_cache!

# Dimension-by-dimension FFT plans
export GPUFFTPlanDim
export plan_gpu_fft_dim
export gpu_fft_dim!, gpu_ifft_dim!

# Mixed Fourier-Chebyshev transforms
export GPUMixedTransformPlan, GPU_MIXED_TRANSFORM_CACHE
export plan_gpu_mixed_transform, get_gpu_mixed_transform_plan
export clear_gpu_mixed_transform_cache!
export gpu_mixed_forward_transform!, gpu_mixed_backward_transform!

# Basic kernels
export gpu_add!, gpu_sub!, gpu_mul!, gpu_scale!, gpu_axpy!, gpu_linear_combination!
export GPU_ADD_OP, GPU_SUB_OP, GPU_MUL_OP, GPU_SCALE_OP, GPU_AXPY_OP, GPU_LINEAR_COMB_OP

# Fused kernels
export gpu_rk_stage!, gpu_axpby!, gpu_fma!
export gpu_scale_multiply!, gpu_dealias_multiply!, gpu_triple_product!
export gpu_conj_multiply!, gpu_squared_magnitude!
export gpu_kinetic_energy_2d!, gpu_kinetic_energy_3d!
export gpu_grad_mag_sq_2d!, gpu_viscous_damping!

# Utility functions
# NOTE: For array allocation and data transfers, use:
#   - Base.zeros(arch, T, dims...) / Base.ones(arch, T, dims...)
#   - Tarang.on_architecture(arch, array) for data transfers
# The to_gpu/to_cpu functions are internal to this extension - use on_architecture instead.
export allocate_gpu_data
export gpu_fft_2d_forward!, gpu_fft_2d_backward!, gpu_fft_3d_forward!, gpu_fft_3d_backward!
export create_dealiasing_mask_gpu, apply_dealiasing_gpu!
export gpu_memory_info, check_gpu_memory

# Internal allocation helpers are NOT exported - use Base.zeros/ones/similar with GPU arch instead
# These functions are internal: _ext_gpu_zeros, _ext_gpu_ones, _ext_gpu_similar, _ext_gpu_fill

# Transpose kernels for TransposableField
export pack_for_transpose_kernel_3d!, pack_for_transpose_kernel_2d!
export unpack_from_transpose_kernel_3d!, unpack_from_transpose_kernel_2d!
export gpu_pack_for_transpose!, gpu_unpack_from_transpose!

# ============================================================================
# Extension initialization
# ============================================================================
# Everything that cannot be expressed as a dispatch-differentiated method
# (zero-arg functions, same-signature replacements, solver registration) is
# registered through hooks here. This also fixes GPU solver activation:
# `Base.get_extension` inside Tarang.__init__ always ran BEFORE this extension
# loaded, so CUDA_AVAILABLE was never set.
function __init__()
    # GPU()/has_cuda() are dispatch-differentiated (Tarang._gpu_device /
    # Tarang._cuda_functional methods in architecture.jl); only the pieces that
    # cannot be expressed as more-specific methods are registered here.
    # Transform backends are dispatched, not registered: see the
    # `Tarang._gpu_{forward,backward}_transform_backend!(::GPU, …)` methods in
    # cuda/transforms.jl.
    Tarang._activate_gpu_solvers!()
    return nothing
end

end # module TarangCUDAExt

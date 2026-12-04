# ============================================================================
# GPU Chebyshev derivative via DCT-I using the device FFT
# ============================================================================
#
# DCT-I via rfft (symmetric extension trick):
#   For N-point input x, build extension z of length M = 2(N-1):
#     z[k] = x[k]       for k = 1..N
#     z[N+k] = x[N-k]   for k = 1..N-2  (interior mirror)
#   Then real(rfft(z))[k] == DCT-I(x)[k]  (imaginary parts cancel by symmetry)
#
# The real FFT computes REDFT00 on either backend. The derivative recurrence
# and its scratch arrays stay on the selected device.
#
# Kernel indexing: every kernel except the derivative recurrence is a pure
# element map, launched with a 2-D ndrange covering the whole matrix — one
# thread per ELEMENT. (They used to be one thread per COLUMN with a serial
# inner loop, which left the device ~99% idle at 2D sizes: a 128×128 mixed
# field has batch = 65.) Only `_cheb_coeff_to_deriv_kernel!` keeps the
# per-column layout, because its recurrence is inherently serial along the
# transform axis.
# ============================================================================

# Plan cache: keyed by (device, n, batch, T). The device MUST be part of the key —
# the work buffers and FFT plan are allocated on whichever device is
# current at build time, so a plan built on device 0 must never be reused on device 1
# (illegal cross-device access). Guarded by a lock for concurrent first-touch inserts.
# NOTE: the cached plan's work_* buffers are shared across calls with the same key, so
# concurrent derivative calls on the SAME (device,n,batch,T) must not overlap — the
# transform layer is single-threaded per field (consistent with the rest of Tarang).
const _GPU_CHEB_DERIV_CACHE = Dict{Any, Any}()
const _GPU_CHEB_DERIV_LOCK = ReentrantLock()

# The DCT-only core (`_dct1_batch_mat!`) touches only `work_ext`/`work_cx`, so
# those two are allocated eagerly; `work_real`/`work_deriv` (derivative
# recurrence scratch) and `work_perm` (axis != 1 staging / packed re-im input)
# are allocated LAZILY on first use — a plain-transform plan, or an
# axis == 1/order == 1 derivative plan, never pays for buffers it cannot touch.
# Lazy init is single-threaded-safe by the same contract as the buffers
# themselves (see the cache NOTE above); a racing double-alloc would only
# waste one buffer, never corrupt data.
mutable struct GPUChebyshevDerivPlan{T}
    const n::Int                            # points along transform dimension
    const batch::Int                        # product of all other dimensions
    const work_ext::DeviceMatrix{T}             # (2*(n-1), batch) extension buffer
    const work_cx::DeviceMatrix{Complex{T}}     # (n, batch) rfft output
    work_real::Union{Nothing, DeviceMatrix{T}}  # (n, batch) raw DCT-I / recurrence ping
    work_deriv::Union{Nothing, DeviceMatrix{T}} # (n, batch) derivative coefficients
    work_perm::Union{Nothing, DeviceMatrix{T}}  # (n, batch) permuted / packed staging
    const rfft_plan::Any                    # real FFT along dim 1 of work_ext
end

function _get_gpu_cheb_deriv_plan(n::Int, batch::Int, ::Type{T}) where {T<:AbstractFloat}
    key = (_current_device_id(), n, batch, T)
    return lock(_GPU_CHEB_DERIV_LOCK) do
        cache = _transform_cache(_GPU_CHEB_DERIV_CACHE)
        p = get(cache, key, nothing)
        if p === nothing
            M = 2 * (n - 1)
            work_ext  = DeviceRuntime.zeros(T,          M, batch)
            work_cx   = DeviceRuntime.zeros(Complex{T}, n, batch)
            rfft_plan = DeviceFFT.plan_rfft(work_ext, (1,))
            p = GPUChebyshevDerivPlan{T}(n, batch, work_ext, work_cx,
                                         nothing, nothing, nothing, rfft_plan)
            cache[key] = p
        end
        p::GPUChebyshevDerivPlan{T}
    end
end

@inline function _plan_work!(plan::GPUChebyshevDerivPlan{T}, ::Val{slot}) where {T,slot}
    buf = getfield(plan, slot)
    buf === nothing || return buf::DeviceMatrix{T}
    buf = DeviceRuntime.zeros(T, plan.n, plan.batch)
    setfield!(plan, slot, buf)
    return buf
end

# ---------------------------------------------------------------------------
# KernelAbstractions kernels (all operate on (n, batch) matrices)
# ---------------------------------------------------------------------------

"""Build DCT-I symmetric extension: (n, batch) → (2*(n-1), batch).
Element map over the EXTENSION, ndrange = (2*(n-1), batch)."""
@kernel function _dct1_ext_kernel!(work, @Const(inp), n, batch)
    i, j = @index(Global, NTuple)
    # i in 1..n copies; i = n+k (k = 1..n-2) mirrors inp[n-k] = inp[2n-i].
    @inbounds work[i, j] = inp[ifelse(i <= n, i, 2n - i), j]
end

"""Fused reverse + symmetric extension (forward DCT-I head), ndrange = (2*(n-1), batch):
work = sym-extension of reverse(inp). rev[i] = inp[n+1-i]; ext at i = n+k is
rev[n-k] = inp[k+1] = inp[i-n+1]."""
@kernel function _dct1_reverse_ext_kernel!(work, @Const(inp), n, batch)
    i, j = @index(Global, NTuple)
    @inbounds work[i, j] = inp[ifelse(i <= n, n - i + 1, i - n + 1), j]
end

"""Fused endpoint-double + symmetric extension (backward DCT-I head),
ndrange = (2*(n-1), batch). The mirrored region only touches interior rows
(src = 2..n-1), so the doubling condition never fires there."""
@kernel function _dct1_prescale_ext_kernel!(work, @Const(inp), n, batch)
    i, j = @index(Global, NTuple)
    @inbounds begin
        src = ifelse(i <= n, i, 2n - i)
        work[i, j] = inp[src, j] * ifelse(src == 1 || src == n, 2, 1)
    end
end

"""Extract real part of complex matrix, ndrange = (n, batch)."""
@kernel function _extract_real_kernel!(out, @Const(cx), n, batch)
    i, j = @index(Global, NTuple)
    @inbounds out[i, j] = real(cx[i, j])
end

"""Fused extract-real + forward DCT-I normalization on raw REDFT00 output,
ndrange = (n, batch): multiply by 1/(N-1) and half-weight the two endpoints."""
@kernel function _dct1_extract_normalize_kernel!(out, @Const(cx), n, batch, inv_nm1::T) where {T}
    i, j = @index(Global, NTuple)
    @inbounds out[i, j] = real(cx[i, j]) * inv_nm1 * ifelse(i == 1 || i == n, T(0.5), T(1))
end

"""Fused extract-real + reverse + ×½ (inverse DCT-I tail), ndrange = (n, batch):
out[i,j] = real(cx[n+1-i, j]) / 2."""
@kernel function _dct1_extract_finalize_kernel!(out, @Const(cx), n, batch)
    i, j = @index(Global, NTuple)
    @inbounds out[i, j] = real(cx[n - i + 1, j]) / 2
end

"""Pack a complex (n, batch) matrix as a real (n, 2*batch) matrix — re parts in
columns 1..batch, im parts in batch+1..2*batch — so ONE batched DCT-I covers
both. ndrange = (n, 2*batch)."""
@kernel function _cheb_pack_reim_kernel!(out, @Const(cx), n, batch)
    i, j = @index(Global, NTuple)
    # Both reads are clamped in-bounds so the select can be branch-free.
    @inbounds out[i, j] = ifelse(j <= batch, real(cx[i, min(j, batch)]),
                                 imag(cx[i, max(j - batch, 1)]))
end

"""Inverse of `_cheb_pack_reim_kernel!`: recombine the two column blocks into a
complex (n, batch) matrix. ndrange = (n, batch)."""
@kernel function _cheb_unpack_reim_kernel!(cx, @Const(re_im), n, batch)
    i, j = @index(Global, NTuple)
    @inbounds cx[i, j] = Complex(re_im[i, j], re_im[i, j + batch])
end

# A column in the axis-first matrix visits the same non-axis indices as the
# original array. `leading` is the product of dimensions before that axis.
# Fuse that index mapping with packing, avoiding a full complex permutation.
@kernel function _cheb_pack_permuted_reim_kernel!(out, @Const(cx), n, batch, leading)
    i, j = @index(Global, NTuple)
    index = 1 + (j - 1) % leading + (i - 1) * leading +
            ((j - 1) ÷ leading) * leading * n
    @inbounds begin
        value = cx[index]
        out[i, j] = real(value)
        out[i, j + batch] = imag(value)
    end
end

@kernel function _cheb_unpack_permuted_reim_kernel!(cx, @Const(re_im), n, batch, leading)
    i, j = @index(Global, NTuple)
    index = 1 + (j - 1) % leading + (i - 1) * leading +
            ((j - 1) ÷ leading) * leading * n
    @inbounds cx[index] = Complex(re_im[i, j], re_im[i, j + batch])
end

"""
Chebyshev coefficient → derivative coefficient recurrence.

Reads raw DCT-I output (shape n×batch), writes derivative coefficients.
Mirrors the recurrence in `chebyshev_derivative_1d!` exactly:
  - Normalize by inv_nm1 = 1/(N-1), halve the last endpoint (c_{N-1})
  - Recurrence: c'_{k-1} = 2k*c_k + c'_{k+1}, k = N-1 down to 1
  - Halve c'_0, apply domain scale, un-normalize both endpoints

One thread per COLUMN (ndrange = batch): the recurrence is serial in k.
"""
@kernel function _cheb_coeff_to_deriv_kernel!(deriv, @Const(coeff), n, batch,
                                               inv_nm1::T, scale::T) where {T}
    j = @index(Global)
    if j <= batch
        @inbounds begin
            # Every element of `deriv` is written EXACTLY ONCE and never read
            # back: the recurrence chains through two rolling registers instead
            # of the output array. The earlier formulation (write the raw
            # recurrence, then patch deriv[1]/deriv[n] with scalar statements
            # around a scale loop) was MISCOMPILED by the KernelAbstractions
            # CPU codegen — its no-alias/ivdep assumptions let the compiler
            # reorder the same-slot read-modify-writes, and deriv[1] came out
            # unscaled (caught by test_gpu_dct1_kernels_cpu.jl, which runs this
            # very kernel object against chebyshev_derivative_1d!). Single-
            # write form is immune on every backend, and faster.
            #
            # Net factors of the old dance: deriv[1] (/2 then ×2) → ×scale
            # exactly (halving/doubling by 2 is exact in binary FP);
            # deriv[n] → ×2·scale, but its raw value is always 0.
            deriv[n, j] = zero(T)
            raw2 = zero(T)   # raw c'_{k+2}
            raw1 = zero(T)   # raw c'_{k+1}
            for k in n-1:-1:1
                # last endpoint c_{N-1} is halved
                s = coeff[k+1, j] * inv_nm1 * ifelse(k + 1 == n, T(0.5), T(1))
                raw0 = 2 * T(k) * s + raw2
                deriv[k, j] = raw0 * scale
                raw2 = raw1
                raw1 = raw0
            end
        end
    end
end

# ---------------------------------------------------------------------------
# Derivatives on (n, batch) matrices: one forward/backward transform pair
# ---------------------------------------------------------------------------

"""
`out_mat === inp_mat` is allowed: the input is fully consumed by the first
kernel (into `work_ext`) and `out_mat` is only written by the last one.
"""
function _apply_gpu_cheb_deriv_nth!(inp_mat::DeviceMatrix{T}, out_mat::DeviceMatrix{T},
                                     scale::Float64, order::Int,
                                     plan::GPUChebyshevDerivPlan{T}) where {T}
    if order == 0
        out_mat === inp_mat || copyto!(out_mat, inp_mat)
        return out_mat
    end
    workspace = (work_ext=plan.work_ext, work_cx=plan.work_cx,
                 work_real=_plan_work!(plan, Val(:work_real)),
                 work_deriv=_plan_work!(plan, Val(:work_deriv)),
                 rfft_plan=plan.rfft_plan)
    return _cheb_deriv_pipeline!(inp_mat, out_mat, scale, order, workspace,
                                 Tarang.architecture(inp_mat))
end

# Backend-independent orchestration lets the real kernels and transform count
# be verified with FFTW on CPU when no CUDA device is available.
function _cheb_deriv_pipeline!(inp_mat::AbstractMatrix{T}, out_mat::AbstractMatrix{T},
                                scale::Float64, order::Int, workspace, arch) where {T}
    if order == 0
        out_mat === inp_mat || copyto!(out_mat, inp_mat)
        return out_mat
    end
    n, batch = size(inp_mat)
    M     = 2 * (n - 1)
    inv_nm1 = T(1.0 / (n - 1))
    sc_T    = T(scale)

    # Step 1: fused reverse (ascending → descending CGL grid) + symmetric extension
    Tarang._enqueue_kernel!(arch, _dct1_reverse_ext_kernel!, workspace.work_ext, inp_mat, n, batch;
            ndrange=(M, batch))

    # Step 2: batched rfft along dim 1 → DCT-I output
    mul!(workspace.work_cx, workspace.rfft_plan, workspace.work_ext)

    # Step 3: extract real part → Chebyshev coefficients (raw)
    work_real, work_deriv = workspace.work_real, workspace.work_deriv
    Tarang._enqueue_kernel!(arch, _extract_real_kernel!, work_real, workspace.work_cx, n, batch;
            ndrange=(n, batch))

    # Step 4: recurrence → derivative coefficients in work_deriv
    Tarang._enqueue_kernel!(arch, _cheb_coeff_to_deriv_kernel!, work_deriv, work_real,
            n, batch, inv_nm1, sc_T; ndrange=batch)

    # The first recurrence produces inverse-DCT input: normalized derivative
    # coefficients with a doubled constant endpoint and zero highest mode.
    # Later recurrences ignore the constant mode, so this representation can
    # stay in coefficient space with normalization 1. Ping-pong is essential:
    # each recurrence reads the coefficient immediately above the row it writes.
    coeffs, spare = work_deriv, work_real
    for _ in 2:order
        Tarang._enqueue_kernel!(arch, _cheb_coeff_to_deriv_kernel!, spare, coeffs,
                n, batch, one(T), sc_T; ndrange=batch)
        coeffs, spare = spare, coeffs
    end

    # Step 5: symmetric extension of derivative coefficients (no reversal)
    Tarang._enqueue_kernel!(arch, _dct1_ext_kernel!, workspace.work_ext, coeffs, n, batch;
            ndrange=(M, batch))

    # Step 6: batched rfft again → DCT-I of derivative coefficients
    mul!(workspace.work_cx, workspace.rfft_plan, workspace.work_ext)

    # Step 7: fused extract real + reverse back + scale by 1/2
    Tarang._enqueue_kernel!(arch, _dct1_extract_finalize_kernel!, out_mat, workspace.work_cx, n, batch;
            ndrange=(n, batch))

    return out_mat
end

# ---------------------------------------------------------------------------
# Shared permutation / packed-re-im scaffolds
#
# Real nonleading axes stage through a permutation buffer. Complex axes fold
# that mapping into real/imaginary packing. Both present an axis-first real
# matrix to the shared DCT and derivative cores.
# ---------------------------------------------------------------------------

"""
    _permuted_axis_apply!(core!, dest, src, axis, plan)

Permute `src` so `axis` comes first — staged through the plan's lazily
allocated `work_perm` — run `core!` on the resulting `(n, batch)` matrix IN
PLACE, and un-permute into `dest`. CONTRACT: `core!` must not touch
`work_perm` other than through the matrix it is handed (the DCT and derivative
cores only use `work_ext`/`work_cx`/`work_real`/`work_deriv`).
"""
function _permuted_axis_apply!(core!::F, dest::DeviceArray{T,N}, src::DeviceArray{T,N},
                               axis::Int, plan::GPUChebyshevDerivPlan{T}) where {F,T,N}
    n, batch = plan.n, plan.batch
    other_dims = ntuple(i -> i < axis ? i : i + 1, N - 1)
    perm  = (axis, other_dims...)
    iperm = invperm(perm)
    perm_shape = ntuple(i -> size(src, perm[i]), N)

    work_perm = _plan_work!(plan, Val(:work_perm))
    in_perm = reshape(work_perm, perm_shape)
    permutedims!(in_perm, src, perm)
    mat = reshape(work_perm, n, batch)
    core!(mat)
    permutedims!(dest, reshape(mat, perm_shape), iperm)
    return dest
end

"""
    _packed_reim_apply!(core!, out_mat, in_mat, plan2, n, batch, arch)

Pack a complex `(n, batch)` matrix as a real `(n, 2*batch)` matrix (re parts in
columns 1..batch, im in batch+1..2*batch) into `plan2`'s `work_perm`, run
`core!` on the packed matrix in place, and recombine into `out_mat`. `plan2`
must be the `(n, 2*batch)` plan. `out_mat === in_mat` is allowed — the pack
kernel fully consumes the input before `core!` runs.
"""
function _packed_reim_apply!(core!::F, out_mat, in_mat,
                             plan2::GPUChebyshevDerivPlan{T},
                             n::Int, batch::Int, arch) where {F, T}
    packed = reshape(_plan_work!(plan2, Val(:work_perm)), n, 2 * batch)
    Tarang._enqueue_kernel!(arch, _cheb_pack_reim_kernel!, packed, in_mat, n, batch;
            ndrange=(n, 2 * batch))
    core!(packed)
    Tarang._enqueue_kernel!(arch, _cheb_unpack_reim_kernel!, out_mat, packed, n, batch;
            ndrange=(n, batch))
    return out_mat
end

"""
    _permuted_axis_apply_complex!(core!, dest, src, axis, plan2, arch)

Complex variant of `_permuted_axis_apply!`: pack/unpack kernels also map the
axis-first indices, using only `plan2`'s real `work_perm`. The pack consumes the
entire input before the unpack writes, so `dest === src` remains safe.
"""
function _permuted_axis_apply_complex!(core!::F, dest::DeviceArray{Complex{T},N},
                                       src::DeviceArray{Complex{T},N}, axis::Int,
                                       plan2::GPUChebyshevDerivPlan{T}, arch) where {F,T,N}
    n = size(src, axis)
    batch = prod(size(src)) ÷ n
    leading = stride(src, axis)
    packed = reshape(_plan_work!(plan2, Val(:work_perm)), n, 2 * batch)
    Tarang._enqueue_kernel!(arch, _cheb_pack_permuted_reim_kernel!, packed, src, n, batch, leading;
            ndrange=(n, batch))
    core!(packed)
    Tarang._enqueue_kernel!(arch, _cheb_unpack_permuted_reim_kernel!, dest, packed, n, batch, leading;
            ndrange=(n, batch))
    return dest
end

# ---------------------------------------------------------------------------
# Main dispatch: overrides Tarang._gpu_chebyshev_deriv! for DeviceArray
# ---------------------------------------------------------------------------

"""
    _gpu_cheb_deriv_into!(dest, data_g::DeviceArray{<:AbstractFloat}, axis, order, scale)

Batched real Chebyshev derivative, written directly into `dest` (same shape and
eltype as `data_g`; `dest === data_g` is allowed). The permutation staging for
`axis != 1` runs through the cached plan's `work_perm` buffer — no per-call
device allocation anywhere on this path.
"""
function _gpu_cheb_deriv_into!(dest::DeviceArray{T}, data_g::DeviceArray{T}, axis::Int,
                               order::Int, scale::Float64) where {T<:AbstractFloat}
    n  = size(data_g, axis)
    batch = prod(size(data_g)) ÷ n
    batch == 0 && return dest   # empty block: cuFFT cannot plan an empty batch
    plan = _get_gpu_cheb_deriv_plan(n, batch, T)

    if axis == 1
        in_mat  = reshape(data_g, n, batch)
        out_mat = reshape(dest, n, batch)
        _apply_gpu_cheb_deriv_nth!(in_mat, out_mat, scale, order, plan)
    else
        _permuted_axis_apply!(dest, data_g, axis, plan) do mat
            _apply_gpu_cheb_deriv_nth!(mat, mat, scale, order, plan)
        end
    end
    return dest
end

"""
    _gpu_cheb_deriv_complex_into!(dest, data_g::DeviceArray{<:Complex}, axis, order, scale)

Complex Chebyshev derivative: the DCT-I workspace is real-only, so pack the real
and imaginary parts as EXTRA BATCH COLUMNS — one (n, 2*batch) matrix — and run a
single batched derivative over both, then recombine. (The transform is linear;
this replaces the old `real.(x)` / `imag.(x)` / `complex.(re, im)` version that
allocated ~10 full arrays and ran the whole DCT chain twice.)
"""
function _gpu_cheb_deriv_complex_into!(dest::DeviceArray{Complex{T}}, data_g::DeviceArray{Complex{T}},
                                       axis::Int, order::Int, scale::Float64) where {T<:AbstractFloat}
    n  = size(data_g, axis)
    batch = prod(size(data_g)) ÷ n
    batch == 0 && return dest   # empty block: cuFFT cannot plan an empty batch
    arch  = Tarang.architecture(data_g)
    plan2 = _get_gpu_cheb_deriv_plan(n, 2 * batch, T)
    core! = packed -> _apply_gpu_cheb_deriv_nth!(packed, packed, scale, order, plan2)

    if axis == 1
        _packed_reim_apply!(core!, reshape(dest, n, batch), reshape(data_g, n, batch),
                            plan2, n, batch, arch)
    else
        _permuted_axis_apply_complex!(core!, dest, data_g, axis, plan2, arch)
    end
    return dest
end

function Tarang._gpu_chebyshev_deriv!(result::Tarang.ScalarField,
                                       operand::Tarang.ScalarField,
                                       data_g::DeviceArray, axis::Int, order::Int,
                                       scale::Float64)
    n  = size(data_g, axis)

    if n <= 1
        result_data = Tarang.get_grid_data(result)
        if result_data !== nothing
            fill!(result_data, zero(eltype(result_data)))
        end
        return true
    end

    T = eltype(data_g)

    # Select the operand's device before allocating work buffers
    # / building the plan / launching kernels. The plan cache is keyed by DeviceRuntime.device()
    # at call time, so without this a multi-GPU run whose current device != data_g's device
    # would build the plan and scratch on the wrong device and then mix cross-device buffers.
    ensure_device!(Tarang.architecture(data_g))

    # The derivative writes STRAIGHT into the result's grid buffer (allocated
    # here only if missing or mis-shaped — steady-state calls reuse it).
    result_data = Tarang.get_grid_data(result)
    if !(result_data isa DeviceArray) || eltype(result_data) != T ||
       size(result_data) != size(data_g)
        Tarang.set_grid_data!(result, DeviceRuntime.zeros(T, size(data_g)...))
        result_data = Tarang.get_grid_data(result)
    end

    if T <: Complex
        # COMPLEX grid data (e.g. a ComplexFourier × Chebyshev field): packed
        # re/im batch — see _gpu_cheb_deriv_complex_into!.
        _gpu_cheb_deriv_complex_into!(result_data, data_g, axis, order, scale)
    else
        _gpu_cheb_deriv_into!(result_data, data_g, axis, order, scale)
    end

    return true
end

# ============================================================================
# Standalone DCT-I (REDFT00) along a dimension — extracted from the verified
# Chebyshev-derivative DCT-I building blocks above.
# ============================================================================
#
# The first-derivative path `_apply_gpu_cheb_deriv_nth!` performs:
#     reverse+extension → rfft → extract-real   (forward DCT-I)
#     → recurrence (norm + endpoint half-weight + derivative + un-normalize)
#     → extension → rfft → extract-real+reverse+½  (inverse DCT-I)
#
# Here we lift JUST the transform (NOT the derivative recurrence) into a plain
# forward/backward DCT-I that matches the CPU `_chebyshev_forward` /
# `_chebyshev_backward` convention exactly (see chebyshev.jl):
#
#   forward  = REDFT00 · (1/(N-1)) · (½ at endpoints) · (odd-index sign flip)
#   backward = (odd-index sign flip) · (×2 at endpoints) · REDFT00 · ½
#
# Convention judgment call (documented):
#   The verified GPU derivative code bridges Tarang's `-cos(πj/(N-1))` grid to
#   FFTW's `+cos(πj/(N-1))` grid by REVERSING the data in grid space, whereas
#   the CPU path applies `_flip_odd_indices_along_axis!` on the coefficients.
#   These are algebraically identical:  REDFT00(reverse(x))[k] = (-1)^k REDFT00(x)[k],
#   i.e. a grid reversal == an odd-degree coefficient sign flip. The reversal is
#   fused into the head/tail kernels (`_dct1_reverse_ext_kernel!` forward,
#   `_dct1_extract_finalize_kernel!` backward), and the (1/(N-1)) norm with the
#   endpoint half/double weights into `_dct1_extract_normalize_kernel!` /
#   `_dct1_prescale_ext_kernel!` — the SAME constants the recurrence kernel uses.

"""
    _dct1_batch_mat!(out_mat, in_mat, direction, plan, arch)

Shared 3-launch DCT-I core on (n, batch) matrices: head kernel (fused
reverse/prescale + symmetric extension) → batched rfft → tail kernel (fused
extract + normalize/finalize). `out_mat === in_mat` is allowed — the head
kernel fully consumes the input before the tail writes.
"""
function _dct1_batch_mat!(out_mat::DeviceMatrix{T}, in_mat::DeviceMatrix{T}, direction::Symbol,
                          plan::GPUChebyshevDerivPlan{T}, arch) where {T}
    n, batch = plan.n, plan.batch
    M = 2 * (n - 1)
    inv_nm1 = T(1.0 / (n - 1))

    if direction === :forward
        Tarang._enqueue_kernel!(arch, _dct1_reverse_ext_kernel!, plan.work_ext, in_mat, n, batch;
                ndrange=(M, batch))
        mul!(plan.work_cx, plan.rfft_plan, plan.work_ext)
        Tarang._enqueue_kernel!(arch, _dct1_extract_normalize_kernel!, out_mat, plan.work_cx, n, batch,
                inv_nm1; ndrange=(n, batch))
    elseif direction === :backward
        Tarang._enqueue_kernel!(arch, _dct1_prescale_ext_kernel!, plan.work_ext, in_mat, n, batch;
                ndrange=(M, batch))
        mul!(plan.work_cx, plan.rfft_plan, plan.work_ext)
        Tarang._enqueue_kernel!(arch, _dct1_extract_finalize_kernel!, out_mat, plan.work_cx, n, batch;
                ndrange=(n, batch))
    else
        error("direction must be :forward or :backward, got $direction")
    end
    return out_mat
end

"""
    gpu_dct1_along_dim!(output, input, dim, direction) -> output

Plain DCT-I (REDFT00, 1/(N-1) norm, endpoint half-weight, odd-index sign flip)
along `dim` of a DeviceArray, `:forward` or `:backward`. Real arrays run one batched
DCT-I; complex arrays pack re/im as extra batch columns and run ONE batched
DCT-I of width 2·batch (the transform is linear and real-coefficient). The
transform axis is viewed first as an (N, batch) matrix; the cached
`GPUChebyshevDerivPlan` supplies the symmetric-extension/rfft workspace and the
permutation buffer. Matches the CPU Chebyshev DCT-I convention in
`chebyshev.jl` (see the comment block above for the grid-reversal ==
odd-flip equivalence).

NOTE: this is the plain transform only — it does NOT truncate/zero-pad the
coefficient axis. `size(output) == size(input)` is required.
"""
function gpu_dct1_along_dim!(output::DeviceArray{T,N}, input::DeviceArray{T,N},
                             dim::Int, direction::Symbol) where {T<:AbstractFloat,N}
    ensure_device!(Tarang.architecture(input))
    @assert size(output) == size(input) "gpu_dct1_along_dim!: output and input must match size"
    @assert 1 <= dim <= N "dim must be between 1 and $N"

    n = size(input, dim)

    if n <= 1
        output === input || copyto!(output, input)
        return output
    end

    batch = prod(size(input)) ÷ n
    # batch == 0: an empty block (e.g. an over-decomposed pencil). Nothing to
    # transform, and cuFFT cannot plan an empty batch (CUFFT_INVALID_SIZE).
    batch == 0 && return output
    arch  = Tarang.architecture(input)
    plan  = _get_gpu_cheb_deriv_plan(n, batch, T)

    if dim == 1
        _dct1_batch_mat!(reshape(output, n, batch), reshape(input, n, batch),
                         direction, plan, arch)
    else
        _permuted_axis_apply!(output, input, dim, plan) do mat
            _dct1_batch_mat!(mat, mat, direction, plan, arch)
        end
    end
    return output
end

function gpu_dct1_along_dim!(output::DeviceArray{Complex{T},N}, input::DeviceArray{Complex{T},N},
                             dim::Int, direction::Symbol) where {T<:AbstractFloat,N}
    ensure_device!(Tarang.architecture(input))
    @assert size(output) == size(input) "gpu_dct1_along_dim!: output and input must match size"
    @assert 1 <= dim <= N "dim must be between 1 and $N"

    n = size(input, dim)

    if n <= 1
        output === input || copyto!(output, input)
        return output
    end

    batch = prod(size(input)) ÷ n
    batch == 0 && return output   # empty block: see the real method above
    arch  = Tarang.architecture(input)
    plan2 = _get_gpu_cheb_deriv_plan(n, 2 * batch, T)
    core! = packed -> _dct1_batch_mat!(packed, packed, direction, plan2, arch)

    if dim == 1
        _packed_reim_apply!(core!, reshape(output, n, batch), reshape(input, n, batch),
                            plan2, n, batch, arch)
    else
        _permuted_axis_apply_complex!(core!, output, input, dim, plan2, arch)
    end
    return output
end

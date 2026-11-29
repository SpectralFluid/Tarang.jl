"""
    Transform Chebyshev - Chebyshev transform execution

This file contains the forward and backward Chebyshev transform implementations
using DCT-I (Fast Cosine Transform).
"""

"""Scale the first slice along `axis` by `factor`."""
function _scale_first_along_axis!(data::AbstractArray, axis::Int, factor)
    return _scale_slice_along_axis!(data, axis, 1, factor)
end

"""Scale the last slice along `axis` by `factor`."""
function _scale_last_along_axis!(data::AbstractArray, axis::Int, factor)
    return _scale_slice_along_axis!(data, axis, size(data, axis), factor)
end

"""Scale slice `index` along `axis` by `factor`."""
function _scale_slice_along_axis!(data::AbstractArray, axis::Int, index::Int, factor)
    slice = selectdim(data, axis, index:index)
    slice .*= factor
end

@inline function _cheb_slab(data::AbstractArray{T,N}, axis, indices::UnitRange{Int}) where {T,N}
    return CartesianIndices(ntuple(d -> d == axis ? indices : (1:size(data, d)), Val(N)))
end

function _scale_slice_along_axis!(data::Array, axis::Int, index::Int, factor)
    checkbounds(axes(data, axis), index)
    @inbounds for I in _cheb_slab(data, axis, index:index)
        data[I] *= factor
    end
    return data
end

"""
    _flip_odd_indices_along_axis!(data, axis)

Multiply every odd-indexed slice along `axis` by `-1`. "Odd-indexed" here
means polynomial degree is odd, i.e., k = 1, 3, 5, ... (1-based indices
k = 2, 4, 6, ...).

### Why this exists — Chebyshev convention bridge

Tarang's Chebyshev-Gauss-Lobatto grid is `x_j = -cos(πj/(N-1))` (see
`_gauss_lobatto_nodes` in basis.jl:2334), running from -1 at j=0 to +1
at j=N-1. But FFTW's REDFT00 (DCT-I) is defined on the standard grid
`y_j = cos(πj/(N-1))`, which runs from +1 at j=0 to -1 at j=N-1 —
the OPPOSITE orientation.

If we feed Tarang-grid data `X[j] = f(x_j) = f(-cos(πj/(N-1)))` directly
to the DCT-I, the output coefficients `Y[k]` represent the Chebyshev
expansion of `g(y) = f(-y)` in the STANDARD Chebyshev T basis, NOT
the expansion of `f(x)` itself.

Using `T_k(-y) = (-1)^k T_k(y)`:
    f(x) = g(-x) = Σ Y[k] T_k(-x) = Σ Y[k] (-1)^k T_k(x)

So to convert the DCT-I output `Y[k]` into standard-convention
coefficients of `f` (which downstream operators — interpolation,
differentiation matrix, BC row assembly — all assume), we multiply
every **odd**-degree coefficient by -1.

### Downstream consequences of NOT doing this

Before this fix was added, the `forward_transform!` / `backward_transform!`
round-trip worked correctly (both transforms used the same inverted
convention and cancelled), but EVERY operation that mixed Tarang-stored
coefficients with "canonical" Chebyshev math was wrong:

- `interpolate_jacobi` returned `f(-z)` instead of `f(z)` — endpoints
  swapped.
- `subproblem_matrix(::Interpolate, sp)` built BC row weights as
  `[T_k(xi)]` instead of `[T_k(-xi)] = [(-1)^k T_k(xi)]`, so Dirichlet
  BCs like `T(z=0) = 1` were enforced at `z=Lz` and vice versa. The
  canonical RBC example had been running with **swapped boundaries**.
- `_chebyshev_t_differentiation_matrix` introduced a global sign flip
  on first derivatives (the diff matrix's nonzero stencil is odd-stride,
  so applying standard D to Tarang coefficients is off by (-1)^{j-k} = -1
  for each nonzero). Second derivatives (and therefore `div(grad(·))`)
  were correct by accident (two sign flips cancelled).

After this fix, stored coefficients match the standard convention used
by all downstream operators, and each of the above behaviors is correct.

### Implementation note

This is applied as the LAST step of `_chebyshev_forward` (after the
FFTW DCT-I and the endpoint halving) and as the FIRST step of
`_chebyshev_backward` (before the endpoint doubling and FFTW IDCT-I).
It's its own inverse — applying it twice is identity — so forward and
backward are symmetric.
"""
@inline function _flip_odd_indices_along_axis!(data::AbstractVector, ::Int)
    neg = -one(eltype(data))
    @inbounds for k in 2:2:length(data)
        data[k] *= neg
    end
    return data
end

@inline function _flip_odd_indices_along_axis!(data::AbstractMatrix, axis::Int)
    neg = -one(eltype(data))
    if axis == 1
        @inbounds for j in axes(data, 2)
            for k in 2:2:size(data, 1)
                data[k, j] *= neg
            end
        end
    else  # axis == 2 (or anything else — treat as last axis)
        @inbounds for k in 2:2:size(data, 2)
            for i in axes(data, 1)
                data[i, k] *= neg
            end
        end
    end
    return data
end

@inline function _flip_odd_indices_along_axis!(data::AbstractArray{T,3}, axis::Int) where T
    neg = -one(T)
    if axis == 1
        @inbounds for m in axes(data, 3), j in axes(data, 2), k in 2:2:size(data, 1)
            data[k, j, m] *= neg
        end
    elseif axis == 2
        @inbounds for m in axes(data, 3), k in 2:2:size(data, 2), i in axes(data, 1)
            data[i, k, m] *= neg
        end
    else  # axis == 3
        @inbounds for k in 2:2:size(data, 3), j in axes(data, 2), i in axes(data, 1)
            data[i, j, k] *= neg
        end
    end
    return data
end

# Generic fallback for 4+D arrays — uses selectdim which is view-based
# but type-stable. Only fires for ndims >= 4 which is an unusual case.
@inline function _flip_odd_indices_along_axis!(data::AbstractArray, axis::Int)
    n = size(data, axis)
    neg = -one(eltype(data))
    for k in 2:2:n
        s = selectdim(data, axis, k)
        @. s *= neg
    end
    return data
end

function _chebyshev_forward(data::AbstractArray, transform::ChebyshevTransform)
    return _execute_on_cpu(data) do host_data
        axis = transform.axis
        if axis > ndims(host_data)
            return host_data
        end

        grid_size = size(host_data, axis)
        coeff_size = transform.coeff_size

        real_type = real(eltype(host_data))

        # DCT-I (REDFT00) on Tarang's `-cos(πk/(N-1))` grid. The raw output
        # is the Chebyshev expansion of `g(y) = f(-y)` in the standard
        # basis; we convert to standard-convention coefficients of `f(x)`
        # via `_flip_odd_indices_along_axis!` below. See the comment block
        # on `_flip_odd_indices_along_axis!` for the full derivation.
        real_data = real.(host_data)
        temp_real = FFTW.r2r(real_data, FFTW.REDFT00, (axis,))

        # DCT-I normalization: divide by (N-1), half-weight at endpoints
        norm_factor = real_type(grid_size > 1 ? 1.0 / (grid_size - 1) : 1.0)
        temp_real .*= norm_factor
        _scale_first_along_axis!(temp_real, axis, real_type(0.5))
        _scale_last_along_axis!(temp_real, axis, real_type(0.5))

        # Bridge to standard convention: flip every odd-degree coefficient.
        _flip_odd_indices_along_axis!(temp_real, axis)

        out_shape = ntuple(i -> i == axis ? coeff_size : size(temp_real, i), ndims(temp_real))
        out_real = zeros(real_type, out_shape)
        ncopy = min(grid_size, coeff_size)
        idx = ntuple(i -> i == axis ? (1:ncopy) : Colon(), ndims(temp_real))
        out_real[idx...] .= temp_real[idx...]

        if eltype(host_data) <: Complex
            imag_data = imag.(host_data)
            temp_imag = FFTW.r2r(imag_data, FFTW.REDFT00, (axis,))
            temp_imag .*= norm_factor
            _scale_first_along_axis!(temp_imag, axis, real_type(0.5))
            _scale_last_along_axis!(temp_imag, axis, real_type(0.5))
            _flip_odd_indices_along_axis!(temp_imag, axis)

            out_imag = zeros(real_type, out_shape)
            out_imag[idx...] .= temp_imag[idx...]
            return complex.(out_real, out_imag)
        end

        return out_real
    end
end

function _chebyshev_backward(data::AbstractArray, transform::ChebyshevTransform)
    return _execute_on_cpu(data) do host_data
        axis = transform.axis
        if axis > ndims(host_data)
            return host_data
        end

        coeff_size = size(host_data, axis)
        grid_size = transform.grid_size

        real_type = real(eltype(host_data))

        # Stored coefficients are in the STANDARD Chebyshev convention
        # (as of the Tarang convention bridge — see
        # `_flip_odd_indices_along_axis!` comment block). Reverse the bridge
        # by flipping odd coefficients before feeding into the inverse DCT-I.
        # Work on a copy so the caller's array is not mutated.
        scaled_real = copy(real.(host_data))
        _flip_odd_indices_along_axis!(scaled_real, axis)

        # Undo the endpoint halving that the forward transform applied. The
        # forward halved the DC (index 1) and the physical last DCT-I mode
        # (at index grid_size). Only undo the last-endpoint doubling if the
        # stored coefficients include the physical last DCT-I mode (at
        # `grid_size`). This also matters for a downscaled grid, where the
        # coefficient buffer is longer than the DCT input and its trailing
        # entries are zero.
        _scale_first_along_axis!(scaled_real, axis, real_type(2.0))
        if grid_size > 1 && grid_size <= coeff_size
            _scale_slice_along_axis!(scaled_real, axis, grid_size, real_type(2.0))
        end

        # Zero-pad or truncate to grid_size
        padded_shape = ntuple(i -> i == axis ? grid_size : size(host_data, i), ndims(host_data))
        padded_real = zeros(real_type, padded_shape)
        ncopy = min(coeff_size, grid_size)
        idx = ntuple(i -> i == axis ? (1:ncopy) : Colon(), ndims(host_data))
        padded_real[idx...] .= scaled_real[idx...]

        # DCT-I backward (REDFT00 is its own inverse up to normalization)
        temp_real = FFTW.r2r(padded_real, FFTW.REDFT00, (axis,))
        temp_real ./= real_type(2.0)

        if eltype(host_data) <: Complex
            scaled_imag = copy(imag.(host_data))
            _flip_odd_indices_along_axis!(scaled_imag, axis)
            _scale_first_along_axis!(scaled_imag, axis, real_type(2.0))
            if grid_size > 1 && grid_size <= coeff_size
                _scale_slice_along_axis!(scaled_imag, axis, grid_size, real_type(2.0))
            end
            padded_imag = zeros(real_type, padded_shape)
            padded_imag[idx...] .= scaled_imag[idx...]
            temp_imag = FFTW.r2r(padded_imag, FFTW.REDFT00, (axis,))
            temp_imag ./= real_type(2.0)
            return complex.(temp_real, temp_imag)
        end

        return temp_real
    end
end

_apply_forward(current, t::ChebyshevTransform) = _chebyshev_forward(current, t)
_apply_backward(current, t::ChebyshevTransform) = _chebyshev_backward(current, t)

# ============================================================================
# In-place Chebyshev transforms — zero-alloc once scratch cache is warm
# ============================================================================
#
# Chebyshev is trickier than Fourier because:
#
#   1. The DCT-I (REDFT00) only accepts real input. Complex data must be
#      split into real/imag halves, each transformed independently, then
#      recombined into a complex output array.
#
#   2. The forward transform may truncate along the transform axis
#      (coeff_size != grid_size), which means the DCT output and the
#      final output have different shapes. We need an intermediate
#      "full-size" scratch for the DCT result before copying/truncating
#      into the caller's `out` buffer.
#
#   3. The backward transform zero-pads along the transform axis, which
#      also requires a "full-size" scratch before the DCT-I call.
#
#   4. Endpoint half-weighting (the DCT-I-on-Gauss-Lobatto convention)
#      is applied in the frequency domain and needs separate handling
#      for real and imaginary parts.
#
# The ChebScratch struct (defined in types.jl) holds all four
# buffers (real_in, imag_in, tmp_real, tmp_imag) plus the r2r plan. The
# scratch Dict on the transform is keyed by
# `(input_shape, input_eltype)` for forward, and
# `(input_shape, input_eltype)` for backward. Forward and backward have
# separate dicts because they use different-shaped intermediate buffers.

function _forward_output_spec(in::AbstractArray, transform::ChebyshevTransform)
    in_shape = size(in)
    ax = transform.axis
    if ax > ndims(in)
        return in_shape, eltype(in)
    end
    coeff_size = transform.coeff_size
    out_shape = ntuple(i -> i == ax ? coeff_size : in_shape[i], length(in_shape))
    return out_shape, eltype(in)
end

function _backward_output_spec(in::AbstractArray, transform::ChebyshevTransform)
    in_shape = size(in)
    ax = transform.axis
    if ax > ndims(in)
        return in_shape, eltype(in)
    end
    grid_size = transform.grid_size
    out_shape = ntuple(i -> i == ax ? grid_size : in_shape[i], length(in_shape))
    return out_shape, eltype(in)
end

# Scaled (dealiased) backward: a Chebyshev field with scale s lives on a grid of
# M = ceil(s*N) Gauss-Lobatto points but stores only N coefficients. The backward
# must zero-pad those N coefficients to M and run the inverse DCT-I at size M
# (matching the forward, which used the actual M-point grid). `out_n` is that M,
# threaded from `_bwd_rfft_target` exactly as the Fourier path does. out_n <= 0
# means "no scale context" → base grid_size (unchanged behavior). When s == 1,
# M == N == grid_size, so unscaled fields are byte-for-byte unaffected.
function _bwd_rfft_target(field::ScalarField, transform::ChebyshevTransform)
    ax = transform.axis
    scale = _axis_scale(field.scales, ax)   # unboxed read; see fourier.jl
    return ceil(Int, scale * transform.grid_size)
end

function _backward_output_spec(in::AbstractArray, transform::ChebyshevTransform, out_n::Int)
    in_shape = size(in)
    ax = transform.axis
    if ax > ndims(in)
        return in_shape, eltype(in)
    end
    grid_size = out_n > 0 ? out_n : transform.grid_size
    out_shape = ntuple(i -> i == ax ? grid_size : in_shape[i], length(in_shape))
    return out_shape, eltype(in)
end

"""
Get-or-allocate the forward scratch entry for this (input_shape, input_eltype).
The scratch includes real/imag split buffers sized to the INPUT shape (so the
DCT-I plan matches), and an r2r plan bound to `tmp_real`.
"""
function _get_or_alloc_cheb_forward_scratch!(transform::ChebyshevTransform,
                                             in_shape::Tuple, in_eltype::Type)
    key = (in_shape, in_eltype)
    cached = get(transform.fwd_scratch, key, nothing)
    if cached !== nothing
        return cached
    end

    ax = transform.axis
    real_T = in_eltype <: Complex ? real(in_eltype) : in_eltype
    # DCT-I plan needs an array of the INPUT shape (the r2r happens
    # along `ax`, keeping shape unchanged).
    tmp_real = zeros(real_T, in_shape...)
    plan = FFTW.plan_r2r(tmp_real, FFTW.REDFT00, (ax,))
    real_in = zeros(real_T, in_shape...)
    imag_in = in_eltype <: Complex ? zeros(real_T, in_shape...) : nothing
    tmp_imag = in_eltype <: Complex ? zeros(real_T, in_shape...) : nothing
    scratch = ChebScratch(real_in, imag_in, tmp_real, tmp_imag, plan)
    transform.fwd_scratch[key] = scratch
    return scratch
end

"""
Get-or-allocate the backward scratch entry. The buffers must be sized
to the OUTPUT (grid) shape because the DCT-I is applied AFTER zero-padding
the coefficient input up to grid size.
"""
function _get_or_alloc_cheb_backward_scratch!(transform::ChebyshevTransform,
                                              in_shape::Tuple, in_eltype::Type, grid_size::Int)
    # `grid_size` (the backward OUTPUT grid length, = the scaled M for dealiased
    # fields) is part of the key: two fields with the same coefficient shape but
    # different scales need differently-sized padded buffers and plans.
    key = (in_shape, in_eltype, grid_size)
    cached = get(transform.bwd_scratch, key, nothing)
    if cached !== nothing
        return cached
    end

    ax = transform.axis
    real_T = in_eltype <: Complex ? real(in_eltype) : in_eltype
    padded_shape = ntuple(i -> i == ax ? grid_size : in_shape[i], length(in_shape))

    # Scratch sized to the padded (grid-size) shape for the DCT-I.
    tmp_real = zeros(real_T, padded_shape...)
    plan = FFTW.plan_r2r(tmp_real, FFTW.REDFT00, (ax,))
    # real_in / imag_in hold the zero-padded-and-endpoint-scaled
    # coefficients, sized to the grid shape.
    real_in = zeros(real_T, padded_shape...)
    imag_in = in_eltype <: Complex ? zeros(real_T, padded_shape...) : nothing
    tmp_imag = in_eltype <: Complex ? zeros(real_T, padded_shape...) : nothing
    scratch = ChebScratch(real_in, imag_in, tmp_real, tmp_imag, plan)
    transform.bwd_scratch[key] = scratch
    return scratch
end

"""
    _apply_forward!(out, in, transform::ChebyshevTransform) → out

Zero-allocation forward Chebyshev (DCT-I) transform.

Algorithm (matches `_chebyshev_forward` exactly):
  1. Copy `real.(in)` into `scratch.real_in` (and `imag.(in)` into
     `scratch.imag_in` if input is complex).
  2. Apply the r2r REDFT00 plan: `mul!(tmp_real, plan, real_in)`
     (and likewise for imag). Both scratches have the INPUT shape.
  3. Scale by `1/(N-1)` and halve the first and last coefficients
     along the transform axis (endpoint convention).
  4. Copy the leading `coeff_size` slab along the axis into `out`,
     recombining real + imag into complex if needed.

Step 4 is where the shape mismatch between tmp_real (input-shape) and
out (coeff_size-along-axis) is resolved.
"""
function _apply_forward!(out::AbstractArray, in::AbstractArray, transform::ChebyshevTransform)
    # GPU-arch fields are dispatched on-device (or error) before the CPU chain;
    # device data here is a dispatch bug — refuse loudly, never host-compute
    # (the old defensive branch silently skipped copyto! on shape mismatch).
    if is_gpu_array(in) || is_gpu_array(out)
        error("_apply_forward!(::ChebyshevTransform): GPU data reached the CPU transform " *
              "chain (in=$(typeof(in)), out=$(typeof(out))); CPU fallback is disabled.")
    end

    ax = transform.axis
    if ax > ndims(in)
        # No transform axis — just pass-through copy.
        if out !== in
            copyto!(out, in)
        end
        return out
    end

    scratch = _get_or_alloc_cheb_forward_scratch!(transform, size(in), eltype(in))
    # Function barrier: scratch is Any from the Dict; dispatch here specializes
    # _apply_forward_kernel! on the concrete ChebScratch{T,N,P} type so that
    # mul!(tmp, plan, src) inside is statically dispatched.
    return _apply_forward_kernel!(out, in, transform, scratch)
end

function _apply_forward_kernel!(out::AbstractArray, in::AbstractArray,
                                transform::ChebyshevTransform,
                                scratch::ChebScratch{FT, N, P}) where {FT, N, P}
    ax = transform.axis
    in_eltype = eltype(in)
    grid_size = size(in, ax)
    coeff_size = transform.coeff_size

    real_T = in_eltype <: Complex ? real(in_eltype) : in_eltype
    norm_factor = real_T(grid_size > 1 ? 1.0 / (grid_size - 1) : 1.0)
    half = real_T(0.5)

    # ── Real part ─────────────────────────────────────────────────
    if in_eltype <: Complex
        @inbounds @. scratch.real_in = real(in)
    else
        copyto!(scratch.real_in, in)
    end
    mul!(scratch.tmp_real, scratch.plan, scratch.real_in)
    scratch.tmp_real .*= norm_factor
    _scale_first_along_axis!(scratch.tmp_real, ax, half)
    _scale_last_along_axis!(scratch.tmp_real, ax, half)
    # Bridge from DCT-I output (coefficients of f(-x) in standard basis)
    # to standard-convention coefficients of f(x). See the comment block
    # on `_flip_odd_indices_along_axis!` for the full derivation.
    _flip_odd_indices_along_axis!(scratch.tmp_real, ax)

    # ── Imaginary part (if complex) ───────────────────────────────
    if in_eltype <: Complex
        @inbounds @. scratch.imag_in = imag(in)
        mul!(scratch.tmp_imag, scratch.plan, scratch.imag_in)
        scratch.tmp_imag .*= norm_factor
        _scale_first_along_axis!(scratch.tmp_imag, ax, half)
        _scale_last_along_axis!(scratch.tmp_imag, ax, half)
        _flip_odd_indices_along_axis!(scratch.tmp_imag, ax)
    end

    # ── Copy leading `coeff_size` slab into `out` (truncation) ────
    ncopy = min(grid_size, coeff_size)
    slab = _cheb_slab(out, ax, 1:ncopy)
    if in_eltype <: Complex
        imag_part = scratch.tmp_imag::Array{FT,N}
        @inbounds for I in slab
            out[I] = complex(scratch.tmp_real[I], imag_part[I])
        end
    else
        copyto!(out, slab, scratch.tmp_real, slab)
    end

    # Zero the trailing slab along the axis if coeff_size > grid_size
    # (zero-padding on the coefficient side — rare but legal).
    if coeff_size > grid_size
        @inbounds for I in _cheb_slab(out, ax, (grid_size + 1):coeff_size)
            out[I] = zero(eltype(out))
        end
    end

    return out
end

"""
    _apply_backward!(out, in, transform::ChebyshevTransform) → out

Zero-allocation backward Chebyshev (DCT-I) transform.

Algorithm (matches `_chebyshev_backward` exactly):
  1. Copy `real.(in)` into `scratch.real_in`, zero-padded to grid size
     along the transform axis. Undo the endpoint halving from the
     forward pass (multiply first coefficient by 2; likewise the last
     coefficient IF it's the physical DCT-I endpoint, i.e.,
     `grid_size <= coeff_size`).
  2. DCT-I is its own inverse up to normalization: apply the cached
     r2r REDFT00 plan, then divide by 2.
  3. Copy `scratch.tmp_real` (and imag) into `out`, recombining into
     complex if needed.
"""
# Base entry (no scale context) → base grid_size.
_apply_backward!(out::AbstractArray, in::AbstractArray, transform::ChebyshevTransform) =
    _apply_backward!(out, in, transform, 0)

# Scale-aware entry: `out_n` is the backward output grid length (the scaled M for a
# dealiased field, threaded from `_bwd_rfft_target` by `_backward_transform_stage!`).
# out_n <= 0 means no scale context → base `transform.grid_size`.
function _apply_backward!(out::AbstractArray, in::AbstractArray, transform::ChebyshevTransform, out_n::Int)
    grid_size = out_n > 0 ? out_n : transform.grid_size

    # Mirror of _apply_forward!: device data here is a dispatch bug — refuse
    # loudly, never host-compute (and never silently skip the copyto!).
    if is_gpu_array(in) || is_gpu_array(out)
        error("_apply_backward!(::ChebyshevTransform): GPU data reached the CPU transform " *
              "chain (in=$(typeof(in)), out=$(typeof(out))); CPU fallback is disabled.")
    end

    ax = transform.axis
    if ax > ndims(in)
        if out !== in
            copyto!(out, in)
        end
        return out
    end

    scratch = _get_or_alloc_cheb_backward_scratch!(transform, size(in), eltype(in), grid_size)
    # Function barrier: same pattern as _apply_forward! — dispatch here specializes
    # _apply_backward_kernel! on the concrete ChebScratch{T,N,P} type.
    return _apply_backward_kernel!(out, in, transform, scratch, grid_size)
end

function _apply_backward_kernel!(out::AbstractArray, in::AbstractArray,
                                 transform::ChebyshevTransform,
                                 scratch::ChebScratch{FT, N, P}, grid_size::Int) where {FT, N, P}
    ax = transform.axis
    in_eltype = eltype(in)
    coeff_size = size(in, ax)
    # `grid_size` is the backward OUTPUT grid length (scaled M for dealiased fields),
    # passed in rather than read from `transform.grid_size` so scaled fields zero-pad
    # and inverse-DCT at the correct M. The endpoint-doubling guard below stays
    # correct: for a scaled field coeff_size (N) != grid_size (M), so the truncated
    # last coefficient is re-doubled only when the coefficient buffer includes
    # the physical DCT endpoint at index `grid_size`.

    real_T = in_eltype <: Complex ? real(in_eltype) : in_eltype
    two = real_T(2.0)
    half = real_T(0.5)

    # ── Real part: copy, zero-pad, undo endpoint halving ──────────
    ncopy = min(coeff_size, grid_size)
    slab = _cheb_slab(in, ax, 1:ncopy)
    grid_size > coeff_size && fill!(scratch.real_in, zero(real_T))
    if in_eltype <: Complex
        imag_part = scratch.imag_in::Array{FT,N}
        grid_size > coeff_size && fill!(imag_part, zero(real_T))
        @inbounds for I in slab
            value = in[I]
            scratch.real_in[I] = real(value)
            imag_part[I] = imag(value)
        end
    else
        copyto!(scratch.real_in, slab, in, slab)
    end
    # Reverse the Tarang convention bridge: flip odd-degree coefficients
    # so the DCT-I IDCT sees what it expects (coefficients of f(-x) in
    # the standard basis). See the comment block on
    # `_flip_odd_indices_along_axis!`.
    _flip_odd_indices_along_axis!(scratch.real_in, ax)

    _scale_first_along_axis!(scratch.real_in, ax, two)
    # Only undo the last-endpoint halving if the stored last coeff IS the
    # physical last DCT-I mode at index `grid_size`. An upscaled grid has no
    # stored endpoint coefficient, while a downscaled grid does: its longer
    # coefficient buffer contains the halved endpoint plus zero trailing modes.
    if grid_size > 1 && grid_size <= coeff_size
        _scale_last_along_axis!(scratch.real_in, ax, two)
    end

    mul!(scratch.tmp_real, scratch.plan, scratch.real_in)
    scratch.tmp_real .*= half  # DCT-I is its own inverse up to factor 2

    # ── Imag part if complex ──────────────────────────────────────
    if in_eltype <: Complex
        _flip_odd_indices_along_axis!(scratch.imag_in, ax)
        _scale_first_along_axis!(scratch.imag_in, ax, two)
        if grid_size > 1 && grid_size <= coeff_size
            _scale_last_along_axis!(scratch.imag_in, ax, two)
        end
        mul!(scratch.tmp_imag, scratch.plan, scratch.imag_in)
        scratch.tmp_imag .*= half
    end

    # ── Copy scratch (grid-shape) into out (grid-shape) ───────────
    # The scratch and the output have the SAME shape because backward
    # always produces the full grid_size along the transform axis.
    if in_eltype <: Complex
        @inbounds @. out = complex(scratch.tmp_real, scratch.tmp_imag)
    else
        copyto!(out, scratch.tmp_real)
    end

    return out
end

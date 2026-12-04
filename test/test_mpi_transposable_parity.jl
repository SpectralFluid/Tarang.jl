# Coefficient-level parity for the TransposableField distributed transform.
#
# The np>1 testsets in test_transposable_field.jl only ROUND-TRIP. A round trip
# is blind to any permutation that forward and backward both apply, which is
# exactly the failure mode a decomposition-convention refactor can introduce.
# These assertions compare distributed COEFFICIENTS against the serial reference
# sliced to each rank's own block.
using Test
using Tarang
using MPI
using Random

MPI.Initialized() || MPI.Init()
const COMM = MPI.COMM_WORLD
const NP = MPI.Comm_size(COMM)
const RANK = MPI.Comm_rank(COMM)

# Distinct per-axis structure so a swapped axis cannot coincidentally agree.
f2(i, j, Nx, Ny) = sin(2π * (i - 1) / Nx) * cos(4π * (j - 1) / Ny) +
                   0.3 * cos(6π * (i - 1) / Nx)
f3(i, j, k, Nx, Ny, Nz) = sin(2π * (i - 1) / Nx) * cos(4π * (j - 1) / Ny) +
                          0.3 * cos(2π * (k - 1) / Nz) * sin(2π * (j - 1) / Ny)

function serial_coeffs_2d(Nx, Ny)
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords; comm=MPI.COMM_SELF, mesh=(1,), dtype=ComplexF64,
                       architecture=CPU(), use_pencil_arrays=false)
    bases = (ComplexFourier(coords, "x", Nx), ComplexFourier(coords, "y", Ny))
    field = ScalarField(dist, "parity_ref_2d", bases)
    g = Tarang.get_grid_data(field)
    for j in 1:Ny, i in 1:Nx
        g[i, j] = complex(f2(i, j, Nx, Ny), 0.0)
    end
    forward_transform!(field)
    return copy(Tarang.get_coeff_data(field))
end

function serial_coeffs_3d(Nx, Ny, Nz)
    coords = CartesianCoordinates("x", "y", "z")
    dist = Distributor(coords; comm=MPI.COMM_SELF, mesh=(1,), dtype=ComplexF64,
                       architecture=CPU(), use_pencil_arrays=false)
    bases = (ComplexFourier(coords, "x", Nx), ComplexFourier(coords, "y", Ny),
             ComplexFourier(coords, "z", Nz))
    field = ScalarField(dist, "parity_ref_3d", bases)
    g = Tarang.get_grid_data(field)
    for k in 1:Nz, j in 1:Ny, i in 1:Nx
        g[i, j, k] = complex(f3(i, j, k, Nx, Ny, Nz), 0.0)
    end
    forward_transform!(field)
    return copy(Tarang.get_coeff_data(field))
end

"Global x/y index ranges this rank owns under the TransposableField convention."
function block_ranges(mesh, Nx, Ny)
    Rx = mesh[1]
    Ry = length(mesh) >= 2 ? mesh[2] : 1
    rx = RANK % Rx
    ry = (RANK ÷ Rx) % Ry
    return (Tarang.local_range(Nx, Rx, rx), Tarang.local_range(Ny, Ry, ry))
end

@testset "TransposableField coefficient parity (np=$NP)" begin

    meshes = NP == 4 ? ((4, 1), (1, 4), (2, 2)) : unique(((NP, 1), (1, NP)))
    @testset "2D mesh=$mesh" for mesh in meshes
        Nx, Ny = 8, 6
        coords = CartesianCoordinates("x", "y")
        dist = Distributor(coords; comm=COMM, mesh=mesh, dtype=ComplexF64,
                           architecture=CPU(), use_pencil_arrays=false)
        bases = (ComplexFourier(coords, "x", Nx), ComplexFourier(coords, "y", Ny))
        field = ScalarField(dist, "parity_2d_$(mesh)", bases)

        ox, oy = block_ranges(mesh, Nx, Ny)
        g = Tarang.get_grid_data(field)
        @test size(g) == (length(ox), length(oy))
        for (jl, jg) in enumerate(oy), (il, ig) in enumerate(ox)
            g[il, jl] = complex(f2(ig, jg, Nx, Ny), 0.0)
        end
        original = copy(g)

        reference = serial_coeffs_2d(Nx, Ny)
        tf = TransposableField(field)
        Tarang.plan_transposable_transforms!(tf)
        distributed_forward_transform!(tf)

        c = Tarang.get_coeff_data(field)
        @test size(c) == (length(ox), length(oy))
        @test maximum(abs, c .- reference[ox, oy]; init=0.0) < 1e-10

        distributed_backward_transform!(tf)
        @test maximum(abs, Tarang.get_grid_data(field) .- original; init=0.0) < 1e-10
        close(tf)
        if NP > 1
            marked = ScalarField(field, Tarang.TransposableFieldStorage(CPU(),
                                 get_grid_data(field), get_coeff_data(field)))
            x = 2π .* (ox .- 1) ./ Nx
            y = 2π .* (oy .- 1) ./ Ny
            grid_data!(marked) .= cis.(2 .* x .+ transpose(y))
            pos = 0.25
            # Both ranks receive every sample, including the phase of the
            # portion initially owned by another rank.
            slice = interpolate(marked, coords["y"], pos)
            expected = cis.(2 .* (2π/Nx) .* (0:Nx-1) .+ pos)
            @test evaluate(slice, :g) ≈ expected atol=2e-12
            @test evaluate(slice, :c) ≈ Tarang.FFTW.fft(expected) atol=2e-12
            x_slice = interpolate(marked, coords["x"], pos)
            @test evaluate(x_slice, :g) ≈ cis.(2pos .+ (2π/Ny) .* (0:Ny-1)) atol=2e-12
            fractional = evaluate(fraclap(marked, 0.5), :c)
            @test maximum(abs, grid_data!(fractional) .- sqrt(5).*cis.(2 .* x .+ transpose(y))) < 1e-11

            r = ScalarField(dist, "real_nyquist", bases, Float32)
            real_operand = ScalarField(r, Tarang.TransposableFieldStorage(CPU(), get_grid_data(r), get_coeff_data(r)))
            grid_data!(real_operand) .= cos.((Nx ÷ 2) .* x)
            expected_product = cis.((2 - Nx ÷ 2) .* x .+ transpose(y)) ./ 2
            for (a,b) in ((real_operand, marked), (marked, real_operand))
                product = a*b
                @test product.dtype === ComplexF64
                @test maximum(abs, grid_data!(product) .- expected_product) < 1e-11
            end

            # Keep the negative x mode and remove the positive x and negative
            # y modes, irrespective of which rank owns their coefficients.
            low = cis.(-2 .* x .+ transpose(y))
            high = cis.(3 .* x) .+ transpose(cis.(-2 .* y))
            for filter! in (f -> Tarang.low_pass_filter!(f; scales=(0.5, 0.5)),
                            f -> Tarang.apply_basic_dealiasing!(f, 1.5))
                grid_data!(marked) .= low .+ high
                filter!(marked)
                @test grid_data!(marked) ≈ low atol=2e-12
            end
        end
        close(dist)
    end

    @testset "3D mesh=$mesh" for mesh in (NP == 4 ? ((2, 2), (4, 1), (1, 4), (NP,)) : ((NP, 1), (NP,)))
        Nx, Ny, Nz = 8, 6, 4
        coords = CartesianCoordinates("x", "y", "z")
        dist = Distributor(coords; comm=COMM, mesh=mesh, dtype=ComplexF64,
                           architecture=CPU(), use_pencil_arrays=false)
        bases = (ComplexFourier(coords, "x", Nx), ComplexFourier(coords, "y", Ny),
                 ComplexFourier(coords, "z", Nz))
        field = ScalarField(dist, "parity_3d_$(mesh)", bases)

        ox, oy = block_ranges(mesh, Nx, Ny)
        g = Tarang.get_grid_data(field)
        @test size(g) == (length(ox), length(oy), Nz)
        for k in 1:Nz, (jl, jg) in enumerate(oy), (il, ig) in enumerate(ox)
            g[il, jl, k] = complex(f3(ig, jg, k, Nx, Ny, Nz), 0.0)
        end
        original = copy(g)

        reference = serial_coeffs_3d(Nx, Ny, Nz)
        tf = TransposableField(field)
        if tf.topology.col_size > 1
            # Each receive count must match what that peer actually plans to send.
            counts = tf.counts
            from_peers = similar(counts.yx_recv_counts)
            MPI.Alltoall!(MPI.UBuffer(counts.yx_send_counts, 1),
                          MPI.UBuffer(from_peers, 1), tf.topology.col_comm)
            @test counts.yx_recv_counts == from_peers
            for (offsets, sizes, layout) in ((counts.yx_send_displs, counts.yx_send_counts, YLocal),
                                             (counts.yx_recv_displs, counts.yx_recv_counts, XLocal))
                @test first(offsets) == 0
                @test diff([offsets; prod(tf.local_shapes[layout])]) == sizes
            end
        end
        distributed_forward_transform!(tf)

        c = Tarang.get_coeff_data(field)
        @test maximum(abs, c .- reference[ox, oy, :]; init=0.0) < 1e-10

        distributed_backward_transform!(tf)
        @test maximum(abs, Tarang.get_grid_data(field) .- original; init=0.0) < 1e-10
        close(tf)
        if NP > 1
            marked = ScalarField(field, Tarang.TransposableFieldStorage(CPU(),
                                 get_grid_data(field), get_coeff_data(field)))
            x = reshape((2π/Nx) .* (ox .- 1), :, 1, 1)
            y = reshape((2π/Ny) .* (oy .- 1), 1, :, 1)
            z = reshape((2π/Nz) .* (0:Nz-1), 1, 1, :)
            grid_data!(marked) .= cis.(3 .* x .+ 2 .* y) .+ cis.(z)
            # Four complex z modes span -2 through +1. The +2 square is
            # outside that band and only the cross term survives projection.
            expected = 2 .* cis.(3 .* x .+ 2 .* y .+ z)
            delta = maximum(abs, grid_data!(marked * marked) .- expected; init=0.0)
            @test MPI.Allreduce(delta, MPI.MAX, COMM) < 1e-11
        end
        close(dist)
    end

    if NP >= 2
        @testset "Padded Chebyshev and signed Fourier modes on transposed pencils" begin
            nz, nx, ny = 13, 12, 7
            mesh = NP == 4 ? (2, 2) : (NP, 1)
            coords = CartesianCoordinates("z", "x", "y")
            dist = Distributor(coords; comm=COMM, mesh, dtype=ComplexF64, use_pencil_arrays=false)
            try
                bases = (ChebyshevT(coords["z"]; size=nz, dealias=1.5),
                         ComplexFourier(coords["x"]; size=nx), ComplexFourier(coords["y"]; size=ny))
                base = ScalarField(dist, "a", bases)
                a = ScalarField(base, Tarang.TransposableFieldStorage(CPU(), get_grid_data(base), get_coeff_data(base)))
                b, out = copy(a), copy(a)
                iz, ix = block_ranges(mesh, nz, nx)
                polynomial = cospi.(10 .* (iz .- 1) ./ (nz - 1))
                x = reshape(2π .* (ix .- 1) ./ nx, 1, :, 1)
                y = reshape(2π .* (0:ny-1) ./ ny, 1, 1, :)
                grid_data!(a) .= im .* polynomial .* cis.(-6 .* x .+ y)
                grid_data!(b) .= polynomial .* cis.(x)
                expected = (im/2) .* cis.(-5 .* x .+ y)
                Tarang._dealiased_lazy_product!(out, a, b)
                err = maximum(abs, grid_data!(out) .- expected; init=0.0)
                @test MPI.Allreduce(err, MPI.MAX, COMM) < 2e-12
            finally
                close(dist)
            end
        end

        @testset "Padded Fourier products and spectra, mesh=$mesh" for mesh in
            (NP == 4 ? ((4, 1), (1, 4), (2, 2)) : ((NP, 1), (1, NP)))
            nx, ny = 12, 10
            coords = CartesianCoordinates("x", "y")
            dist = Distributor(coords; comm=COMM, mesh, dtype=ComplexF64, use_pencil_arrays=false)
            bases = (ComplexFourier(coords, "x", nx), ComplexFourier(coords, "y", ny))
            base = ScalarField(dist, "f", bases)
            f = ScalarField(base, Tarang.TransposableFieldStorage(CPU(),
                            get_grid_data(base), get_coeff_data(base)))
            g = copy(f)
            ox, oy = block_ranges(mesh, nx, ny)
            x = (2π/nx) .* (ox .- 1)
            y = (2π/ny) .* (oy .- 1)'
            grid_data!(f) .= cis.(-5 .* x)
            spectrum = power_spectrum(f; radial_average=false)
            peak = get(spectrum, (-5.0, 0.0), 0.0)
            @test MPI.Allreduce(peak, MPI.SUM, COMM) ≈ (nx*ny)^2
            square = f * f
            @test Tarang.is_transposable_storage(square)
            @test MPI.Allreduce(maximum(abs, grid_data!(square); init=0.0), MPI.MAX, COMM) < 1e-11

            # Both axes have an out-of-band product. The cross terms remain
            # resolvable even on ranks whose padded and original slabs differ.
            grid_data!(f) .= cis.(-5 .* x) .+ cis.(4 .* y)
            grid_data!(g) .= cis.(4 .* x) .+ cis.(3 .* y)
            expected = cis.(-x) .+ cis.(-5 .* x .+ 3 .* y) .+ cis.(4 .* x .+ 4 .* y)
            error = maximum(abs, grid_data!(f * g) .- expected; init=0.0)
            @test MPI.Allreduce(error, MPI.MAX, COMM) < 1e-11
            close(dist)
        end

        @testset "Fourier derivatives of Z-local arrays" begin
            Nx, Ny, Nz = 3NP + 1, 5, 4
            coords = CartesianCoordinates("x", "y", "z")
            dist = Distributor(coords; comm=COMM, mesh=(NP,), dtype=ComplexF64,
                               use_pencil_arrays=false)
            bases = (ComplexFourier(coords, "x", Nx), ComplexFourier(coords, "y", Ny),
                     ComplexFourier(coords, "z", Nz))
            base_field = ScalarField(dist, "distributed_derivative", bases)
            # Exercise the ordinary array dispatch with the same storage layout
            # as a multi-GPU field, using host arrays for local MPI CI.
            buffers = Tarang.TransposableFieldStorage(CPU(), Tarang.get_grid_data(base_field),
                                                       Tarang.get_coeff_data(base_field))
            field = ScalarField(base_field, buffers)
            x = local_grids(dist, bases...)[1]
            field["g"] .= @. 0.3cis(x) + cis(-2x)
            expected = @. 0.3im * cis(x) - 2im * cis(-2x)

            result = copy(field)
            Tarang.evaluate_fourier_derivative!(result, field, 1, 1, :g)
            @test maximum(abs, result["g"] .- expected; init=0.0) < 1e-10

            ensure_layout!(field, :c)
            Tarang.evaluate_fourier_derivative!(result, field, 1, 1, :c)
            @test field.current_layout === :c
            @test maximum(abs, result["g"] .- expected; init=0.0) < 1e-10

            Tarang._apply_lazy_fourier_diff!(Tarang.get_coeff_data(field), field, bases[1], 1, 1)
            @test maximum(abs, field["g"] .- expected; init=0.0) < 1e-10

            rbase = RealFourier(coords, "x", Nx)
            owned_modes = Tarang.local_indices(dist, 1, Tarang.rfft_len(Nx))
            half = ones(ComplexF64, length(owned_modes), 2, 1)
            Tarang._apply_spectral_derivative_distributed!(half, rbase, 1, 2, dist; uses_rfft=true)
            expected_half = -((owned_modes .- 1) .^ 2)
            @test half[:, 1, 1] ≈ expected_half atol=1e-12

            close(dist)
        end
    end

    # Over-decomposition: ranks that own an EMPTY block must not hang and must
    # not corrupt the ranks that own data.
    if NP == 4
        @testset "over-decomposed Nx=2 on mesh=(4,1)" begin
            Nx, Ny = 2, 8
            coords = CartesianCoordinates("x", "y")
            dist = Distributor(coords; comm=COMM, mesh=(4, 1), dtype=ComplexF64,
                               architecture=CPU(), use_pencil_arrays=false)
            bases = (ComplexFourier(coords, "x", Nx), ComplexFourier(coords, "y", Ny))
            field = ScalarField(dist, "parity_overdecomp", bases)
            g = Tarang.get_grid_data(field)
            g .= complex(1.0, 0.0)
            tf = TransposableField(field)
            distributed_forward_transform!(tf)
            c = Tarang.get_coeff_data(field)

            # u ≡ 1 has all energy in the DC mode. Derive who owns it from
            # block_ranges instead of hardcoding a rank: if a future refactor
            # moves ownership, a hardcoded RANK==0 guard would go false on
            # every rank and this testset would silently assert nothing.
            ox, _ = block_ranges((4, 1), Nx, Ny)
            owner = 1 in ox

            # Exactly one rank may own the DC mode. Reduced with the builtin
            # MPI.SUM op on a plain Int (not a Julia-function reduction over a
            # distributed array, which is unsupported here) so this check
            # itself cannot silently pass by going vacuous.
            owner_count = MPI.Allreduce(owner ? 1 : 0, MPI.SUM, COMM)
            @test owner_count == 1

            if owner
                @test isapprox(c[1, 1], complex(Nx * Ny, 0.0); rtol=1e-10)
            elseif !isempty(ox)
                # Non-empty block, not the owner: no energy should land here.
                @test maximum(abs, c; init=0.0) < 1e-10
            else
                # Over-decomposed: this rank's block is empty.
                @test isempty(c)
            end

            MPI.Barrier(COMM)
            @test true  # reaching the barrier on every rank is the deadlock assertion
        end
    end

    # Over-decomposed 3D slab: Nx = Ny = NP - 1 on mesh (NP, 1) leaves the last
    # rank an empty x block (ZLocal/YLocal) AND an empty y block (XLocal), so ALL
    # of its Y<->X counts are zero. It used to read them as "counts not computed"
    # and throw, while its column peers blocked in Alltoallv (a hang).
    if NP >= 2
        @testset "over-decomposed 3D mesh=($NP, 1), overlap=$overlap" for overlap in (false, true)
            Nx, Ny, Nz = NP - 1, NP - 1, 5
            mesh = (NP, 1)
            coords = CartesianCoordinates("x", "y", "z")
            dist = Distributor(coords; comm=COMM, mesh=mesh, dtype=ComplexF64,
                               architecture=CPU(), use_pencil_arrays=false)
            bases = (ComplexFourier(coords, "x", Nx), ComplexFourier(coords, "y", Ny),
                     ComplexFourier(coords, "z", Nz))
            field = ScalarField(dist, "parity_overdecomp_3d", bases)

            ox, oy = block_ranges(mesh, Nx, Ny)
            g = Tarang.get_grid_data(field)
            @test size(g) == (length(ox), length(oy), Nz)
            for k in 1:Nz, (jl, jg) in enumerate(oy), (il, ig) in enumerate(ox)
                g[il, jl, k] = complex(f3(ig, jg, k, Nx, Ny, Nz), 0.0)
            end
            original = copy(g)

            reference = serial_coeffs_3d(Nx, Ny, Nz)
            tf = TransposableField(field)
            if RANK == NP - 1
                @test isempty(g)
                @test all(iszero, tf.counts.yx_send_counts) && all(iszero, tf.counts.yx_recv_counts)
            end
            distributed_forward_transform!(tf; overlap)
            c = Tarang.get_coeff_data(field)
            @test maximum(abs, c .- reference[ox, oy, :]; init=0.0) < 1e-10

            distributed_backward_transform!(tf; overlap)
            @test maximum(abs, Tarang.get_grid_data(field) .- original; init=0.0) < 1e-10

            MPI.Barrier(COMM)
            @test true  # every rank reached the barrier: none was left in a collective
            close(tf)
            close(dist)
        end
    end
end

MPI.Barrier(COMM)

# Chebyshev axes on the TransposableField path. Its per-axis DCT used to omit the
# odd-degree sign flip of Tarang's canonical Chebyshev transform: coefficients
# were those of the axis-mirrored field, invisible to the round trips above. The
# distributed COEFFICIENTS must equal the serial ones.
function serial_coeffs(bases_of, shape, T, G)
    coords = CartesianCoordinates("x", "y", "z")
    dist = Distributor(coords; comm=MPI.COMM_SELF, mesh=(1,), dtype=T,
                       architecture=CPU(), use_pencil_arrays=false)
    field = ScalarField(dist, "parity_ref_cheb", bases_of(coords), T)
    Tarang.get_grid_data(field) .= G
    forward_transform!(field)
    return copy(Tarang.get_coeff_data(field))
end

_cheb(c, n, N) = ChebyshevT(c[n]; size=N, bounds=(-1.0, 1.0))
_cf(c, n, N) = ComplexFourier(c, n, N)
_rf(c, n, N) = RealFourier(c[n]; size=N, bounds=(0.0, 2π))

@testset "TransposableField Chebyshev coefficient parity (np=$NP)" begin
    layouts = (("CF x CF x Cheb", (8, 6, 9), c -> (_cf(c, "x", 8), _cf(c, "y", 6), _cheb(c, "z", 9))),
               ("Cheb x CF x Cheb", (7, 8, 6), c -> (_cheb(c, "x", 7), _cf(c, "y", 8), _cheb(c, "z", 6))),
               # A COMPLEX field's RealFourier axis is full-length C2C, so it is representable.
               ("RF x Cheb x Cheb", (8, 5, 6), c -> (_rf(c, "x", 8), _cheb(c, "y", 5), _cheb(c, "z", 6))))
    @testset "$label $T mesh=$mesh" for (label, shape, bases_of) in layouts,
                                        T in (Float64, ComplexF64),
                                        mesh in (NP == 4 ? ((2, 2), (4, 1), (1, 4)) : ((NP, 1),))
        startswith(label, "RF") && T <: Real && continue      # rejected; see the next testset
        G = rand(MersenneTwister(hash((label, shape))), T, shape...)
        reference = serial_coeffs(bases_of, shape, T, G)

        coords = CartesianCoordinates("x", "y", "z")
        dist = Distributor(coords; comm=COMM, mesh=mesh, dtype=T,
                           architecture=CPU(), use_pencil_arrays=false)
        field = ScalarField(dist, "parity_cheb", bases_of(coords), T)
        ox, oy = block_ranges(mesh, shape[1], shape[2])
        g = Tarang.get_grid_data(field)
        @test size(g) == (length(ox), length(oy), shape[3])
        g .= G[ox, oy, :]

        tf = TransposableField(field)
        distributed_forward_transform!(tf)
        c = Tarang.get_coeff_data(field)
        @test maximum(abs, c .- reference[ox, oy, :]; init=0.0) < 1e-10

        # Backward from the SERIAL coefficients must give the grid itself (it
        # gave the grid mirrored along every Chebyshev axis).
        c .= reference[ox, oy, :]
        distributed_backward_transform!(tf)
        @test maximum(abs, Tarang.get_grid_data(field) .- G[ox, oy, :]; init=0.0) < 1e-10
        close(tf)
        close(dist)
    end
end

MPI.Barrier(COMM)

# A REAL field's RealFourier axis stores the rfft half spectrum, which the
# fixed-shape TransposableField buffers cannot hold. The coefficient copy-out
# used to throw a BoundsError on ranks whose blocks disagreed while ranks whose
# blocks happened to match carried on into the collectives (a hang at np=4 with
# mesh (4,1)). Every rank must now refuse, before any collective.
if NP > 1
    @testset "RealFourier layouts are refused on every rank (np=$NP)" begin
        coords = CartesianCoordinates("x", "y", "z")
        shape = (8, 5, 6)
        rf_bases = (_rf(coords, "x", 8), _cheb(coords, "y", 5), _cheb(coords, "z", 6))
        mesh = (NP, 1)
        dist = Distributor(coords; comm=COMM, mesh=mesh, dtype=Float64,
                           architecture=CPU(), use_pencil_arrays=false)
        field = ScalarField(dist, "parity_rf", rf_bases, Float64)
        err = try
            TransposableField(field)
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test err !== nothing && occursin("half spectrum", sprint(showerror, err))

        # The ordinary transform of transposable storage (what every multi-rank
        # GPU field has; see the synthetic-storage testset below) reaches
        # TransposableField through transpose_workspace!, whose cache is keyed on
        # (shape, dtype) only: a workspace built for a ComplexFourier field of the
        # same shape is REPOINTED to the RealFourier one.
        synthetic(f, name, bases) = ScalarField(dist, name, bases, Float64,
            Tarang.TransposableFieldStorage(CPU(), Tarang.get_grid_data(f), Tarang.get_coeff_data(f)))
        cf_bases = (_cf(coords, "x", 8), _cheb(coords, "y", 5), _cheb(coords, "z", 6))
        cf_field = ScalarField(dist, "parity_cf_same_shape", cf_bases, Float64)
        Tarang.transpose_workspace!(dist, synthetic(cf_field, "parity_cf_synthetic", cf_bases))
        @test_throws ErrorException forward_transform!(synthetic(field, "parity_rf_synthetic", rf_bases))

        MPI.Barrier(COMM)
        @test true   # every rank reached the barrier: no rank was left in a collective
        close(dist)
    end
end

MPI.Barrier(COMM)

# Task 13: prove that the is_transposable_storage dispatch branch added to the
# ordinary forward_transform!/backward_transform! in Task 12 actually EXECUTES,
# and produces correct values, without needing a GPU.
#
# The obvious approach — a JLArray field on a CPU Distributor — never reaches the
# branch at all: storage selection keys on is_gpu(dist.architecture), which is
# false for CPU() regardless of the array type, so a JLArray field there just
# gets ordinary SerialFieldStorage. A genuinely GPU-architecture Distributor
# would take that branch, but is unusable on this box for a different reason
# than "can't construct one": Tarang.GPU{Int}(0) constructs fine with no CUDA
# loaded (it's the zero-arg Tarang.GPU() that raises CUDA installation
# guidance, via _gpu_device); what actually fails is array creation —
# array_type(::GPU, T) unconditionally errors without the CUDA extension, so a
# Distributor built with a GPU architecture cannot allocate the grid/coeff
# arrays a field needs.
#
# Instead, build a field whose STORAGE is TransposableFieldStorage directly via
# ScalarField's explicit-storage inner constructor (dist, name, bases, dtype,
# storage) — bypassing the is_gpu(dist.architecture) && dist.size > 1 gate the
# ordinary constructor applies — while every underlying array stays a plain CPU
# Array and every FFT runs on FFTW. is_transposable_storage dispatches on the
# storage TYPE parameter, not on the `architecture` field carried inside it, so
# this legitimately takes the SAME branch a real GPU+MPI field would: through
# forward_transform!/backward_transform! -> transpose_workspace! ->
# distributed_forward_transform!/distributed_backward_transform!.
#
# Guarded to NP > 1 only: at one rank, distributed_forward_transform! delegates
# back to forward_transform!(tf.field) (see its `dist.size == 1` short-circuit).
# For an ordinary SerialFieldStorage field that delegation lands in a different
# branch, but tf.field here is itself transposable-storage, so that delegation
# would re-enter this same branch and recurse forever.
if NP > 1
    @testset "synthetic device-storage field dispatches through forward_transform!/backward_transform! (np=$NP)" begin
        Nx, Ny = 8, 6
        mesh = (NP, 1)
        coords = CartesianCoordinates("x", "y")
        dist = Distributor(coords; comm=COMM, mesh=mesh, dtype=ComplexF64,
                           architecture=CPU(), use_pencil_arrays=false)
        bases = (ComplexFourier(coords, "x", Nx), ComplexFourier(coords, "y", Ny))

        # An ordinary field on this Distributor gets SerialFieldStorage (architecture
        # is CPU, not GPU) with plain, per-rank block-shaped Arrays — exactly the grid
        # and coeff arrays a TransposableFieldStorage needs to wrap.
        host_field = ScalarField(dist, "device_dispatch_host", bases)
        ox, oy = block_ranges(mesh, Nx, Ny)
        g = Tarang.get_grid_data(host_field)
        @test size(g) == (length(ox), length(oy))
        for (jl, jg) in enumerate(oy), (il, ig) in enumerate(ox)
            g[il, jl] = complex(f2(ig, jg, Nx, Ny), 0.0)
        end
        original = copy(g)
        c = Tarang.get_coeff_data(host_field)

        # Wrap the SAME grid/coeff arrays in a TransposableFieldStorage. The
        # `architecture` recorded inside the storage is CPU() — it is the storage
        # TYPE (not this field, not this value) that routes
        # forward_transform!/backward_transform! to the distributed path.
        storage = Tarang.TransposableFieldStorage(CPU(), g, c)
        field = ScalarField(dist, "device_dispatch", bases, ComplexF64, storage)
        @test Tarang.is_transposable_storage(field) == true
        @test field.current_layout == :g

        forward_transform!(field)
        @test field.current_layout == :c
        reference = serial_coeffs_2d(Nx, Ny)
        @test maximum(abs, Tarang.get_coeff_data(field) .- reference[ox, oy]; init=0.0) < 1e-10

        backward_transform!(field)
        @test field.current_layout == :g
        @test maximum(abs, Tarang.get_grid_data(field) .- original; init=0.0) < 1e-10
    end
end

MPI.Barrier(COMM)

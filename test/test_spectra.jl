"""
Tests for spectral-analysis helpers in extras/flow_tools (scalar `power_spectrum`).

These functions had no direct test coverage. The defining property: a single
Fourier mode must place (almost) all spectral power in the wavenumber bin that
contains that mode, and power must scale with amplitude².
"""

using Test
using Tarang

# Build a 2D periodic scalar field and fill its grid via f(x, y).
function _mode_field(f; shape=(16, 16), periods=(2π, 2π))
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords; mesh=(1, 1), dtype=Float64)
    nx, ny = shape
    lx, ly = periods
    xb = RealFourier(coords["x"]; size=nx, bounds=(0.0, lx))
    yb = RealFourier(coords["y"]; size=ny, bounds=(0.0, ly))
    u = ScalarField(dist, "u", (xb, yb), Float64)
    ensure_layout!(u, :g)
    xs = range(0, lx, length=nx + 1)[1:nx]
    ys = range(0, ly, length=ny + 1)[1:ny]
    gd = Tarang.get_grid_data(u)
    for i in 1:nx, j in 1:ny
        gd[i, j] = f(xs[i], ys[j])
    end
    return u
end

# Index of the bin whose half-open edge interval [lo, hi) contains k.
function _bin_containing(ps, k)
    for b in 1:length(ps.power)
        if ps.bin_edges[b] <= k < ps.bin_edges[b + 1]
            return b
        end
    end
    return 0
end

@testset "Spectra (power_spectrum)" begin
    @testset "1D bins average power over distinct absolute wavenumbers" begin
        coords = CartesianCoordinates("x")
        dist = Distributor(coords)
        for n in (15, 16), (basis, dtype) in ((RealFourier, Float64), (ComplexFourier, ComplexF64))
            xb = basis(coords["x"]; size=n, bounds=(0.0, 2π))
            u = ScalarField(dist, "u", (xb,), dtype)
            kmax = n ÷ 2
            set!(u, x -> 1 + cos(x) + cos(3x) + cos(kmax*x))
            spectrum = power_spectrum(u)
            highest_power = iseven(n) ? n^2 : n^2 / 2
            @test spectrum.power[[1, 2, 4, end]] ≈ [n^2, n^2 / 2, n^2 / 2, highest_power]
            wide = power_spectrum(u; binning=CustomBinning([0.0, kmax + 0.5]))
            @test only(wide.bin_counts) == n
            @test only(wide.power) ≈ (2n^2 + highest_power) / (kmax + 1)
        end
    end

    @testset "returns a well-formed binned spectrum" begin
        ps = Tarang.power_spectrum(_mode_field((x, y) -> cos(3x)))
        @test ps.k isa AbstractVector
        @test length(ps.power) == length(ps.k)
        @test length(ps.bin_edges) == length(ps.power) + 1
        @test all(ps.power .>= 0)
    end

    @testset "single x-mode concentrates power at its wavenumber" begin
        ps = Tarang.power_spectrum(_mode_field((x, y) -> cos(3x)))
        peak = argmax(ps.power)
        @test _bin_containing(ps, 3) == peak
        @test ps.power[peak] / sum(ps.power) > 0.99
    end

    @testset "single y-mode concentrates power at its wavenumber" begin
        ps = Tarang.power_spectrum(_mode_field((x, y) -> cos(2y)))
        peak = argmax(ps.power)
        @test _bin_containing(ps, 2) == peak
        @test ps.power[peak] / sum(ps.power) > 0.99
    end

    @testset "odd full FFT axes include both signs of the highest mode" begin
        field = _mode_field((x, y) -> cos(2y); shape=(8, 5))
        ps = Tarang.power_spectrum(field)
        @test argmax(ps.power) == _bin_containing(ps, 2)
        full = Tarang.power_spectrum(field; radial_average=false)
        @test length(full) == 25
        @test full[(0.0, 2.0)] > 0
        @test full[(0.0, -2.0)] ≈ full[(0.0, 2.0)]
    end

    @testset "full spectrum retains distinct fractional wavenumbers" begin
        field = _mode_field((x, y) -> 1 + cos(x / 4); shape=(8, 8), periods=(8π, 2π))
        full = Tarang.power_spectrum(field; radial_average=false)
        @test length(full) == length(get_coeff_data(field))
        @test full[(0.0, 0.0)] > 0
        @test full[(0.25, 0.0)] ≈ full[(0.0, 0.0)] / 2
    end

    @testset "full spectrum uses the actual scaled rfft size" begin
        field = _mode_field((x, y) -> 0.0; shape=(8, 5))
        preset_scales!(field, (1.5, 1.0))
        x = 2π .* (0:11) ./ 12
        grid_data!(field) .= reshape(1 .+ cos.(5 .* x), :, 1)
        full = Tarang.power_spectrum(field; radial_average=false)
        @test length(full) == 7 * 5
        @test full[(5.0, 0.0)] ≈ full[(0.0, 0.0)] / 2
    end

    @testset "high x-mode above N/4 is retained, not truncated" begin
        # REGRESSION GUARD: N=16 ⇒ Nyquist N/2 = 8. The rfft x-axis stores N/2+1=9
        # coefficients; the old kmax used (N/2+1)÷2 = 4 ≈ N/4, silently discarding
        # every mode in 5..8. Mode k=6 lies in that dropped band.
        ps = Tarang.power_spectrum(_mode_field((x, y) -> cos(6x)))
        @test maximum(ps.bin_edges) >= 6          # bin range must reach Nyquist, not N/4
        peak = argmax(ps.power)
        @test _bin_containing(ps, 6) == peak       # power lands in the k=6 bin
        @test ps.power[peak] / sum(ps.power) > 0.99
    end

    @testset "power scales with amplitude squared" begin
        ps1 = Tarang.power_spectrum(_mode_field((x, y) -> cos(3x)))
        ps2 = Tarang.power_spectrum(_mode_field((x, y) -> 2.0 * cos(3x)))
        p1 = maximum(ps1.power)
        p2 = maximum(ps2.power)
        @test isapprox(p2, 4 * p1; rtol=1e-6)
    end

    @testset "x-mode and y-mode of equal |k| give identical spectra (isotropy)" begin
        # REGRESSION GUARD: in a RealFourier×RealFourier field the FIRST axis is the
        # rfft half-spectrum (k=0..N/2) but every later axis is a full complex FFT
        # whose wavenumbers run 0..N/2,-N/2+1..-1. The wavenumber builder used to label
        # that 2nd axis as 0..N-1, so each negative-frequency y-mode got a spurious
        # large |k| and was dropped beyond kmax. A cos(2y) field then lost its ky=-2
        # half, making its spectrum HALF that of the physically-identical cos(2x).
        psx = Tarang.power_spectrum(_mode_field((x, y) -> cos(2x)))
        psy = Tarang.power_spectrum(_mode_field((x, y) -> cos(2y)))
        @test _bin_containing(psx, 2) == argmax(psx.power)
        @test _bin_containing(psy, 2) == argmax(psy.power)
        # Isotropy: identical wavenumber in x or y must yield identical peak power.
        @test isapprox(maximum(psy.power), maximum(psx.power); rtol=1e-6)
    end

    @testset "vector energy_spectrum on a non-2π domain keeps all energy" begin
        # REGRESSION GUARD: energy_spectrum bins PHYSICAL wavenumbers (k=2π·n/L) but
        # used a MODE-COUNT ceiling (kmax=N/2). On L<2π the physical k exceeds N/2, so
        # every such mode was binned past kmax and silently dropped → lost energy. The
        # ceiling is now the physical radial Nyquist. Here L=π ⇒ k0=2, so the n=6 mode
        # sits at physical kx=12 > N/2=8 and used to vanish entirely.
        N = 16; L = Float64(π)
        coords = CartesianCoordinates("x", "y")
        dist = Distributor(coords; mesh=(1, 1), dtype=Float64)
        xb = RealFourier(coords["x"]; size=N, bounds=(0.0, L))
        yb = RealFourier(coords["y"]; size=N, bounds=(0.0, L))
        u = VectorField(dist, "u", (xb, yb), Float64)
        xs = collect(range(0, L, length=N + 1))[1:N]
        ensure_layout!(u.components[1], :g)
        g1 = Tarang.get_grid_data(u.components[1])
        for i in 1:N, j in 1:N
            g1[i, j] = cos(2 * π * 6 * xs[i] / L)   # physical kx = 12
        end
        ensure_layout!(u.components[2], :g)
        fill!(Tarang.get_grid_data(u.components[2]), 0.0)

        ps = Tarang.energy_spectrum(u)
        @test maximum(ps.k) >= 12          # physical ceiling reaches the mode (was 8)
        @test sum(ps.bin_counts) > 0
        @test sum(ps.power) > 0            # energy retained (was ≈ 0 — dropped)
        # peak power sits in the bin containing the physical wavenumber 12
        peak_k = ps.k[argmax(ps.power)]
        @test isapprox(peak_k, 12.0; atol = 1.0)
    end

    @testset "Complex fields on RealFourier bases use full-spectrum weights" begin
        domain = PeriodicDomain(8, 8; dtype=ComplexF64)
        u = VectorField(domain, "u")
        x = vec(local_grid(first(domain.bases), domain.dist, 1.0))
        grid_data!(u[1]) .= cis.(x)
        fill!(grid_data!(u[2]), 0)
        total = sum(abs2, coeff_data!(u[1]))
        @test sum(values(energy_spectrum(u; radial_average=false))) ≈ total / 2
        @test sum(values(power_spectrum(u[1]; radial_average=false))) ≈ total
    end

    @testset "rfft weights and k-multipliers follow a permuted PencilArray's logical axes" begin
        # The rfft weighting and the streamfunction inversion are broadcasts (a
        # device density must not be scalar-indexed). PencilArrays broadcast in
        # MEMORY order, so on a permuted pencil both must still act along LOGICAL
        # axes. Single rank, so this runs in the serial suite.
        PA = Tarang.PencilArrays
        Tarang.MPI.Initialized() || Tarang.MPI.Init()
        for (dims, perm) in (((9, 12), PA.Permutation(2, 1)),
                             ((9, 8, 6), PA.Permutation(3, 1, 2)),
                             ((9, 8, 6), PA.Permutation(2, 3, 1)),
                             ((9, 8, 6), PA.NoPermutation()))
            nd = length(dims)
            topo = PA.MPITopology(Tarang.MPI.COMM_WORLD, ntuple(_ -> 1, nd - 1))
            pen = PA.Pencil(topo, dims, ntuple(i -> i + 1, nd - 1); permute=perm)
            vals = reshape(collect(1.0:prod(dims)), dims)
            for N in (16, 17), offset in (0, 3)
                density = PA.PencilArray{Float64}(undef, pen)
                for I in CartesianIndices(density)
                    density[I] = vals[I]
                end
                Tarang._apply_rfft_weights!(density, N, offset)
                # Global rfft mode k = i - 1 + offset counts twice for 1 ≤ k ≤ kmax,
                # where kmax excludes the even-N Nyquist mode.
                kmax = iseven(N) ? N ÷ 2 - 1 : N ÷ 2
                expected(I) = vals[I] * (1 <= I[1] - 1 + offset <= kmax ? 2.0 : 1.0)
                @test all(density[I] == expected(I) for I in CartesianIndices(density))
            end
            src = PA.PencilArray{ComplexF64}(undef, pen)
            for I in CartesianIndices(src)
                src[I] = complex(vals[I], -vals[I])
            end
            k2 = reshape(collect(0.0:(prod(dims) - 1)), dims)    # logical-order host k²
            k2d = Tarang._logical_multiplier(src, k2)
            dest = similar(src)
            dest .= ifelse.(k2d .> 1e-12, .-src ./ k2d, zero(ComplexF64))
            @test all(dest[I] == (k2[I] > 1e-12 ? -src[I] / k2[I] : 0) for I in CartesianIndices(dest))
        end
    end
end

@testset "Full scalar and vector spectra share physical keys and cutoffs" begin
    v = VectorField(PeriodicDomain(16, 16), "v")
    set!(v, ((x, y) -> cos(5x), (x, y) -> 0.0))
    for spectrum in (energy_spectrum(v; radial_average=false),
                     power_spectrum(v[1]; radial_average=false))
        @test argmax(spectrum) == (5.0, 0.0)
    end
    for spectrum in (energy_spectrum(v; radial_average=false, max_wavenumber=2),
                     power_spectrum(v[1]; radial_average=false, max_wavenumber=2))
        @test all(k -> hypot(k...) <= 2, keys(spectrum))
        @test haskey(spectrum, (0., 2.))
    end
end

@testset "Compact spectrum geometry and independent results" begin
    dom = PeriodicDomain(32, 24, 16)
    try
        field = ScalarField(dom, "mode")
        set!(field, (x, y, z) -> cos(x + 2y - 3z))
        coeff_data!(field)
        axes, bases = Tarang.validate_fourier_bases_scalar(field)
        info = Tarang.get_wavenumber_info_scalar(field, axes, bases)
        @test size(info.k_magnitudes) == size(get_coeff_data(field))
        @test Base.summarysize(info) < sizeof(get_coeff_data(field)) ÷ 4
        @test info === Tarang.get_wavenumber_info_scalar(field, axes, bases)
        @test info.k_magnitudes[2, 3, end-2] ≈ sqrt(14)
        @test info.kz_grid[2, 3, end-2] == -3
        @test calculate_k_magnitudes(info.kx_grid, info.ky_grid, info.kz_grid) ≈ info.k_magnitudes
        binning = CustomBinning([0., 1., 2., 4., 8.])
        first_result = power_spectrum(field; binning)
        @test argmax(first_result.power) == 3
        first_result.bin_counts .= 0
        binning.bin_edges[3] = 3.9
        second_result = power_spectrum(field; binning)
        @test argmax(second_result.power) == 2
        @test sum(second_result.bin_counts) > 0
    finally
        close(dom.dist)
    end
end

@testset "Radial spectra enforce the inclusive physical cutoff" begin
    field = _mode_field((x,y) -> cos(2x + 2y))
    for binning in (LinearBinning(), CustomBinning([0., 2., 5.]))
        included = power_spectrum(field; max_wavenumber=2.9, binning)
        excluded = power_spectrum(field; max_wavenumber=2.0, binning)
        @test maximum(included.power) > 1
        @test sum(excluded.power) < 1e-20
    end
    endpoint = _mode_field((x,y) -> cos(4x))
    for binning in (LinearBinning(), LogBinning(), CustomBinning([0., 2., 4.]))
        spectrum = power_spectrum(endpoint; max_wavenumber=4, binning)
        @test argmax(spectrum.power) == length(spectrum.power)
        @test maximum(spectrum.power) > 1
    end
end

@testset "Radial spectra count physical Fourier modes" begin
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords; dtype=Float64)
    for n in (15, 16)
        spectra = map(((RealFourier, Float64), (ComplexFourier, ComplexF64))) do (basis, dtype)
            bases = Tuple(basis(coords[axis]; size=n, bounds=(0.0, 2π)) for axis in ("x", "y"))
            field = ScalarField(dist, "u", bases, dtype)
            set!(field, (x, y) -> 1 + cos(x) + cos((n ÷ 2)*x))
            power_spectrum(field; binning=CustomBinning([0., 0.5, 1.1, n ÷ 2 + 0.1]))
        end
        real_fft, full_fft = spectra
        @test real_fft.bin_counts[1:2] == [1, 4]
        @test real_fft.bin_counts == full_fft.bin_counts
        @test real_fft.power ≈ full_fft.power
    end
end

@testset "Float32 Fourier coefficients are squared at the power accumulator's precision" begin
    domain = PeriodicDomain(8; dtype=Float32)
    u = ScalarField(domain, "u")
    set!(u, 1f19)
    dc_power = abs2(8 * Float64(1f19))
    @test first(power_spectrum(u).power) ≈ dc_power
    @test first(Tarang.calculate_spectral_power(u)) ≈ dc_power
    v = VectorField(domain, "v")
    set!(v[1], 1f19)
    @test first(Tarang.calculate_spectral_kinetic_energy(v; apply_half=false)) ≈ dc_power
end

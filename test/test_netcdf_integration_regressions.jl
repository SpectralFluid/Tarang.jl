using Test
using MPI
using NetCDF
using Statistics: mean, var
using Tarang

MPI.Initialized() || MPI.Init()

function _serial_output_field(name::String="u"; size=4)
    coords = CartesianCoordinates("x")
    dist = Distributor(coords; comm=MPI.COMM_SELF, mesh=(1,), dtype=Float64)
    basis = RealFourier(coords["x"]; size, bounds=(0.0, 2pi))
    field = ScalarField(dist, name, (basis,), Float64)
    ensure_layout!(field, :g)
    return dist, field
end

function _write_merge_slab(base::String, rank::Int;
                           start::Int, count::Int, global_count::Int,
                           mpi_size::Int, value::Float64=Float64(rank),
                           slab_metadata::Bool=true, grid_space::Int=1,
                           declare_mpi_size::Bool=true, records::Int=1)
    setdir = "$(base)_s1"
    mkpath(setdir)
    file = joinpath(setdir, "$(basename(base))_s1_p$(rank).nc")
    Tarang.create_empty_netcdf4_file!(file)
    Tarang.group_nccreate(file, "time", "sim_time", "sim_time", records; t=Float64)
    Tarang.group_ncwrite(Float64.(0:records-1), file, "time", "sim_time")
    attrs = Dict{String,Any}(
        "grid_space" => grid_space,
        "layout" => grid_space == 1 ? "g" : "c",
    )
    if slab_metadata
        attrs["global_shape"] = [global_count]
        attrs["start"] = [start]
        attrs["count"] = [count]
    end
    Tarang.group_nccreate(file, "vars", "q", "sim_time", records, "x", count;
                          t=Float64, atts=attrs)
    Tarang.group_ncwrite(fill(value, records, count), file, "vars", "q")
    global_attrs = Dict{String,Any}("processor_rank" => rank)
    declare_mpi_size && (global_attrs["mpi_size"] = mpi_size)
    NetCDF.ncputatt(file, "global", global_attrs)
    return file
end

function _write_metadata_less_scalar(base::String, rank::Int;
                                     mpi_size::Int, value::Float64)
    setdir = "$(base)_s1"
    mkpath(setdir)
    file = joinpath(setdir, "$(basename(base))_s1_p$(rank).nc")
    Tarang.create_empty_netcdf4_file!(file)
    Tarang.group_nccreate(file, "time", "sim_time", "sim_time", 1; t=Float64)
    Tarang.group_ncwrite([0.0], file, "time", "sim_time")
    Tarang.group_nccreate(file, "vars", "q", "sim_time", 1; t=Float64,
                          atts=Dict("grid_space" => 1, "layout" => "g"))
    Tarang.group_ncwrite([value], file, "vars", "q")
    NetCDF.ncputatt(file, "global", Dict{String,Any}(
        "mpi_size" => mpi_size,
        "processor_rank" => rank,
    ))
    return file
end

if get(ENV, "TARANG_TEST_NETCDF_OUTPUT", "1") != "0"
@testset "NetCDF output integration regressions" begin
    @testset "Float32 statistics accumulate in output precision" begin
        domain = PeriodicDomain(32, 2; dtype=Float32)
        u = ScalarField(domain, "u")
        for pair in ((2f37, 2f37), (-1f20, 1f20), (16777214f0, 16777216f0))
            data = grid_data!(u)
            data .= [pair[1 + iseven(i)] for i in axes(data,1)]
            reference = Float64.(data)
            h = NetCDFFileHandler(joinpath(mktempdir(), "stats"), u.dist, Dict("u"=>u); precision=Float64)
            add_mean_task!(h, u; name="mean")
            add_mean_task!(h, u; dims=:x, name="meanx")
            add_variance_task!(h, u; name="variance")
            add_variance_task!(h, u; dims=:x, name="varx")
            Tarang.process!(h; iteration=0, sim_time=0.)
            file = current_file(h)
            close(h)
            @test only(Tarang.group_ncread(file, "vars", "mean")) ≈ mean(reference)
            @test vec(Tarang.group_ncread(file, "vars", "meanx")) ≈ vec(mean(reference; dims=1))
            @test only(Tarang.group_ncread(file, "vars", "variance")) ≈ var(reference)
            @test vec(Tarang.group_ncread(file, "vars", "varx")) ≈ vec(var(reference; dims=1))
        end
    end

    @testset "A coefficient series preserves its FFT grid and precision" begin
        domain = PeriodicDomain(8)
        u = ScalarField(domain, "u")
        base = joinpath(mktempdir(), "coeff")
        function writer(mode, precision)
            h = NetCDFFileHandler(base, u.dist, Dict("u"=>u); mode, precision, parallel="virtual")
            add_task!(h, u; layout=:c, name="u")
            return h
        end
        set!(u, 1.)
        h = writer("overwrite", Float32)
        Tarang.process!(h; iteration=0, sim_time=0.)
        file = current_file(h)
        set_scales!(u, 9/8)
        set!(u, 1.)
        @test_throws ArgumentError Tarang.process!(h; iteration=1, sim_time=1.)
        @test h.file_write_num == Tarang.netcdf_file_info(file).gatts["committed_writes"] == 1
        set_scales!(u, 1.)
        set!(u, 2.)
        @test Tarang.process!(h; iteration=1, sim_time=1.)
        close(h)

        mismatch = writer("append", Float64)
        set!(u, 1 + 2.0^-26)
        @test_throws ArgumentError Tarang.process!(mismatch; iteration=2, sim_time=2.)
        @test mismatch.file_write_num == Tarang.netcdf_file_info(file).gatts["committed_writes"] == 2
        close(mismatch)
        resumed = writer("append", Float32)
        set!(u, 3.)
        @test Tarang.process!(resumed; iteration=2, sim_time=2.)
        close(resumed)

        merged = joinpath(dirname(base), "combined.nc")
        @test Tarang.merge_netcdf_files(base; output_name=merged, verbose=false)
        raw = Tarang.group_variable_metadata(file, "vars", "u")
        info = Tarang.group_variable_metadata(merged, "vars", "u")
        @test info.element_type == raw.element_type == Float32
        for key in ("layout", "grid_space", "complex_split", "source_geometry", "scales")
            @test info.atts[key] == raw.atts[key]
        end
        @test Tarang.group_ncread(merged, "vars", "u")[:,1,1] == [8,16,24]
    end

    @testset "Task names are unique and Float32 RMS widens before squaring" begin
        dom = PeriodicDomain(8, 6; dtype=Float32)
        u = ScalarField(dom, "u")
        set!(u, 2f20)
        h = NetCDFFileHandler(joinpath(mktempdir(), "stats"), u.dist, Dict("u"=>u); precision=Float64)
        add_rms_task!(h, u; name="rms")
        @test_throws ArgumentError add_task!(h, u; name=:rms)
        add_rms_task!(h, u; dims=:x, name="axis_max")
        @test_throws ArgumentError add_extrema_task!(h, u; name="axis")
        @test length(h.tasks) == 2
        Tarang.process!(h; iteration=0, sim_time=0.)
        for name in ("rms", "axis_max")
            @test all(≈(Float64(2f20)), Tarang.group_ncread(current_file(h), "vars", name))
        end
        close(h)
    end

    @testset "Append verifies slice indices, removed coordinates and physical coefficient modes" begin
        for kind in (:plane, :domain, :spectrum, :parity)
            path = joinpath(mktempdir(), "series")
            for attempt in 1:3
                changed = attempt == 2
                n = changed && kind == :parity ? 9 : 8
                lx = changed && kind in (:domain, :spectrum) ? π : 2π
                dom = PeriodicDomain(n, 6; L=(lx, 2π))
                u = ScalarField(dom, "u")
                set!(u, (x,y) -> cos(2π*x/lx) + sin(y))
                output = NetCDFFileHandler(path, u.dist, Dict("u"=>u); mode=attempt == 1 ? "overwrite" : "append")
                if kind in (:plane, :domain)
                    idx = changed && kind == :plane ? 5 : attempt == 3 ? 0.0 : 1
                    add_slice_task!(output, u; dim=:x, idx, name="result")
                else
                    add_task!(output, u; layout=:c, name="result")
                end
                if changed
                    @test_throws ArgumentError Tarang.process!(output; iteration=2, sim_time=2.)
                    @test Tarang.netcdf_file_info(current_file(output)).gatts["committed_writes"] == 1
                else
                    @test Tarang.process!(output; iteration=attempt, sim_time=Float64(attempt))
                end
                close(output)
            end
        end
    end

    @testset "analysis tasks write the requested spatial reductions" begin
        coords = CartesianCoordinates("y", "x", "z")
        dist = Distributor(coords; comm=MPI.COMM_SELF, mesh=(1,), dtype=Float64)
        bases = Tuple(RealFourier(coords[axis]; size=n) for (axis, n) in
                      zip(("y", "x", "z"), (3, 4, 5)))
        u = ScalarField(dist, "u", bases, Float64)
        values = [100i + 10j + k - 220.0 for i in 1:3, j in 1:4, k in 1:5]
        get_grid_data(u) .= values
        try
            mktempdir() do dir
                h = NetCDFFileHandler(joinpath(dir, "analysis"), dist, Dict("u" => u))
                try
                    add_mean_task!(h, u)
                    add_mean_task!(h, "u"; dims=(:y, :z), name="mean_yz")
                    add_profile_task!(h, u; dim=:y)
                    add_slice_task!(h, u; slices=(x=2, z=0.5), name="line")
                    add_variance_task!(h, u; dims=2, name="variance_x")
                    add_rms_task!(h, "u"; name="rms")
                    add_extrema_task!(h, u)
                    @test_throws ArgumentError add_slice_task!(h, u; dim=:t, idx=1)
                    @test_throws ArgumentError add_profile_task!(h, u)
                    @test Tarang.process!(h)
                    file = Tarang.current_file(h)
                    read_values(name) = Tarang.group_ncread(file, "vars", name)
                    @test only(read_values("u_mean")) ≈ mean(values)
                    @test dropdims(read_values("mean_yz"); dims=1) ≈ vec(mean(values; dims=(1, 3)))
                    @test dropdims(read_values("u_profile_y"); dims=1) ≈ vec(mean(values; dims=(2, 3)))
                    @test dropdims(read_values("line"); dims=1) == values[:, 2, 3]
                    @test dropdims(read_values("variance_x"); dims=1) ≈ dropdims(var(values; dims=2); dims=2)
                    @test only(read_values("rms")) ≈ sqrt(mean(abs2, values))
                    @test only(read_values("u_min")) == minimum(values)
                    @test only(read_values("u_max")) == maximum(values)
                finally
                    close(h)
                end
            end
        finally
            close(dist)
        end
    end

    @testset "field output protects unrelated files beside rank slabs" begin
        _, field = _serial_output_field()
        mktempdir() do dir
            stem = mkdir(joinpath(dir, "dump"))
            rank_file = joinpath(stem, "dump_p0.nc")
            Tarang.write_local_slab(rank_file, "field", [3.0], [0], [1])
            previous = read(rank_file)
            user_file = joinpath(stem, "dump_pressure.nc")
            write(user_file, "measurements")
            @test_throws ErrorException save_field(field, stem)
            @test read(user_file, String) == "measurements"
            rm(user_file)
            child = mkdir(joinpath(stem, "dump_p1.nc"))
            @test_throws ErrorException save_field(field, stem)
            @test isdir(child)
            @test read(rank_file) == previous
            rm(child)
            @test isfile(save_field(field, stem))
        end
    end

    @testset "failed field replacement preserves a readable generation" begin
        _, field = _serial_output_field()
        complex_field = ScalarField(PeriodicDomain(4; dtype=ComplexF64), "complex")
        mktempdir() do dir
            stem = joinpath(dir, "θ")
            fill!(grid_data!(field), 7.0)
            file = save_field(field, stem * ".nc", "u")
            old = read(file)
            @test_throws Exception save_field(complex_field, stem, "u")
            @test read(file) == old
            @test_throws Exception save_field(complex_field, stem, "another")
            @test read(file) == old
            fill!(grid_data!(field), 0.0)
            load_field!(field, file, "u")
            @test all(==(7.0), grid_data!(field))

            # A writer interrupted while switching to MPI can leave the last
            # complete serial file in the publication journal.
            fill!(grid_data!(field), 8.0)
            save_field(field, stem, "other")
            journal = mkdir(stem * ".tarang-publish")
            mv(file, joinpath(journal, "previous.nc"))
            fill!(grid_data!(field), 9.0)
            save_field(field, stem, "new")
            for (name, expected) in (("u", 7.0), ("other", 8.0), ("new", 9.0))
                load_field!(field, stem, name)
                @test all(==(expected), grid_data!(field))
            end
            @test !isdir(journal)

            # Changing rank counts stages before displacing a previous slab directory.
            mkdir(joinpath(dir, "distributed"))
            rank_file = joinpath(dir, "distributed", "distributed_p0.nc")
            write(rank_file, old)
            @test_throws Exception save_field(complex_field, dirname(rank_file), "u")
            @test read(rank_file) == old

            @test_throws ErrorException save_field(field, dirname(rank_file), "another")
            @test read(rank_file) == old
            @test isfile(save_field(field, dirname(rank_file), "u"))
            @test !isdir(dirname(rank_file))
        end
    end

    @testset "merge publishes only verified, committed samples" begin
        mktempdir() do dir
            base = joinpath(dir, "snap")
            files = [_write_merge_slab(base, rank; start=2rank, count=2,
                                       global_count=4, mpi_size=2, records=2+rank)
                     for rank in 0:1]
            for file in files
                NetCDF.ncputatt(file, "global", Dict("committed_writes" => 1,
                                                     "committed_total_writes" => 5))
            end
            output = joinpath(dir, "merged.nc")
            for mode in (Tarang.SIMPLE_CONCAT, Tarang.RECONSTRUCT, Tarang.DOMAIN_DECOMP)
                @test Tarang.merge_netcdf_files(base; output_name=output, merge_mode=mode, verbose=false)
                @test Tarang.group_ncread(output, "time", "sim_time") == [0.0]
                values = Tarang.group_ncread(output, "vars", "q")
                @test size(values, 1) == 1
                @test vec(values) == [0.0, 0.0, 1.0, 1.0]
            end
            prior = read(output)
            NetCDF.ncputatt(files[2], "global", Dict("committed_total_writes" => 6))
            @test !Tarang.merge_netcdf_files(base; output_name=output, cleanup=true, verbose=false)
            @test read(output) == prior
            @test all(isfile, files)

            # Overlap is detected during reconstruction, after writing the time
            # axis. A previously verified output must survive this later failure.
            _write_merge_slab(base, 1; start=0, count=2, global_count=4, mpi_size=2)
            NetCDF.ncputatt(files[2], "global", Dict("committed_writes" => 1,
                                                     "committed_total_writes" => 5))
            @test !Tarang.merge_netcdf_files(base; output_name=output, cleanup=true, verbose=false)
            @test read(output) == prior
            @test all(isfile, files)
        end
    end

    @testset "variance retains fluctuations around a large offset" begin
        dist, u = _serial_output_field()
        get_grid_data(u) .= 1.e12 .+ [-1.0, 0.0, 1.0, 0.0]
        h = Tarang.NetCDFFileHandler(joinpath(mktempdir(), "variance"), dist, Dict("u" => u))
        Tarang.add_variance_task!(h, u; name="sample_variance")
        @test Tarang.process!(h)
        @test only(Tarang.group_ncread(Tarang.current_file(h), "vars", "sample_variance")) ≈ 2/3
        close(h)
    end

    @testset "mutating callbacks cannot change fields or other tasks" begin
        isdefined(@__MODULE__, :test_output_postprocess_isolation) || include("netcdf_postprocess_support.jl")
        dist, _ = _serial_output_field()
        test_output_postprocess_isolation(dist)
    end
    @testset "output scales resample without changing the field" begin
        dist, u = _serial_output_field()
        original = cos.(collect(0:3) .* (2pi / 4))
        get_grid_data(u) .= original
        original_scales = u.scales
        h = Tarang.NetCDFFileHandler(joinpath(mktempdir(), "scaled"), dist, Dict("u" => u))
        Tarang.add_task!(h, u; name="base", scales=1)
        Tarang.add_task!(h, u; name="fine", scales=2)
        @test Tarang.process!(h; iteration=0, sim_time=0.0)
        file = Tarang.current_file(h)
        @test Tarang.group_ncread(file, "vars", "base") ≈ reshape(original, 1, 4)
        @test Tarang.group_ncread(file, "vars", "fine") ≈
              reshape(cos.(collect(0:7) .* (2pi / 8)), 1, 8) atol=1e-12
        @test get_grid_data(u) ≈ original
        @test u.scales == original_scales
        fine = Tarang.group_variable_metadata(file, "vars", "fine")
        # NetCDF may decode a one-element attribute as a scalar.
        count = fine.atts["count"]
        @test (count isa Number ? [count] : count) == [8]
        @test vec(Tarang.group_ncread(file, "grids", fine.dim_names[2])) ≈
              collect(0:7) .* (2pi / 8)
    end

    @testset "profiles and slices retain physical coordinates" begin
        domain = ChannelDomain(8, 7; Lx=6, Lz=2)
        u = ScalarField(domain, "u")
        set!(u, (x, z) -> z)
        base = joinpath(mktempdir(), "profiles")
        h = NetCDFFileHandler(base, domain.dist, Dict("u" => u))
        add_task!(h, u; name="raw")
        add_profile_task!(h, "u"; dim=:z, name="profile")
        add_slice_task!(h, u; dim=:x, idx=2, name="slice")
        @test Tarang.process!(h)
        file = current_file(h)
        z = 1 .- cospi.((0:6) ./ 6)
        for name in ("profile", "slice")
            dims = Tarang.group_variable_metadata(file, "vars", name).dim_names
            coord = Tarang.group_variable_metadata(file, "grids", dims[2])
            @test coord.atts["coordinate"] == "z"
            @test coord.atts["axis"] == "Z"
            @test coord.atts["bounds"] == [0., 2.]
            @test vec(Tarang.group_ncread(file, "grids", dims[2])) ≈ z
            @test vec(Tarang.group_ncread(file, "vars", name)) ≈ z
        end
        close(h)

        # Reproduce the coordinate values and labels written by older versions.
        dim = Tarang.group_variable_metadata(file, "vars", "profile").dim_names[2]
        Tarang.group_nccreate(file, "grids", dim, dim, 7;
            atts=Dict("axis" => "X", "coordinate" => "x", "standard_name" => "x", "bounds" => [0., 6.]))
        Tarang.group_ncwrite(collect(range(0., 1.; length=7)), file, "grids", dim)
        resumed = NetCDFFileHandler(base, domain.dist, Dict("u" => u); mode="append")
        add_task!(resumed, u; name="raw")
        add_profile_task!(resumed, u; dim=:z, name="profile")
        add_slice_task!(resumed, u; dim=:x, idx=2, name="slice")
        @test Tarang.process!(resumed; iteration=1, sim_time=0.1)
        @test current_file(resumed) == file
        @test vec(Tarang.group_ncread(file, "grids", dim)) ≈ z
        @test Tarang.group_variable_metadata(file, "grids", dim).atts["axis"] == "Z"
        @test Tarang.group_ncread(file, "vars", "profile") ≈ repeat(reshape(z, 1, :), 2, 1)
        close(resumed)
    end

    @testset "2D output scales resample every Fourier axis" begin
        # The scaled-output backward used to refine only the first axis (a
        # (14, 8) grid for scales=2), and an rfft axis whose base and output
        # half-spectra share a length (7 → 6 points) needs the grid resample.
        coords = CartesianCoordinates("x", "y")
        dist = Distributor(coords; comm=MPI.COMM_SELF, mesh=(1,), dtype=Float64)
        u = ScalarField(dist, "u", (RealFourier(coords["x"]; size=7, bounds=(0.0, 2pi)),
                                    RealFourier(coords["y"]; size=8, bounds=(0.0, 2pi))),
                        Float64)
        f(x, y) = cos(x) * (1 + sin(2y))
        nodes(n) = collect(0:n-1) .* (2pi / n)
        ensure_layout!(u, :g)
        get_grid_data(u) .= f.(nodes(7), nodes(8)')
        h = Tarang.NetCDFFileHandler(joinpath(mktempdir(), "scaled2d"), dist, Dict("u" => u))
        Tarang.add_task!(h, u; name="fine", scales=2)
        Tarang.add_task!(h, u; name="coarse", scales=0.75)
        @test Tarang.process!(h; iteration=0, sim_time=0.0)
        file = Tarang.current_file(h)
        @test Tarang.group_ncread(file, "vars", "fine") ≈
              reshape(f.(nodes(14), nodes(16)'), 1, 14, 16) atol=1e-12
        @test Tarang.group_ncread(file, "vars", "coarse") ≈
              reshape(f.(nodes(6), nodes(6)'), 1, 6, 6) atol=1e-12
        @test get_grid_data(u) ≈ f.(nodes(7), nodes(8)')
    end

    @testset "coefficient output scales retain the spectral shape" begin
        dist, u = _serial_output_field()
        fill!(get_grid_data(u), 1.0)
        h = Tarang.NetCDFFileHandler(joinpath(mktempdir(), "coeff"), dist, Dict("u" => u))
        Tarang.add_task!(h, u; name="u", layout="c", scales=2)
        @test Tarang.process!(h; iteration=0, sim_time=0.0)
        file = Tarang.current_file(h)
        data = Tarang.group_ncread(file, "vars", "u")
        @test size(data) == (1, 2, 3)
        meta = Tarang.group_variable_metadata(file, "vars", "u")
        @test meta.atts["count"] == [2, 3]
    end

    @testset "complex scalar output and requested precision" begin
        dist, u = _serial_output_field()
        fill!(get_grid_data(u), 1.25)
        for precision in (Float32, Float64)
            h = Tarang.NetCDFFileHandler(joinpath(mktempdir(), "typed"), dist,
                                         Dict("u" => u); precision)
            Tarang.add_task!(h, u; name="u")
            Tarang.add_task!(h, u; name="complex_mean", postprocess=_ -> 2 + 3im)
            @test Tarang.process!(h; iteration=0, sim_time=0.0)
            file = Tarang.current_file(h)
            @test eltype(Tarang.group_ncread(file, "vars", "u")) == precision
            value = Tarang.group_ncread(file, "vars", "complex_mean")
            @test value == reshape(precision[2, 3], 1, 2, 1)
            meta = Tarang.group_variable_metadata(file, "vars", "complex_mean")
            @test meta.atts["complex_split"] == 1
        end
    end

    @testset "append requires a complete spatial record" begin
        base = joinpath(mktempdir(), "sizes")
        dist, u = _serial_output_field(; size=8)
        set!(u, 1)
        first_write = NetCDFFileHandler(base, dist, Dict("u" => u))
        add_task!(first_write, u; name="u")
        @test Tarang.process!(first_write; iteration=0, sim_time=0.0)
        file = Tarang.current_file(first_write)
        close(first_write)

        small_dist, small = _serial_output_field(; size=4)
        resumed = NetCDFFileHandler(base, small_dist, Dict("u" => small); mode="append")
        add_task!(resumed, small; name="u")
        @test_throws DimensionMismatch Tarang.process!(resumed; iteration=1, sim_time=1.0)
        @test resumed.file_write_num == Tarang.netcdf_file_info(file).gatts["committed_writes"] == 1
        close(resumed)

        set!(u, 2)
        retry = NetCDFFileHandler(base, dist, Dict("u" => u); mode="append")
        add_task!(retry, u; name="u")
        @test Tarang.process!(retry; iteration=1, sim_time=1.0)
        @test Tarang.group_ncread(file, "vars", "u") == [fill(1.0, 1, 8); fill(2.0, 1, 8)]
        close(retry)
    end

    @testset "reopening append retries an incomplete record" begin
        dist, u = _serial_output_field()
        base = joinpath(mktempdir(), "incomplete")
        h = Tarang.NetCDFFileHandler(base, dist, Dict("u" => u); sim_dt=1.0)
        Tarang.add_task!(h, u; name="u")
        fail = Ref(false)
        Tarang.add_task!(h, u; name="second", postprocess=x -> (fail[] ? error("injected") : x))
        fill!(get_grid_data(u), 3.0)
        @test Tarang.process!(h; iteration=0, sim_time=0.0)
        fill!(get_grid_data(u), 7.0)
        fail[] = true
        @test_throws ErrorException Tarang.process!(h; iteration=1, sim_time=1.0)
        output = Tarang.current_file(h)
        @test Tarang.netcdf_file_info(output).gatts["committed_writes"] == 1
        @test Tarang.group_ncread(output, "vars", "u")[2, :] == fill(7.0, 4)
        restored = ScalarField(dist, "restored", u.bases, u.dtype)
        load_field!(restored, output, "u")
        @test get_grid_data(restored) == fill(3.0, 4)

        resumed = Tarang.NetCDFFileHandler(base, dist, Dict("u" => u); mode="append", sim_dt=1.0)
        @test resumed.file_write_num == 1
        Tarang.add_task!(resumed, u; name="u")
        Tarang.add_task!(resumed, u; name="second")
        fill!(get_grid_data(u), 7.0)
        @test Tarang.process!(resumed; iteration=1, sim_time=1.0)
        @test Tarang.group_ncread(Tarang.current_file(resumed), "vars", "second")[2, :] == fill(7.0, 4)
        @test Tarang.netcdf_file_info(Tarang.current_file(resumed)).gatts["committed_writes"] == 2
    end

    @testset "An interrupted row requires every existing task on retry" begin
        for committed in (0, 1)
            dist, u = _serial_output_field()
            v = ScalarField(dist, "v", u.bases, u.dtype)
            vars = Dict("u" => u, "v" => v)
            base = joinpath(mktempdir(), "tasks")
            h = NetCDFFileHandler(base, dist, vars)
            fail = Ref(false)
            add_task!(h, u; name="u")
            add_task!(h, v; name="v", postprocess=x -> (fail[] ? error("injected") : x))
            set!(u, 1)
            committed == 1 && Tarang.process!(h; iteration=0, sim_time=0.)
            set!(u, 22)
            fail[] = true
            @test_throws ErrorException Tarang.process!(h; iteration=1, sim_time=1.)
            file = current_file(h)
            close(h)
            resumed = NetCDFFileHandler(base, dist, vars; mode="append")
            add_task!(resumed, v; name="v")
            @test_throws ArgumentError Tarang.process!(resumed; iteration=1, sim_time=1.)
            @test Tarang.netcdf_file_info(file).gatts["committed_writes"] == committed
            set!(u, 33)
            add_task!(resumed, u; name="u")
            @test Tarang.process!(resumed; iteration=1, sim_time=1.)
            @test Tarang.group_ncread(file, "vars", "u")[end, :] == fill(33., 4)
            @test Tarang.netcdf_file_info(file).gatts["committed_writes"] == committed + 1
            close(resumed)
        end
    end

    @testset "Appending full fields and profiles checks physical coordinates" begin
        for profile in (false, true)
            base = joinpath(mktempdir(), "coords")
            for (iteration, length_z) in enumerate((1., 2., 1.))
                domain = ChannelDomain(6, 8; Lz=length_z)
                u = ScalarField(domain, "u")
                set!(u, (x, z) -> z)
                h = NetCDFFileHandler(base, u.dist, Dict("u" => u);
                                      mode=iteration == 1 ? "overwrite" : "append")
                if profile
                    add_profile_task!(h, "u"; dim=:z, name="u")
                else
                    add_task!(h, u; name="u")
                end
                if iteration == 2
                    @test_throws ArgumentError Tarang.process!(h; iteration, sim_time=Float64(iteration))
                    @test Tarang.netcdf_file_info(current_file(h)).gatts["committed_writes"] == 1
                else
                    @test Tarang.process!(h; iteration, sim_time=Float64(iteration))
                end
                close(h)
            end
        end
    end

    @testset "failed rollover preserves the cumulative write count" begin
        dist, u = _serial_output_field()
        base = joinpath(mktempdir(), "rollover")
        h = Tarang.NetCDFFileHandler(base, dist, Dict("u" => u); max_writes=1)
        fail = Ref(false)
        Tarang.add_task!(h, u; name="u", postprocess=x -> (fail[] ? error("injected") : x))
        @test Tarang.process!(h; iteration=0, sim_time=0.0)
        fail[] = true
        @test_throws ErrorException Tarang.process!(h; iteration=1, sim_time=1.0)
        resumed = Tarang.NetCDFFileHandler(base, dist, Dict("u" => u); mode="append", max_writes=1)
        @test resumed.set_num == 2
        @test resumed.file_write_num == 0
        @test resumed.total_write_num == 1
        Tarang.add_task!(resumed, u; name="u")
        @test Tarang.process!(resumed; iteration=1, sim_time=1.0)
        @test resumed.total_write_num == 2
    end

    @testset "overwrite cleanup matches only the exact handler name" begin
        tmp = mktempdir()
        exact_dir = joinpath(tmp, "snap_s1")
        sibling_dir = joinpath(tmp, "snap_stats_s1")
        similarly_named = joinpath(tmp, "snapshot_s2")
        exact_file = joinpath(tmp, "snap_s2.nc")
        mkpath(exact_dir)
        mkpath(sibling_dir)
        mkpath(similarly_named)
        write(exact_file, "old output")

        dist, _ = _serial_output_field()
        Tarang.NetCDFFileHandler(joinpath(tmp, "snap"), dist, Dict{String,Any}();
                                 mode="overwrite")

        @test !ispath(exact_dir)
        @test !ispath(exact_file)
        @test isdir(sibling_dir)
        @test isdir(similarly_named)
    end

    @testset "append resumes the existing record and counters" begin
        tmp = mktempdir()
        dist, u = _serial_output_field()
        base = joinpath(tmp, "history")

        fill!(get_grid_data(u), 1.0)
        first = Tarang.NetCDFFileHandler(base, dist, Dict("u" => u);
                                         mode="overwrite", max_writes=4)
        Tarang.add_task!(first, u; name="u")
        @test Tarang.process!(first; iteration=0, sim_time=0.0, wall_time=0.0,
                              timestep=0.1)

        fill!(get_grid_data(u), 2.0)
        resumed = Tarang.NetCDFFileHandler(base, dist, Dict("u" => u);
                                           mode="append", max_writes=4)
        Tarang.add_task!(resumed, u; name="u")
        @test resumed.set_num == 1
        @test resumed.file_write_num == 1
        @test resumed.total_write_num == 1
        @test Tarang.process!(resumed; iteration=1, sim_time=1.0, wall_time=1.0,
                              timestep=0.1)

        file = Tarang.current_file(resumed)
        @test Tarang.group_ncread(file, "time", "sim_time") == [0.0, 1.0]
        values = Tarang.group_ncread(file, "vars", "u")
        @test values[1, :] == fill(1.0, 4)
        @test values[2, :] == fill(2.0, 4)
        @test resumed.file_write_num == 2
        @test resumed.total_write_num == 2
    end

    @testset "wall cadence continues from the previous process" begin
        dist, u = _serial_output_field()
        base = joinpath(mktempdir(), "wall")
        handler = NetCDFFileHandler(base, dist, Dict("u" => u); wall_dt=10.0)
        @test process!(handler; iteration=1, sim_time=1.0, wall_time=100.0)
        resumed = NetCDFFileHandler(base, dist, Dict("u" => u); mode="append", wall_dt=10.0)
        @test !process!(resumed; iteration=2, sim_time=2.0, wall_time=9.0)
        @test process!(resumed; iteration=3, sim_time=3.0, wall_time=10.0)
        @test Tarang.group_ncread(Tarang.current_file(resumed), "time", "wall_time") == [100., 110.]
    end

    @testset "handler adopts the Distributor communicator" begin
        tmp = mktempdir()
        dist, _ = _serial_output_field()
        handler = Tarang.NetCDFFileHandler(joinpath(tmp, "self_comm"), dist,
                                           Dict{String,Any}(); mode="append")
        Tarang.init_mpi!(handler)
        @test handler.comm === MPI.COMM_SELF
        @test handler.rank == MPI.Comm_rank(MPI.COMM_SELF)
        @test handler.size == MPI.Comm_size(MPI.COMM_SELF)
    end

    @testset "file-creation and postprocess failures restore handler state" begin
        tmp = mktempdir()
        dist, u = _serial_output_field()

        blocker = joinpath(tmp, "not_a_directory")
        write(blocker, "block mkdir")
        bad_path = Tarang.NetCDFFileHandler(joinpath(blocker, "snap"), dist,
                                            Dict("u" => u); sim_dt=1.0)
        @test_throws Exception Tarang.process!(bad_path; iteration=0, sim_time=0.0,
                                               wall_time=0.0, timestep=0.1)
        @test bad_path.total_write_num == 0
        @test bad_path.file_write_num == 0
        @test bad_path.set_num == 1
        @test bad_path.last_sim_div == -1

        bad_post = Tarang.NetCDFFileHandler(joinpath(tmp, "bad_post"), dist,
                                            Dict("u" => u); sim_dt=1.0)
        Tarang.add_task!(bad_post, u; name="u",
                         postprocess=_ -> error("injected postprocess failure"))
        @test_throws ErrorException Tarang.process!(bad_post; iteration=0, sim_time=0.0,
                                                    wall_time=0.0, timestep=0.1)
        @test bad_post.total_write_num == 0
        @test bad_post.file_write_num == 0
        @test bad_post.set_num == 1
        @test bad_post.last_sim_div == -1
        @test isempty(bad_post._created_vars)
    end

    @testset "retry reconciles variables left by a partial append write" begin
        tmp = mktempdir()
        dist, a = _serial_output_field("a")
        b = ScalarField(dist, "b", a.bases, Float64)
        ensure_layout!(b, :g)
        fill!(get_grid_data(a), 3.0)
        fill!(get_grid_data(b), 7.0)

        fail_second = Ref(true)
        handler = Tarang.NetCDFFileHandler(joinpath(tmp, "retry"), dist,
                                           Dict("a" => a, "b" => b);
                                           mode="append")
        Tarang.add_task!(handler, a; name="a")
        Tarang.add_task!(handler, b; name="b", postprocess=data -> begin
            fail_second[] && error("injected second-task failure")
            data
        end)

        @test_throws ErrorException Tarang.process!(handler; iteration=0, sim_time=0.0,
                                                    wall_time=0.0, timestep=0.1)
        @test handler.total_write_num == 0
        @test handler.file_write_num == 0
        fail_second[] = false
        @test Tarang.process!(handler; iteration=0, sim_time=0.0,
                              wall_time=0.0, timestep=0.1)

        file = Tarang.current_file(handler)
        @test Tarang.group_ncread(file, "time", "sim_time") == [0.0]
        @test Tarang.group_ncread(file, "vars", "a") == reshape(fill(3.0, 4), 1, 4)
        @test Tarang.group_ncread(file, "vars", "b") == reshape(fill(7.0, 4), 1, 4)
        @test handler.total_write_num == 1
        @test handler.file_write_num == 1
    end
end
end

if get(ENV, "TARANG_TEST_NETCDF_MERGE", "1") != "0"
@testset "NetCDF merger fails closed" begin
    @testset "missing slab is incomplete and never cleaned up" begin
        tmp = mktempdir()
        cd(tmp) do
            source = _write_merge_slab("missing", 0;
                                       start=0, count=2, global_count=4, mpi_size=2)
            @test !Tarang.merge_netcdf_files("missing"; cleanup=true, verbose=false)
            @test isfile(source)
            @test !isfile(joinpath("missing_s1", "missing_s1.nc"))
        end
    end

    @testset "merge validates committed clocks and exact handler names" begin
        mktempdir() do dir
            base = joinpath(dir, "ours")
            files = [_write_merge_slab(base, r; start=2r, count=2, global_count=4,
                                        mpi_size=2, records=2) for r in 0:1]
            output = joinpath(dir, "merged.nc")
            foreign = joinpath(dirname(first(files)), "notours_s1_p5.nc")
            cp(first(files), foreign)
            for file in files
                NetCDF.ncputatt(file, "global", Dict("committed_writes"=>1))
                Tarang.group_nccreate(file, "time", "iteration", "sim_time", 2; t=Int32)
                Tarang.group_ncwrite(Int32[1,2], file, "time", "iteration")
            end
            Tarang.group_ncwrite([0.0,999.0], files[2], "time", "sim_time")
            @test Tarang.merge_netcdf_files(base; output_name=output, verbose=false)
            prior = read(output)
            Tarang.group_ncwrite([1.0,999.0], files[2], "time", "sim_time")
            @test !Tarang.merge_netcdf_files(base; output_name=output, cleanup=true, verbose=false)
            Tarang.group_ncwrite([0.0,999.0], files[2], "time", "sim_time")
            Tarang.group_ncwrite(Int32[2,2], files[2], "time", "iteration")
            @test !Tarang.merge_netcdf_files(base; output_name=output, cleanup=true, verbose=false)
            @test read(output) == prior
            @test all(isfile, files)
            Tarang.group_ncwrite(Int32[1,3], files[2], "time", "iteration")
            @test Tarang.merge_netcdf_files(base; output_name=output, cleanup=true, verbose=false)
            @test isfile(foreign)
            @test all(!isfile, files)
            @test !Tarang.merge_netcdf_files(base; cleanup=true, verbose=false)
            @test isfile(foreign)
        end
    end

    @testset "streamed reconstruction across tile and rank boundaries" begin
        mktempdir() do dir
            base = joinpath(dir, "tiles")
            # Each rank spans multiple transfer tiles. Make all three axes
            # contribute to the values to expose stride and offset errors.
            expected = reshape(Int32.(1:(5 * 131 * 827)), 5, 131, 827)
            for (rank, yrange) in enumerate((1:413, 414:827))
                file = _write_merge_slab(base, rank-1; start=first(yrange)-1,
                    count=length(yrange), global_count=827, mpi_size=2, records=5)
                Tarang.group_nccreate(file, "vars", "tracer", "sim_time", 5,
                    "ix", 131, "iy", length(yrange); t=Int32,
                    atts=Dict("start"=>[0, first(yrange)-1], "count"=>[131, length(yrange)],
                              "global_shape"=>[131, 827]))
                Tarang.group_ncwrite(expected[:, :, yrange], file, "vars", "tracer")
            end
            @test Tarang.merge_netcdf_files(base; verbose=false)
            actual = Tarang.group_ncread(joinpath(base * "_s1", "tiles_s1.nc"), "vars", "tracer")
            @test eltype(actual) === Int32
            @test actual == expected
        end
    end

    @testset "overlapping slabs are rejected and retained" begin
        tmp = mktempdir()
        cd(tmp) do
            p0 = _write_merge_slab("overlap", 0;
                                   start=0, count=4, global_count=4, mpi_size=2,
                                   value=1.0)
            p1 = _write_merge_slab("overlap", 1;
                                   start=0, count=4, global_count=4, mpi_size=2,
                                   value=2.0)
            @test !Tarang.merge_netcdf_files("overlap"; cleanup=true, verbose=false)
            @test isfile(p0)
            @test isfile(p1)
            @test !isfile(joinpath("overlap_s1", "overlap_s1.nc"))
        end
    end

    @testset "multi-rank reconstruction refuses missing slab metadata" begin
        tmp = mktempdir()
        cd(tmp) do
            p0 = _write_merge_slab("metadata_less", 0;
                                   start=0, count=2, global_count=4, mpi_size=2,
                                   value=1.0, slab_metadata=false)
            p1 = _write_merge_slab("metadata_less", 1;
                                   start=2, count=2, global_count=4, mpi_size=2,
                                   value=2.0, slab_metadata=false)
            @test !Tarang.merge_netcdf_files("metadata_less";
                                              cleanup=true, verbose=false)
            @test isfile(p0)
            @test isfile(p1)
            @test !isfile(joinpath("metadata_less_s1", "metadata_less_s1.nc"))
        end
    end

    @testset "metadata-free replicated scalars are not guessed as reconstruction" begin
        tmp = mktempdir()
        cd(tmp) do
            p0 = _write_metadata_less_scalar("metadata_less_scalar", 0;
                                             mpi_size=2, value=1.0)
            p1 = _write_metadata_less_scalar("metadata_less_scalar", 1;
                                             mpi_size=2, value=2.0)
            @test !Tarang.merge_netcdf_files("metadata_less_scalar";
                                              cleanup=true, verbose=false)
            @test isfile(p0)
            @test isfile(p1)
            @test !isfile(joinpath("metadata_less_scalar_s1",
                                   "metadata_less_scalar_s1.nc"))
        end
    end

    @testset "Legacy serial records at a merge destination survive" begin
        base = joinpath(mktempdir(), "colliding")
        dist, u = _serial_output_field()
        h = NetCDFFileHandler(base, dist, Dict("u"=>u))
        add_task!(h, u; name="u")
        @test Tarang.process!(h; iteration=2, sim_time=2.)
        file = current_file(h)
        close(h)
        sources = [_write_merge_slab(base, rank; start=2rank, count=2, global_count=4, mpi_size=2)
                   for rank in 0:1]
        @test !merge_netcdf_files(base; cleanup=true, verbose=false)
        @test Tarang.group_ncread(file, "time", "sim_time") == [2.]
        @test all(isfile, sources)
        @test_throws ErrorException NetCDFFileHandler(base, dist, Dict("u"=>u); mode="append")
    end

    @testset "A merged-only set retains its clock when appending" begin
        base = joinpath(mktempdir(), "archived")
        for rank in 0:1
            _write_merge_slab(base, rank; start=2rank, count=2, global_count=4, mpi_size=2)
        end
        @test merge_netcdf_files(base; cleanup=true, verbose=false)
        dist, u = _serial_output_field()
        h = NetCDFFileHandler(base, dist, Dict("u"=>u); mode="append")
        @test h.set_num == 2 && h.total_write_num == 1
        add_task!(h, u; name="u")
        @test Tarang.process!(h; iteration=2, sim_time=2.)
        @test Tarang.group_ncread(current_file(h), "time", "write_number") == [2]
        close(h)
    end

    @testset "output cannot alias an input file" begin
        tmp = mktempdir()
        cd(tmp) do
            source = _write_merge_slab("alias", 0;
                                       start=0, count=2, global_count=2, mpi_size=1)
            merger = Tarang.NetCDFMerger("alias"; output_name=source,
                                         cleanup=true, verbose=false)
            @test !Tarang.merge_files!(merger)
            @test isfile(source)
        end
    end

    @testset "filesystem aliases of an input are rejected without mutation" begin
        tmp = mktempdir()
        cd(tmp) do
            source = _write_merge_slab("alias_link", 0;
                                       start=0, count=2, global_count=2, mpi_size=1)
            output_alias = joinpath("alias_link_s1", "linked_output.nc")
            symlink(abspath(source), output_alias)
            merger = Tarang.NetCDFMerger("alias_link"; output_name=output_alias,
                                         cleanup=false, verbose=false)
            @test !Tarang.merge_files!(merger)
            @test isfile(source)
            @test islink(output_alias)
            @test Base.Filesystem.samefile(source, output_alias)
        end
    end

    @testset "coefficient reconstruction rejects even a minor coverage gap" begin
        tmp = mktempdir()
        cd(tmp) do
            p0 = _write_merge_slab("coeff_gap", 0;
                                   start=0, count=10, global_count=20, mpi_size=2,
                                   value=1.0, grid_space=0)
            p1 = _write_merge_slab("coeff_gap", 1;
                                   start=11, count=9, global_count=20, mpi_size=2,
                                   value=2.0, grid_space=0)
            @test !Tarang.merge_netcdf_files(
                "coeff_gap"; merge_mode=Tarang.DOMAIN_DECOMP,
                cleanup=true, verbose=false)
            @test isfile(p0)
            @test isfile(p1)
            @test !isfile(joinpath("coeff_gap_s1", "coeff_gap_s1.nc"))
        end
    end

    @testset "multi-rank inputs must declare their complete rank count" begin
        tmp = mktempdir()
        cd(tmp) do
            p0 = _write_merge_slab("unknown_size", 0;
                                   start=0, count=2, global_count=4, mpi_size=2,
                                   declare_mpi_size=false)
            p1 = _write_merge_slab("unknown_size", 1;
                                   start=2, count=2, global_count=4, mpi_size=2,
                                   declare_mpi_size=false)
            @test !Tarang.merge_netcdf_files(
                "unknown_size"; cleanup=true, verbose=false)
            @test isfile(p0)
            @test isfile(p1)
            @test !isfile(joinpath("unknown_size_s1", "unknown_size_s1.nc"))
        end
    end

    @testset "complete disjoint slabs may be cleaned after verification" begin
        tmp = mktempdir()
        cd(tmp) do
            p0 = _write_merge_slab("complete", 0;
                                   start=0, count=2, global_count=4, mpi_size=2,
                                   value=1.0)
            p1 = _write_merge_slab("complete", 1;
                                   start=2, count=2, global_count=4, mpi_size=2,
                                   value=2.0)
            @test Tarang.merge_netcdf_files("complete"; cleanup=true, verbose=false)
            @test !isfile(p0)
            @test !isfile(p1)
            merged = joinpath("complete_s1", "complete_s1.nc")
            @test isfile(merged)
            @test Tarang.group_ncread(merged, "vars", "q") ==
                  reshape([1.0, 1.0, 2.0, 2.0], 1, 4)
        end
    end
end
end

@testset "NetCDF merger accepts a base path with a directory component" begin
    # The handler's base_path normally carries a directory ("out/snap"); the
    # merger used to build its match pattern from the full path and compare it
    # against basename(file), so it silently found no processor files.
    tmp = mktempdir()
    base = joinpath(tmp, "out", "dirbase")
    mkpath(dirname(base))
    p0 = _write_merge_slab(base, 0; start=0, count=2, global_count=4, mpi_size=2, value=1.0)
    p1 = _write_merge_slab(base, 1; start=2, count=2, global_count=4, mpi_size=2, value=2.0)
    merger = Tarang.NetCDFMerger(base; verbose=false)
    @test basename.(merger.processor_files) == ["dirbase_s1_p0.nc", "dirbase_s1_p1.nc"]
    @test merger.output_file == joinpath(tmp, "out", "dirbase_s1", "dirbase_s1.nc")
    @test Tarang.merge_files!(merger)
    @test vec(Tarang.group_ncread(merger.output_file, "vars", "q")) == [1.0, 1.0, 2.0, 2.0]
    @test isfile(p0) && isfile(p1)
end

@testset "derivative expression task resolves the coordinate from the field" begin
    # `add_task!(handler, "∂x(u)")` is documented syntax; it used to reach
    # `Differentiate(field, :x, 1)` and die with a MethodError because the
    # handler's `vars` carries fields, not coordinates.
    dist, u = _serial_output_field("u")
    xs = vec(collect(local_grids(dist, u.bases[1])[1]))
    grid_data!(u) .= sin.(xs)
    tmp = mktempdir()
    h = NetCDFFileHandler(joinpath(tmp, "expr"), dist, Dict("u" => u); mode="overwrite")
    add_task!(h, "∂x(u)"; name="dux")
    @test process!(h; iteration=0, sim_time=0.0, wall_time=0.0, timestep=0.1)
    f = current_file(h)
    close!(h)
    @test vec(Tarang.group_ncread(f, "vars", "dux")) ≈ cos.(xs) atol=1e-12
    # An unknown coordinate is a clear ArgumentError naming the alternatives.
    err = try
        Tarang.create_differentiate_operator(u, "y", 1, Dict{String, Any}())
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("no coordinate named \"y\"", sprint(showerror, err))
end

@testset "virtual merge requires a complete matching set" begin
    mktempdir() do dir
        h = Tarang.VirtualFileHandler(dir, "snap"; comm=MPI.COMM_SELF)
        base = joinpath(dir, "snap_s1")
        for (key, value) in (("nprocs", [2.]), ("sim_time", [0.1]), ("iteration", [1.]), ("q_gshape", [4.]))
            Tarang._nc_put(base * ".nc", key, value)
        end
        for p in 0:1
            file = base * "_p$p.nc"
            Tarang._nc_put(file, "q", Float32[2p+1, 2p+2])
            Tarang._nc_put(file, "q_start", [Float64(2p+1)])
        end
        output = Tarang.merge_virtual!(h)
        @test NetCDF.ncread(output, "q") == Float32[1,2,3,4]
        @test eltype(NetCDF.ncread(output, "q")) == Float32
        prior = read(output)
        rankfile = base * "_p1.nc"
        NetCDF.ncwrite([2.0], rankfile, "q_start")
        @test_throws ErrorException Tarang.merge_virtual!(h)
        @test read(output) == prior
        rm(rankfile)
        @test_throws ErrorException Tarang.merge_virtual!(h)
        Tarang._nc_put(rankfile, "other", [1.0])
        @test_throws ErrorException Tarang.merge_virtual!(h)
        rm(rankfile)
        Tarang._nc_put(rankfile, "q", Float32[4])
        Tarang._nc_put(rankfile, "q_start", [4.0])
        @test_throws ErrorException Tarang.merge_virtual!(h)
        @test read(output) == prior
    end
end

module MergeCommandIntegration
import Pkg
# The executable activates its own project. Restore the suite's environment on return.
let project = Base.active_project(), original_path = copy(LOAD_PATH)
    try
        include(joinpath(@__DIR__, "..", "scripts", "merge_netcdf.jl"))
    finally
        Pkg.activate(dirname(project); io=devnull)
        empty!(LOAD_PATH)
        append!(LOAD_PATH, original_path)
    end
end
end

@testset "merge command resolves all destinations before cleanup" begin
    mktempdir() do dir
        cd(dir) do
            function source(base, value)
                _write_merge_slab(base, 0; start=0, count=2, global_count=2, mpi_size=1, value)
            end
            local_slab = source("snap", 1.)
            other_slab = source(joinpath("other", "snap"), 2.)
            target = abspath("combined.nc")
            cli(args...) = MergeCommandIntegration.main(["--quiet", args...])
            @test cli("--cleanup", "--output", target, "snap", "other/snap") == 1
            @test all(isfile, [local_slab, other_slab])
            @test !ispath(target)
            @test cli("--cleanup", "--output", target, "other/snap") == 0
            @test isfile(local_slab)
            @test !isfile(other_slab)
            @test vec(Tarang.group_ncread(target, "vars", "q")) == [2,2]
            @test cli("absent", "snap") == 1
            @test isfile(joinpath("snap_s1", "snap_s1.nc"))

            # Flat, qualified input and nested handler directories are supported too.
            flat = source("flat", 3.)
            flat_target = joinpath("other", basename(flat))
            mv(flat, flat_target)
            @test cli("--cleanup", "other/flat") == 0
            @test !isfile(flat_target)
            @test isfile(joinpath("other", "flat_s1.nc"))
            source(joinpath("series", "series"), 4.)
            @test cli("--auto", "--set", "1") == 0
            @test isfile(joinpath("series", "series_s1.nc"))
        end
    end
end

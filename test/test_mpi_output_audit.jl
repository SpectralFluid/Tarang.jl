# Guards for the round-4 MPI output audit (2026-06-23).
#
# #9 — NetCDFFileHandler.process! gated on a per-rank check_schedule whose wall_dt
#   decision diverges across ranks (per-rank wall clock). Divergent ranks would
#   enter/skip the collective writes (MPI.Barrier / MPI.Allreduce) inconsistently
#   → DEADLOCK. The decision is now MPI.Bcast! from rank 0 (mirrors VFH).
# #10 — complex-field checkpoints split data into a leading [real,imag] dim before
#   build_layout_metadata, whose ndims check then dropped all start/count attrs, so
#   the RECONSTRUCT merge mis-inferred a single-axis decomposition (scrambled the
#   restart on a >=2D mesh). The split dim is now accounted.
using Test
using MPI
MPI.Initialized() || MPI.Init()
using Tarang
using PencilArrays

const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nprocs = MPI.Comm_size(comm)
if nprocs < 2
    rank == 0 && @warn "MPI output audit test needs >= 2 ranks; got $nprocs"
    MPI.Finalize(); exit(0)
end

const pid0 = (r = Ref(Int(getpid())); MPI.Bcast!(r, 0, comm); r[])
const outdir = joinpath(tempdir(), "tarang_outaudit_np$(nprocs)_$(pid0)")
rank == 0 && mkpath(outdir)
MPI.Barrier(comm)

@testset "MPI output audit (np=$nprocs)" begin

    @testset "Float32 reductions widen across distributed slabs" begin
        domain = PeriodicDomain(32, 8; dtype=Float32)
        u = ScalarField(domain, "u")
        writer = NetCDFFileHandler(joinpath(outdir, "wide_stats"), u.dist, Dict("u"=>u); precision=Float64)
        add_mean_task!(writer, u; name="mean")
        add_mean_task!(writer, u; dims=:x, name="meanx")
        add_variance_task!(writer, u; name="variance")
        add_variance_task!(writer, u; dims=:x, name="varx")
        set!(u, 2f37)
        Tarang.process!(writer; iteration=0, sim_time=0.)
        path = current_file(writer)
        @test all(≈(Float64(2f37)), Tarang.group_ncread(path, "vars", "mean"))
        @test all(≈(Float64(2f37)), Tarang.group_ncread(path, "vars", "meanx"))
        data = PencilArrays.global_view(grid_data!(u))
        for I in CartesianIndices(data)
            data[I] = iseven(I[1]) ? 16777214f0 : 16777216f0
        end
        Tarang.process!(writer; iteration=1, sim_time=1.)
        @test Tarang.group_ncread(path, "vars", "variance")[2] ≈ 256/255
        @test all(≈(32/31), Tarang.group_ncread(path, "vars", "varx")[2,:])
        close(writer)
    end

    @testset "Rank-count changes preserve records through merge and cleanup" begin
        coords = CartesianCoordinates("x","y")
        bases = (RealFourier(coords["x"]; size=8, bounds=(0.,2π)),
                 RealFourier(coords["y"]; size=8, bounds=(0.,2π)))
        dist = Distributor(coords; comm)
        u = ScalarField(dist, "u", bases, Float32)
        set!(u, 2f20)
        path = joinpath(outdir, "rank_change")
        h = NetCDFFileHandler(joinpath(outdir, "rms"), dist, Dict("u"=>u); precision=Float64)
        add_rms_task!(h, u; name="rms")
        add_rms_task!(h, u; dims=:y, name="axis")
        @test Tarang.process!(h; iteration=1, sim_time=1.)
        @test all(≈(Float64(2f20)), Tarang.group_ncread(current_file(h), "vars", "rms"))
        @test all(≈(Float64(2f20)), Tarang.group_ncread(current_file(h), "vars", "axis"))
        close(h)
        h = NetCDFFileHandler(path, dist, Dict("u"=>u))
        add_task!(h, u; name="u")
        @test Tarang.process!(h; iteration=1, sim_time=1.)
        close(h)
        MPI.Barrier(comm)
        if rank == 0
            serial = Distributor(coords; comm=MPI.COMM_SELF)
            v = ScalarField(serial, "v", bases, Float64)
            set!(v, 33.)
            resume = NetCDFFileHandler(path, serial, Dict("v"=>v); mode="append")
            add_task!(resume, v; name="v")
            @test resume.set_num == 2
            @test !Tarang.process!(resume; iteration=1, sim_time=1.)
            @test Tarang.process!(resume; iteration=2, sim_time=2.)
            file = current_file(resume)
            close(resume)
            @test merge_netcdf_files(path; set_number=1, cleanup=true, verbose=false)
            merged = joinpath(path * "_s1", "rank_change_s1.nc")
            merged_var = Tarang.group_variable_metadata(merged, "vars", "u")
            @test merged_var.atts["global_shape"] == [8,8]
            @test !haskey(merged_var.atts, "local_shape")
            @test Tarang.group_ncread(merged,"time","sim_time") == [1.]
            @test Tarang.group_ncread(file,"time","write_number") == [2]
            @test all(==(33.), Tarang.group_ncread(file,"vars","v"))
        end
        MPI.Barrier(comm)
        resumed = NetCDFFileHandler(path, dist, Dict("u"=>u); mode="append")
        add_task!(resumed, u; name="u")
        @test resumed.set_num == 3
        @test Tarang.process!(resumed; iteration=3, sim_time=3.)
        @test Tarang.group_ncread(current_file(resumed),"time","write_number") == [3]
        close(resumed)
    end

    # --- #9: divergent wall_dt schedule must NOT deadlock (Bcast'd decision) ---
    @testset "wall_dt schedule synced across ranks (no deadlock)" begin
        N = 8
        coords = CartesianCoordinates("x", "y")
        dist = Distributor(coords)
        xb = RealFourier(coords["x"]; size=N, bounds=(0.0, 2π))
        yb = RealFourier(coords["y"]; size=N, bounds=(0.0, 2π))
        u = ScalarField(dist, "u", (xb, yb), Float64)
        ensure_layout!(u, :g)
        h = Tarang.NetCDFFileHandler(joinpath(outdir, "chk9"), dist, Dict{String,Any}();
                                     wall_dt=1.0, max_writes=1, parallel="gather")
        Tarang.add_task!(h, u; name="u")
        # Call 1: all ranks at wall=1.5 → div=1 → all schedule (synced).
        Tarang.process!(h; iteration=1, sim_time=0.0, wall_time=1.5, timestep=1)
        MPI.Barrier(comm)
        # Call 2: DIVERGENT — rank 0 crosses to div=2 (schedules), others stay div=1.
        wt2 = rank == 0 ? 2.5 : 1.6
        w2 = Tarang.process!(h; iteration=2, sim_time=1.0, wall_time=wt2, timestep=2)
        MPI.Barrier(comm)   # reached only if call 2 did not deadlock
        # Bcast forces every rank to follow rank 0's "write" decision.
        @test w2 == true
    end

    @testset "A rank-local failure cannot publish stale data on append" begin
        domain = PeriodicDomain(8, 8)
        u, v = ScalarField(domain, "u"), ScalarField(domain, "v")
        path = joinpath(outdir, "incomplete")
        vars = Dict("u" => u, "v" => v)
        h = NetCDFFileHandler(path, u.dist, vars)
        inject = Ref(false)
        add_task!(h, u; name="u")
        add_task!(h, v; name="v", postprocess=x -> (inject[] && rank == 1 ? error("injected") : x))
        set!(u, 1)
        @test Tarang.process!(h; iteration=0, sim_time=0.)
        file = current_file(h)
        inject[] = true
        set!(u, 22)
        @test_throws Exception Tarang.process!(h; iteration=1, sim_time=1.)
        close(h)

        resumed = NetCDFFileHandler(path, u.dist, vars; mode="append")
        add_task!(resumed, v; name="v")
        @test_throws Exception Tarang.process!(resumed; iteration=1, sim_time=1.)
        @test Tarang.netcdf_file_info(file).gatts["committed_writes"] == 1
        add_task!(resumed, u; name="u")
        set!(u, 33)
        @test Tarang.process!(resumed; iteration=1, sim_time=1.)
        @test all(==(33), Tarang.group_ncread(file, "vars", "u")[2, :, :])
        close(resumed)

        resized = PeriodicDomain(8, 8; L=(2π, 4π))
        u2 = ScalarField(resized, "u")
        changed = NetCDFFileHandler(path, u2.dist, Dict("u" => u2); mode="append")
        add_task!(changed, u2; name="u")
        add_task!(changed, u2; name="v")
        @test_throws Exception Tarang.process!(changed; iteration=2, sim_time=2.)
        @test Tarang.netcdf_file_info(file).gatts["committed_writes"] == 2
        close(changed)
    end

    # --- #10: complex checkpoint metadata accounts for the [real,imag] split dim ---
    @testset "complex build_layout_metadata keeps start/count" begin
        N = 4
        coords = CartesianCoordinates("x", "y", "z")
        dist = Distributor(coords)
        bx = ComplexFourier(coords["x"]; size=N, bounds=(0.0, 2π))
        by = ComplexFourier(coords["y"]; size=N, bounds=(0.0, 2π))
        bz = ComplexFourier(coords["z"]; size=N, bounds=(0.0, 2π))
        u = ScalarField(dist, "u", (bx, by, bz), ComplexF64)
        ensure_layout!(u, :c)
        h = Tarang.NetCDFFileHandler(joinpath(outdir, "chk10"), dist, Dict{String,Any}();
                                     iter=1, parallel="gather")
        Tarang.add_task!(h, u; name="u", layout="c")
        Tarang.init_mpi!(h)
        task = h.tasks[1]
        _, lstart, lshape = Tarang.get_data_distribution(h, task)
        # Emulate the leading [real,imag] split (size 2) that write_task_data! prepends.
        split_data = zeros(Float64, 2, Tuple(lshape)...)
        meta = Tarang.build_layout_metadata(task, u, split_data)
        @test meta !== nothing                       # was `nothing` pre-fix
        @test meta.count[1] == 2                      # leading complex-split dim
        @test meta.start[1] == 0
        @test Tuple(meta.count[2:end]) == Tuple(lshape)   # spatial slab preserved
        @test Tuple(meta.start[2:end]) == Tuple(Int.(lstart))
    end
end

# The assertion the whole slab design exists for: a checkpoint written on N ranks
# must load on M, and the result must equal what a serial run produces.
#
# Before this, `load_field!` had rank 0 read the entire global array and scatter
# it, so it could not read the per-rank files the output handler writes at all.

using Tarang
using MPI
using PencilArrays
using Test
using Random

MPI.Initialized() || MPI.Init()
const COMM = MPI.COMM_WORLD
const RANK = MPI.Comm_rank(COMM)
const NP = MPI.Comm_size(COMM)

if NP < 2
    RANK == 0 && @warn "MPI checkpoint test needs at least two ranks"
    MPI.Finalize()
    exit(0)
end

const NX = 16
# NY=14 (not 12): PencilArrays splits an axis as `start = N*c ÷ P`, remainder on
# the last ranks. NY=12 at np=4 gives starts=[0,3,6,9] counts=[3,3,3,3] -- a
# perfectly even split that never exercises a remainder in the slab overlap
# arithmetic. NY=14 at np=4 gives starts=[0,3,7,10] counts=[3,4,3,4] -- genuinely
# uneven -- while still being even itself (see `_init_value`'s exactness note
# below) and still splitting evenly at np=2 (7/7), so the np=2 testsets are
# unaffected.
const NY = 14

# sin(x)*cos(y) is wavenumber 1 in both x and y; 0.25cos(2x) is wavenumber 2 in
# x only. NX=16 and NY=14 are both even and comfortably above 2x the highest
# wavenumber used (2), so every term is exactly representable in the Fourier
# basis (no aliasing) at either size -- verified empirically for NY=14 by round-
# tripping :g -> :c -> :g and diffing against the original (see task-5-report.md,
# "Uneven-split coverage"). `dt(u) = kappa*lap(u)` then makes each of these exact
# Fourier modes an exact eigenmode, so the decay it produces is exact too, not
# just spectrally accurate.
_init_value(x, y) = sin(x) * cos(y) + 0.25cos(2x)

function _build(stepper, dt; comm=COMM)
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords; dtype=Float64, architecture=CPU(), comm=comm)
    xb = RealFourier(coords["x"]; size=NX, bounds=(0.0, 2π))
    yb = RealFourier(coords["y"]; size=NY, bounds=(0.0, 2π))
    domain = Domain(dist, (xb, yb))
    u = ScalarField(domain, "u")
    problem = InitialValueProblem([u])
    add_parameters!(problem, kappa=0.02)
    add_equation!(problem, "dt(u) = kappa*lap(u)")
    solver = InitialValueSolver(problem, stepper; dt)

    xs = [2π * (i - 1) / NX for i in 1:NX]
    ys = [2π * (j - 1) / NY for j in 1:NY]
    initial = [_init_value(x, y) for x in xs, y in ys]
    ensure_layout!(u, :g)
    gd = get_grid_data(u)
    if gd isa PencilArrays.PencilArray
        parent(gd) .= initial[PencilArrays.pencil(gd).axes_local...]
    else
        gd .= initial
    end
    ensure_layout!(u, :c)
    return solver, initial
end

# --- 3-D field on a 2-D process mesh: the production geometry ---
#
# Every other assertion in this file is 2-D on a 1-D process mesh.
# `get_local_start`/`get_local_shape` take a DIFFERENT branch for a 2-D process
# mesh (netcdf_output.jl), and this repo's 2026-06-23 audit records that branch
# having been wrong before (column-major vs MPI-Cart row-major coordinates). A
# 3-D field on a 2x2 mesh at np=4 is the case production actually runs.
const NX3, NY3, NZ3 = 8, 8, 6
_init3d(x, y, z) = sin(x) * cos(y) + 0.25cos(2z)

function _build3d(dt; comm=COMM, mesh=nothing)
    coords = CartesianCoordinates("x", "y", "z")
    dist = mesh === nothing ?
        Distributor(coords; dtype=Float64, architecture=CPU(), comm=comm) :
        Distributor(coords; mesh=mesh, dtype=Float64, architecture=CPU(), comm=comm)
    xb = RealFourier(coords["x"]; size=NX3, bounds=(0.0, 2π))
    yb = RealFourier(coords["y"]; size=NY3, bounds=(0.0, 2π))
    zb = RealFourier(coords["z"]; size=NZ3, bounds=(0.0, 2π))
    domain = Domain(dist, (xb, yb, zb))
    u = ScalarField(domain, "u")
    problem = InitialValueProblem([u])
    add_parameters!(problem, kappa=0.02)
    add_equation!(problem, "dt(u) = kappa*lap(u)")
    solver = InitialValueSolver(problem, RK222(); dt)

    xs = [2π * (i - 1) / NX3 for i in 1:NX3]
    ys = [2π * (j - 1) / NY3 for j in 1:NY3]
    zs = [2π * (k - 1) / NZ3 for k in 1:NZ3]
    initial = [_init3d(x, y, z) for x in xs, y in ys, z in zs]
    ensure_layout!(u, :g)
    gd = get_grid_data(u)
    if gd isa PencilArrays.PencilArray
        parent(gd) .= initial[PencilArrays.pencil(gd).axes_local...]
    else
        gd .= initial
    end
    ensure_layout!(u, :c)
    return solver
end

"""Advance a 3-D solver on COMM_SELF and return the full global grid."""
function _serial_reference3d(dt, nsteps)
    solver = _build3d(dt; comm=MPI.COMM_SELF)
    for _ in 1:nsteps
        step!(solver, dt)
    end
    u = solver.state[1]
    ensure_layout!(u, :g)
    return Array(get_grid_data(u))
end

"""Advance a serial solver on COMM_SELF and return the full global grid."""
function _serial_reference(stepper, dt, nsteps)
    solver, _ = _build(stepper, dt; comm=MPI.COMM_SELF)
    for _ in 1:nsteps
        step!(solver, dt)
    end
    u = solver.state[1]
    ensure_layout!(u, :g)
    return Array(get_grid_data(u))
end

"""Max |local slab - reference| over all ranks."""
function _diff_against(field, reference)
    ensure_layout!(field, :g)
    gd = get_grid_data(field)
    local_diff = if gd isa PencilArrays.PencilArray
        maximum(abs.(parent(gd) .- reference[PencilArrays.pencil(gd).axes_local...]))
    else
        maximum(abs.(Array(gd) .- reference))
    end
    return MPI.Allreduce(local_diff, MPI.MAX, COMM)
end

"""Reduce a per-rank boolean to a single value every rank agrees on.

Some assertions below are evaluated independently on every rank with no
collective of their own (a `Bool` comparison like `restored.iteration ==
solver.iteration`, or a `gd isa PencilArrays.PencilArray` type check). If a bug
made that condition true on some ranks and false on others, an un-reduced
`@test` would throw `Test.TestSetException` on only the failing ranks while
the rest moved on to the next testset's collectives -- the exact divergent-
failure hazard `_abort_if_any_rank_failed` exists to prevent in
`field_layout_arithmetic_io.jl`, just here in test code instead of production
code. `MPI.Allreduce` with `MPI.MIN` over a 0/1 flag makes `true` the reduced
result only when EVERY rank saw `true`; one rank seeing `false` drags every
rank's `@test` down together, so a real failure fails (or a real pass passes)
the same testset on every rank at once."""
_agree(ok::Bool) = MPI.Allreduce(ok ? 1 : 0, MPI.MIN, COMM) == 1

# Every rank derives the same path independently — no broadcast of a temp-dir name
# (this repo uses no `MPI.bcast` for objects anywhere). Rank 0 creates it, the rest
# wait on the barrier.
const CHK_ROOT = joinpath(tempdir(), "tarang_ckpt_test_np$(NP)")
if RANK == 0
    isdir(CHK_ROOT) && rm(CHK_ROOT; recursive=true, force=true)
    mkpath(CHK_ROOT)
end
MPI.Barrier(COMM)

# Every testset below can fail independently, and per-rank. If a `@test` fails
# on some ranks and not others, Julia throws `Test.TestSetException` on just
# the failing ranks at the end of that testset. Without a `try`/`finally`
# around all of them, those ranks would exit right there while the surviving
# ranks walked into a later testset's collectives (or the barrier + `rm`
# below) and hung forever on a shared box, AND the temp directory would be
# left behind. Wrapping every testset in one `try` with the cleanup in
# `finally` guarantees the barrier and `rm` always run on every rank that gets
# this far. That alone would still deadlock if a testset could fail on some
# ranks but not others -- which is exactly why every assertion below that has
# no collective of its own is routed through `_agree` first: with that in
# place, a real failure fails the SAME testset on every rank at once, so they
# either all reach this `finally` together or none of them do.
try
    @testset "Checkpoint follows the active transposed pencil (rank=$RANK)" begin
        writer, _ = _build(RK222(), 0.02)
        reader, _ = _build(RK222(), 0.02; comm=MPI.COMM_SELF)
        field = only(writer.state)
        grid_data!(field)
        group_transpose_fields!([field], field.dist, (2,), (1,))
        grid = get_grid_data(field)
        expected = [Float64(100i + j) for i in 1:NX, j in 1:NY]
        ranges = PencilArrays.range_local(grid)
        local_expected = expected[ranges...]
        for I in CartesianIndices(grid)
            grid[I] = local_expected[I]
        end

        path = joinpath(CHK_ROOT, "transposed_state")
        save_state(writer, path)
        load_state!(reader, path)
        @test _agree(get_grid_data(only(reader.state)) == expected)
        fill!(grid, NaN)
        load_state!(writer, path)
        loaded = get_grid_data(field)
        @test _agree(PencilArrays.pencil(loaded) === PencilArrays.pencil(grid))
        @test _agree(all(I -> loaded[I] == local_expected[I], CartesianIndices(loaded)))

        # Exercise a pencil whose memory order differs from its logical axes.
        permuted = PencilArrays.Pencil(PencilArrays.pencil(grid); permute=PencilArrays.Permutation(2, 1))
        permuted_grid = PencilArrays.PencilArray{Float64}(undef, permuted)
        PencilArrays.transpose!(permuted_grid, loaded)
        storage = Tarang.SerialFieldStorage(field.dist.architecture, permuted_grid, get_coeff_data(field))
        permuted_field = ScalarField(field, storage)
        field_path = joinpath(CHK_ROOT, "permuted_field")
        save_field(permuted_field, field_path)
        fill!(permuted_grid, NaN)
        load_field!(permuted_field, field_path)
        @test _agree(get_grid_data(permuted_field) === permuted_grid)
        @test _agree(all(I -> permuted_grid[I] == local_expected[I], CartesianIndices(permuted_grid)))
        serial_field = only(reader.state)
        fill!(get_grid_data(serial_field), NaN)
        load_field!(serial_field, field_path)
        @test _agree(get_grid_data(serial_field) == expected)
        close(field.dist)
        close(serial_field.dist)
    end

    @testset "Distributed Butterworth history resumes on one rank (rank=$RANK)" begin
        writer, _ = _build(RK222(), 0.02)
        reader, _ = _build(RK222(), 0.02; comm=MPI.COMM_SELF)
        source, restored = map((writer, reader)) do solver
            buffer_shape = size(grid_data!(only(solver.state)))
            filter = ButterworthFilter(buffer_shape; α=0.5)
            add_temporal_filter!(solver.problem, :mean, filter, :u)
            filter
        end
        for _ in 1:4
            step!(writer)
        end
        axes_local = PencilArrays.range_local(grid_data!(only(writer.state)))
        buffers = (:h̄, :h̃, :h̄_prev, :h̃_prev)
        @test _agree(all(name -> maximum(abs, getproperty(source, name)) > 0, buffers))

        path = joinpath(CHK_ROOT, "filter_state")
        save_state(writer, path)
        load_state!(reader, path)
        function buffer_error()
            maximum(buffers) do name
                region = view(getproperty(restored, name), axes_local...)
                maximum(abs, region .- getproperty(source, name))
            end
        end
        @test _agree(buffer_error() == 0)
        step!(writer)
        step!(reader)
        @test _agree(buffer_error() < 1e-13)
    end

    @testset "multistep history with a matching or changed decomposition (rank=$RANK)" begin
        path = joinpath(CHK_ROOT, "multistep")
        writer, _ = _build(SBDF2(), 0.02)
        for dt in (0.016, 0.019, 0.024, 0.018)
            step!(writer, dt)
        end
        slab = save_state(writer, path)
        restored, _ = _build(SBDF2(), 0.02)
        load_state!(restored, path)
        @test _agree(restored.timestepper_state.dt_history == writer.timestepper_state.dt_history)
        serial, _ = _build(SBDF2(), 0.02; comm=MPI.COMM_SELF)
        @test_logs (:warn, r"re-seeds") load_state!(serial, path)
        @test _agree(serial.timestepper_state === nothing && serial.iteration == writer.iteration)
        for dt in (0.022, 0.017)
            step!(writer, dt)
            step!(restored, dt)
        end
        @test _agree(parent(grid_data!(only(writer.state))) == parent(grid_data!(only(restored.state))))

        previous = restored.timestepper_state
        clock = (restored.sim_time, restored.iteration, restored.dt)
        RANK == 0 && Tarang.ncputatt(slab, "global", Dict("history_crc32c" => "bad"))
        MPI.Barrier(COMM)
        failed = try
            load_state!(restored, path)
            false
        catch
            true
        end
        @test _agree(failed && restored.timestepper_state === previous &&
                     (restored.sim_time, restored.iteration, restored.dt) == clock)
    end

    @testset "A changed forcing slab reseeds multistep history on every rank" begin
        function forced_model(change)
            dom = PeriodicDomain(8, 8)
            u, f = ScalarField(dom, "u"), ScalarField(dom, "f")
            set!(f, 1.)
            if change && RANK == NP-1
                get_local_data(grid_data!(f))[1] = 2.
            end
            p = InitialValueProblem([u])
            add_parameters!(p; f)
            add_equation!(p, "dt(u) = f")
            return InitialValueSolver(p, CNAB2(); dt=0.1)
        end
        writer = forced_model(false)
        step!(writer)
        path = joinpath(CHK_ROOT, "forcing_history")
        save_state(writer, path)
        same = forced_model(false)
        load_state!(same, path)
        @test _agree(same.timestepper_state !== nothing)
        changed = forced_model(true)
        @test_logs (:warn, r"re-seeds") load_state!(changed, path)
        @test _agree(changed.timestepper_state === nothing)
    end

    @testset "Restart a checkpoint series across rank counts (rank=$RANK)" begin
        stem = joinpath(CHK_ROOT, "series")
        if RANK == 0
            serial, _ = _build(RK222(), 0.02; comm=MPI.COMM_SELF)
            step!(serial)
            save_state(serial, "$(stem)_iteration1")
        end
        MPI.Barrier(COMM)
        distributed, _ = _build(RK222(), 0.02)
        restart!(distributed, stem)
        @test _agree(distributed.iteration == 1)
        add_checkpointer!(distributed, Checkpointer(stem; interval=2, overwrite=false))
        step!(distributed)
        serial, _ = _build(RK222(), 0.02; comm=MPI.COMM_SELF)
        restart!(serial, stem)
        reference = _serial_reference(RK222(), 0.02, 2)
        @test _agree(serial.iteration == 2 && maximum(abs, grid_data!(only(serial.state)) .- reference) < 1e-13)
        restart!(distributed, stem; iteration=1)
        @test _agree(distributed.iteration == 1)
        empty_series_failed = try
            restart!(distributed, stem * "_missing")
            false
        catch
            true
        end
        @test _agree(empty_series_failed && distributed.iteration == 1)
    end

    @testset "Scheduled MPI checkpoints replace the same rank files (rank=$RANK)" begin
        dir = joinpath(CHK_ROOT, "rolling")
        stem = joinpath(dir, "flow")
        files = Set("flow_p$(rank).nc" for rank in 0:NP-1)
        writer, _ = _build(RK222(), 0.02)
        serial, _ = _build(RK222(), 0.02; comm=MPI.COMM_SELF)
        add_checkpointer!(writer, Checkpointer(stem; interval=2))

        for iteration in (2, 5)
            run!(writer; stop_iteration=iteration, checkpoint_at_end=true, progress=false)
            @test _agree(isdir(stem) && readdir(dir) == ["flow"] && Set(readdir(stem)) == files)
            load_state!(serial, stem)
            reference = _serial_reference(RK222(), 0.02, iteration)
            @test _agree(serial.iteration == iteration && serial.sim_time == writer.sim_time)
            @test _agree(maximum(abs, grid_data!(only(serial.state)) .- reference) < 1e-13)
        end

        resumed, _ = _build(RK222(), 0.02)
        add_checkpointer!(resumed, Checkpointer(stem; interval=2))
        iterations = Int[]
        run!(resumed; pickup=true, stop_iteration=6, progress=false,
             callbacks=[(1, s -> push!(iterations, s.iteration))])
        @test _agree(iterations == [6])
        @test _diff_against(only(resumed.state), _serial_reference(RK222(), 0.02, 6)) < 1e-13
    end

    @testset "A failed write on one rank preserves every published slab (rank=$RANK)" begin
        solver, _ = _build(RK222(), 0.02)
        step!(solver)
        path = joinpath(CHK_ROOT, "preserved")
        slab = save_state(solver, path)
        original = read(slab)
        expected = copy(parent(grid_data!(only(solver.state))))
        clock = (solver.sim_time, solver.iteration, solver.dt)
        step!(solver)
        field = only(solver.state)
        saved_name = field.name
        if RANK == NP - 1
            field.name = "invalid/netcdf/name"
        end
        failed = try
            save_state(solver, path)
            false
        catch
            true
        finally
            field.name = saved_name
        end
        @test _agree(failed)
        @test _agree(isfile(slab) && read(slab) == original)
        # A failed serial overwrite must also leave the distributed generation
        # available, including the high-rank slabs a serial writer would retire.
        serial_failed = true
        if RANK == 0
            serial, _ = _build(RK222(), 0.02; comm=MPI.COMM_SELF)
            only(serial.state).name = "invalid/netcdf/name"
            serial_failed = try
                save_state(serial, path)
                false
            catch
                true
            end
        end
        @test _agree(serial_failed)
        @test _agree(isfile(slab) && read(slab) == original)
        load_state!(solver, path)
        @test _agree((solver.sim_time, solver.iteration, solver.dt) == clock)
        @test _agree(parent(grid_data!(field)) == expected)
    end

    @testset "republished rank slabs coexist with ancillary NetCDF files (rank=$RANK)" begin
        solver, _ = _build(RK222(), 0.02)
        path = joinpath(CHK_ROOT, "kept")
        save_state(solver, path)
        auxiliary = joinpath(path, "diagnostics.nc")
        alias = joinpath(path, "kept_p99.nc")
        if RANK == 0
            write(auxiliary, "unrelated measurements")
            symlink("diagnostics.nc", alias)
        end
        MPI.Barrier(COMM)
        step!(solver)
        slab = save_state(solver, path)
        expected = copy(parent(grid_data!(only(solver.state))))
        clock = (solver.sim_time, solver.iteration)
        step!(solver)
        load_state!(solver, path)
        @test _agree(isfile(slab) && length(Tarang.open_slab_source(path).files) == NP)
        @test _agree(parent(grid_data!(only(solver.state))) == expected)
        @test _agree((solver.sim_time, solver.iteration) == clock)
        @test _agree(islink(alias) && read(alias, String) == "unrelated measurements")
    end

    @testset "rank-local checkpoint failure leaves all solver fields intact (rank=$RANK)" begin
        source, _ = _build(RK222(), 0.02)
        field = source.state[1]
        path = joinpath(CHK_ROOT, "missing_later_slab")
        written = save_state(source, path)
        if RANK != NP - 1
            global_shape, local_shape, local_start = Tarang._field_slab_geometry(field)
            Tarang.write_local_slab(written, "v", fill(9.0, local_shape...), local_start, global_shape)
        end
        MPI.Barrier(COMM)

        u = ScalarField(field.domain, "u")
        v = ScalarField(field.domain, "v")
        fill!(parent(get_grid_data(u)), 2.0)
        fill!(parent(get_grid_data(v)), 3.0)
        problem = InitialValueProblem([u, v])
        add_equation!(problem, "dt(u) + u = 0")
        add_equation!(problem, "dt(v) + v = 0")
        target = InitialValueSolver(problem, RK222(); dt=0.25)
        step!(target)
        before = map(target.state) do f
            ensure_layout!(f, :c)
            copy(parent(get_coeff_data(f)))
        end
        history = target.timestepper_state
        clock = (target.sim_time, target.iteration, target.dt)

        failed = try
            load_state!(target, path)
            false
        catch err
            err isa ErrorException
        end
        @test _agree(failed)
        @test _agree((target.sim_time, target.iteration, target.dt) == clock)
        @test _agree(target.timestepper_state === history)
        @test _agree(all(f -> f.current_layout === :c, target.state))
        @test _agree(parent.(get_coeff_data.(target.state)) == before)
    end

    @testset "stochastic checkpoint preserves the next draw across rank counts (rank=$RANK)" begin
        function forced_build(; comm=COMM, seed=42)
            solver, _ = _build(RK222(), 0.02; comm)
            forcing = StochasticForcing(field_size=(NX, NY), dt=0.02,
                k_forcing=2.0, dk_forcing=1.0, rng=MersenneTwister(seed))
            add_stochastic_forcing!(solver.problem, :u, forcing)
            return solver, forcing
        end
        source, forcing = forced_build()
        for _ in 1:2
            step!(source, 0.02)
        end
        path = joinpath(CHK_ROOT, "stochastic")
        written = save_state(source, path)
        target, restored = forced_build(; seed=999)
        load_state!(target, path)
        @test _agree(restored.cached_forcing == forcing.cached_forcing)
        step!(source, 0.02)
        step!(target, 0.02)
        @test _agree(restored.cached_forcing == forcing.cached_forcing)
        @test _agree(isapprox(parent(grid_data!(target.state[1])), parent(grid_data!(source.state[1]))))
        serial_ok = true
        if RANK == 0
            try
                serial, serial_forcing = forced_build(; comm=MPI.COMM_SELF, seed=777)
                load_state!(serial, path)
                step!(serial, 0.02)
                serial_ok = serial_forcing.cached_forcing == forcing.cached_forcing
            catch
                serial_ok = false
            end
        end
        @test _agree(serial_ok)

        # A rank with a different random stream cannot be silently accepted.
        if RANK == 1
            bytes = Tarang.ncread(written, Tarang._STOCHASTIC_CHECKPOINT_VAR)
            bytes[end] = xor(bytes[end], Int8(1))
            Tarang.ncwrite(bytes, written, Tarang._STOCHASTIC_CHECKPOINT_VAR)
        end
        MPI.Barrier(COMM)
        before = copy(parent(grid_data!(target.state[1])))
        failed = try
            load_state!(target, path)
            false
        catch
            true
        end
        @test _agree(failed)
        @test _agree(parent(grid_data!(target.state[1])) == before)
    end

    @testset "checkpoint metadata failures stop every rank before restoring fields (rank=$RANK)" begin
        path = joinpath(CHK_ROOT, "metadata")
        donor, _ = _build(RK222(), 0.02)
        step!(donor, 0.02)
        written = save_state(donor, path)
        MPI.Barrier(COMM)

        # A complete stale slab is geometrically valid but belongs to another time.
        if RANK == 1
            Tarang.ncputatt(written, "global", Dict("sim_time" => 9.0))
        end
        MPI.Barrier(COMM)
        restored, _ = _build(RK222(), 0.02)
        original = copy(parent(get_coeff_data(restored.state[1])))
        rejected = try
            load_state!(restored, path)
            false
        catch err
            err isa ErrorException
        end
        @test _agree(rejected)
        @test _agree(restored.sim_time == 0.0 && restored.iteration == 0)
        @test _agree(restored.state[1].current_layout == :c &&
                     parent(get_coeff_data(restored.state[1])) == original)

        # Model a filesystem/read failure visible to only one rank. The others
        # must finish the metadata collective before entering load_field!'s
        # transposes; an outer guard around both phases would hang here.
        save_state(donor, path)
        MPI.Barrier(COMM)
        local_path = RANK == 1 ? joinpath(CHK_ROOT, "absent_metadata") : path
        rejected = try
            load_state!(restored, local_path)
            false
        catch err
            err isa ErrorException
        end
        @test _agree(rejected)
        @test _agree(restored.state[1].current_layout == :c &&
                     parent(get_coeff_data(restored.state[1])) == original)

        load_state!(restored, path)
        @test _agree(restored.sim_time == donor.sim_time && restored.iteration == donor.iteration)
    end

    @testset "Distributed checkpoint round-trips at the same rank count (rank=$RANK)" begin
        path = joinpath(CHK_ROOT, "same")
        solver, _ = _build(RK222(), 0.02)
        for _ in 1:10
            step!(solver, 0.02)
        end
        @test _agree(solver.state[1].name == "u")
        save_state(solver, path)
        MPI.Barrier(COMM)

        reference = _serial_reference(RK222(), 0.02, 10)

        restored, _ = _build(RK222(), 0.02)
        load_state!(restored, path)
        @test _diff_against(restored.state[1], reference) < 1e-13
        @test _agree(restored.iteration == solver.iteration)
        @test _agree(restored.sim_time ≈ solver.sim_time)
    end

    @testset "A checkpoint written on $NP ranks loads on one (rank=$RANK)" begin
        # Every rank independently reads the WHOLE global field into a COMM_SELF
        # solver. That is the "restart on fewer ranks" case, and each rank checking it
        # separately makes the assertion independent of which rank holds what.
        path = joinpath(CHK_ROOT, "same")
        reference = _serial_reference(RK222(), 0.02, 10)

        serial_solver, _ = _build(RK222(), 0.02; comm=MPI.COMM_SELF)
        load_state!(serial_solver, path)
        u = serial_solver.state[1]
        ensure_layout!(u, :g)
        @test maximum(abs.(Array(get_grid_data(u)) .- reference)) < 1e-13
        # The equation is time-autonomous, so a clock-restoration bug that only
        # shows up at a different rank count would not perturb these field
        # values at all -- only checking iteration/sim_time here would catch
        # it. The checkpoint at `path` is the one the testset above wrote
        # after 10 steps at dt=0.02 (each `@testset` body is its own scope, so
        # that testset's `solver` isn't reachable here; 10 and 0.02 are the
        # same two literals already reused for `reference` just above).
        @test _agree(serial_solver.iteration == 10)
        @test _agree(serial_solver.sim_time ≈ 10 * 0.02)
    end

    @testset "A serial checkpoint loads on $NP ranks (rank=$RANK)" begin
        # The reverse direction: one writer, many readers.
        path = joinpath(CHK_ROOT, "from_serial")
        if RANK == 0
            writer, _ = _build(RK222(), 0.02; comm=MPI.COMM_SELF)
            for _ in 1:10
                step!(writer, 0.02)
            end
            save_state(writer, path)
        end
        MPI.Barrier(COMM)

        reference = _serial_reference(RK222(), 0.02, 10)
        restored, _ = _build(RK222(), 0.02)
        load_state!(restored, path)
        @test _diff_against(restored.state[1], reference) < 1e-13
    end

    @testset "Restart continues the trajectory (rank=$RANK)" begin
        path = joinpath(CHK_ROOT, "resume")
        reference = _serial_reference(RK222(), 0.02, 20)

        first_half, _ = _build(RK222(), 0.02)
        for _ in 1:10
            step!(first_half, 0.02)
        end
        save_state(first_half, path)
        MPI.Barrier(COMM)

        second_half, _ = _build(RK222(), 0.02)
        load_state!(second_half, path)
        for _ in 1:10
            step!(second_half, 0.02)
        end
        @test _diff_against(second_half.state[1], reference) < 1e-12
    end

    @testset "A missing checkpoint fails on every rank, not just one (rank=$RANK)" begin
        # A one-rank throw with the others still in the collective is a deadlock.
        restored, _ = _build(RK222(), 0.02)
        @test_throws Exception load_state!(restored, joinpath(CHK_ROOT, "absent"))
    end

    @testset "np=4 decomposes the Y axis unevenly, not just evenly (rank=$RANK)" begin
        # This is the assertion that stops a future grid-size edit from silently
        # reverting the coverage NY=14 exists for. Trusting the `start = N*c ÷ P`
        # arithmetic on paper isn't enough -- this asks PencilArrays directly, at
        # runtime, what each rank's Y-axis slab actually looks like.
        #
        # At np=4, NX=16/NY=14 must give counts=[3,4,3,4] (not all equal): a genuine
        # remainder split. At np=2, NY=14 splits 7/7 -- evenly -- so the "not all
        # equal" check only applies at np=4; asserting it unconditionally would make
        # this testset fail at np=2 for a reason that has nothing to do with the
        # coverage gap it exists to guard.
        solver, _ = _build(RK222(), 0.02)
        u = solver.state[1]
        ensure_layout!(u, :g)
        gd = get_grid_data(u)
        @test _agree(gd isa PencilArrays.PencilArray)
        y_range = PencilArrays.pencil(gd).axes_local[2]
        local_y_count = length(y_range)
        @test _agree(size(parent(gd), 2) == local_y_count)
        println("rank=$RANK np=$NP local Y-axis range=$y_range count=$local_y_count")
        all_y_counts = MPI.Allgather(local_y_count, COMM)
        if NP == 4
            @test !all(==(all_y_counts[1]), all_y_counts)
        end
    end

    @testset "re-checkpointing at a LOWER rank count leaves no stale slabs (rank=$RANK)" begin
        # `_slab_output_path!` creates the directory but each rank only ever
        # removed its OWN file, so a np=4 checkpoint followed by a np=2
        # checkpoint to the same path rewrote p0/p1 and left p2/p3 behind. The
        # directory is then self-overlapping and the restart throws "has
        # overlapping slabs" -- loud, but hours later, having silently ruined
        # the checkpoint at write time. Restarting at a different rank count is
        # this feature's headline capability, so checkpoint-restart-checkpoint
        # at a smaller np is a first-week user action.
        if NP == 4
            path = joinpath(CHK_ROOT, "downshift")
            big, _ = _build(RK222(), 0.02)
            for _ in 1:10
                step!(big, 0.02)
            end
            save_state(big, path)
            MPI.Barrier(COMM)
            @test _agree(length(filter(f -> endswith(f, ".nc"), readdir(path))) == 4)

            # Second write from a 2-rank sub-communicator, to the SAME path,
            # holding DIFFERENT data (20 steps, not 10) so a stale p2/p3 that
            # somehow avoided the overlap error would still be caught by value.
            sub = MPI.Comm_split(COMM, RANK < 2 ? 0 : 1, RANK)
            if RANK < 2
                small, _ = _build(RK222(), 0.02; comm=sub)
                for _ in 1:20
                    step!(small, 0.02)
                end
                save_state(small, path)
            end
            MPI.Barrier(COMM)
            @test _agree(length(filter(f -> endswith(f, ".nc"), readdir(path))) == 2)

            reference = _serial_reference(RK222(), 0.02, 20)
            restored, _ = _build(RK222(), 0.02)
            load_state!(restored, path)
            @test _diff_against(restored.state[1], reference) < 1e-13
            @test _agree(restored.iteration == 20)
        else
            @test NP == 2   # placeholder so the testset is non-empty at np=2
        end
    end

    @testset "a 3-D checkpoint on a 2-D process mesh restores on ONE rank (rank=$RANK)" begin
        if NP == 4
            path = joinpath(CHK_ROOT, "mesh2d")
            solver = _build3d(0.02; mesh=(2, 2))
            u = solver.state[1]
            ensure_layout!(u, :g)
            gd = get_grid_data(u)
            @test _agree(gd isa PencilArrays.PencilArray)

            # The writer and the reader BOTH derive their hyperslab from these
            # two helpers, so a wrong offset would be applied consistently and
            # an N->N round trip could not see it. Check them against what
            # PencilArrays actually allocated, on the 2-D-mesh branch.
            axes = PencilArrays.pencil(gd).axes_local
            di = Tarang.get_operator_domain(u)
            helper_start = collect(Int, Tarang.get_local_start(:g, di, u.scales, u.dist.rank))
            helper_shape = collect(Int, Tarang.get_local_shape(:g, di, u.scales, u.dist.rank))
            println("rank=$RANK 3D mesh=(2,2) axes_local=$axes start=$helper_start shape=$helper_shape")
            @test _agree(helper_start == [first(r) - 1 for r in axes])
            @test _agree(helper_shape == [length(r) for r in axes])
            # Both mesh dimensions must genuinely be >1, or this is a 1-D mesh
            # in disguise and tests nothing the testsets above do not.
            @test _agree(length(axes[2]) < NY3 && length(axes[3]) < NZ3)

            for _ in 1:5
                step!(solver, 0.02)
            end
            save_state(solver, path)
            MPI.Barrier(COMM)

            # N -> 1 is the direction that can detect this class. An N -> N
            # round trip re-applies the same offset on read and on write, so a
            # consistently wrong offset cancels and the values match anyway;
            # only a comparison against a serial reference exposes it.
            reference = _serial_reference3d(0.02, 5)
            serial_solver = _build3d(0.02; comm=MPI.COMM_SELF)
            load_state!(serial_solver, path)
            su = serial_solver.state[1]
            ensure_layout!(su, :g)
            @test maximum(abs.(Array(get_grid_data(su)) .- reference)) < 1e-13
            @test _agree(serial_solver.iteration == 5)
            # Oracle sanity: the reference must carry real signal, so an
            # all-zero read cannot pass the comparison above.
            @test maximum(abs, reference) > 0.5
        else
            @test NP == 2
        end
    end

    @testset "relative pickup paths use the root rank's directory" begin
        cd(mkdir(joinpath(CHK_ROOT, "working_$RANK"))) do
            local_writer, _ = _build(RK222(), 0.02; comm=MPI.COMM_SELF)
            for _ in 1:(RANK + 1)
                step!(local_writer)
            end
            save_state(local_writer, "rolling")
            MPI.Barrier(COMM)
            reader, _ = _build(RK222(), 0.02)
            load_state!(reader, "rolling")
            @test _agree(reader.iteration == 1)
            reference = _serial_reference(RK222(), 0.02, 1)
            @test _diff_against(reader.state[1], reference) < 1e-13
            u = first(reader.state)
            save_field(u, "combined", "first")
            fill!(grid_data!(u), 7.0)
            save_field(u, "combined", "second")
            load_field!(u, "combined", "first")
            @test _diff_against(u, reference) < 1e-13
        end
    end

    @testset "one failed additive field replacement preserves every rank file" begin
        solver, _ = _build(RK222(), 0.02)
        u = first(solver.state)
        stem = joinpath(CHK_ROOT, "field_write")
        # A previously published serial field cannot be silently discarded
        # when adding a different variable on more ranks.
        if RANK == 0
            Tarang.write_local_slab(stem * ".nc", "u", ones(4), [0], [4])
        end
        MPI.Barrier(COMM)
        serial = read(stem * ".nc")
        @test_throws Exception save_field(u, stem, "another")
        @test read(stem * ".nc") == serial
        file = save_field(u, stem, "u")
        if RANK == 0
            # An existing second dataset makes replacement fail on rank zero only.
            Tarang._nc_put(file, "extra", [17.0])
        end
        MPI.Barrier(COMM)
        original = read(file)
        fill!(grid_data!(u), 8.0)
        @test_throws Exception save_field(u, stem, "u")
        @test read(file) == original
    end

    @testset "a real NetCDFFileHandler output directory reads back under MPI (rank=$RANK)" begin
        # The slab layer's docstring claims the three-attribute rule is what
        # lets a handler directory be opened directly, and the design spec
        # lists this as a test row. Nothing tested it, and it did not work: the
        # handler writes a leading unlimited `sim_time` dimension that the
        # start/count attributes do not describe. This pins the attribute
        # contract against the LIVE writer, under decomposition.
        solver, initial = _build(RK222(), 0.02)
        u = solver.state[1]
        ensure_layout!(u, :g)

        handler = Tarang.NetCDFFileHandler(joinpath(CHK_ROOT, "handler"), u.dist,
                                           Dict{String,Any}(); iter=1, parallel="gather")
        Tarang.add_task!(handler, u; name="u", layout="g")
        Tarang.process!(handler; iteration=0, sim_time=0.0, wall_time=0.0, timestep=0.02)
        MPI.Barrier(COMM)

        setdir = joinpath(CHK_ROOT, "handler_s1")
        @test _agree(isdir(setdir))

        reader, _ = _build(RK222(), 0.02)
        load_field!(reader.state[1], setdir, "u")
        @test _diff_against(reader.state[1], initial) < 1e-13
    end
finally
    MPI.Barrier(COMM)
    RANK == 0 && rm(CHK_ROOT; recursive=true, force=true)
end
MPI.Finalized() || MPI.Finalize()

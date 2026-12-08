# Serial tests for field I/O and solver checkpoint/restart.
#
# Both `save_field` and `load_field!` were exported, untested, and broken:
# `save_field` called `ncwrite` with no preceding `nccreate` and threw on every
# call; `load_field!` called `rethrow` outside a catch block, which Julia rejects,
# destroying the NetCDF error it meant to surface.

using Test
using Tarang
using InteractiveUtils: subtypes

@testset "save_field / load_field! round-trip" begin
    dir = mktempdir()
    path = joinpath(dir, "field.nc")

    domain = PeriodicDomain(16)
    u = ScalarField(domain, "u")
    set!(u, (x,) -> sin(x) + 0.5cos(3x))
    ensure_layout!(u, :g)
    original = copy(get_grid_data(u))

    written = save_field(u, path, "u")
    @test isfile(written)

    v = ScalarField(domain, "v")
    load_field!(v, written, "u")
    ensure_layout!(v, :g)
    @test get_grid_data(v) == original
end

@testset "save_field accepts a path without the .nc suffix" begin
    dir = mktempdir()
    domain = PeriodicDomain(8)
    u = ScalarField(domain, "u")
    set!(u, (x,) -> cos(x))
    written = save_field(u, joinpath(dir, "nosuffix"), "u")
    @test endswith(written, ".nc")
    @test isfile(written)
end

@testset "load_field! surfaces the real error, not a rethrow failure" begin
    dir = mktempdir()
    domain = PeriodicDomain(8)
    v = ScalarField(domain, "v")
    err = try
        load_field!(v, joinpath(dir, "absent.nc"), "u")
        nothing
    catch e
        e
    end
    @test err !== nothing
    msg = sprint(showerror, err)
    @test !occursin("rethrow", msg)
    @test occursin("absent", msg) || occursin("no NetCDF files", msg)
end

@testset "load_field! rejects a shape mismatch instead of loading garbage" begin
    dir = mktempdir()
    path = joinpath(dir, "small.nc")
    small = ScalarField(PeriodicDomain(8), "u")
    set!(small, (x,) -> sin(x))
    save_field(small, path, "u")

    big = ScalarField(PeriodicDomain(16), "u")
    @test_throws ErrorException load_field!(big, path, "u")
end

# --- Fix round: save_field must not destroy previously-written variables ---
#
# `save_field` used to run `isfile(target) && rm(target)` on every call, which
# contradicts write_local_slab's own "additive" contract (see its docstring in
# src/tools/netcdf_slab_io.jl). This is not hypothetical: save_field_netcdf in
# src/extras/plot_tools.jl loops over a VectorField's components calling
# `save_field(component, filename, "component_$i")` with the SAME filename
# every iteration. Before this fix, iteration 2 deleted iteration 1's data, so
# only the last component survived even though save_field_netcdf logged
# success.

@testset "save_field appends: three components share one file (plot_tools pattern)" begin
    dir = mktempdir()
    path = joinpath(dir, "vector.nc")
    domain = PeriodicDomain(8)

    # Visibly different content per component so a mix-up cannot pass.
    generators = [(x,) -> sin(x), (x,) -> 2 + cos(x), (x,) -> x^2]
    originals = Vector{Any}(undef, 3)

    for i in 1:3
        comp = ScalarField(domain, "component_$i")
        set!(comp, generators[i])
        ensure_layout!(comp, :g)
        originals[i] = copy(get_grid_data(comp))
        written = save_field(comp, path, "component_$i")
        @test isfile(written)
    end

    @test originals[1] != originals[2]
    @test originals[2] != originals[3]
    @test originals[1] != originals[3]

    for i in 1:3
        loaded = ScalarField(domain, "loaded_$i")
        load_field!(loaded, path, "component_$i")
        ensure_layout!(loaded, :g)
        @test get_grid_data(loaded) == originals[i]
    end
end

@testset "save_field overwrites the same variable when it is the only one in the file" begin
    dir = mktempdir()
    path = joinpath(dir, "overwrite.nc")
    domain = PeriodicDomain(8)

    u1 = ScalarField(domain, "u")
    set!(u1, (x,) -> sin(x))
    ensure_layout!(u1, :g)
    save_field(u1, path, "u")

    u2 = ScalarField(domain, "u")
    set!(u2, (x,) -> cos(x) + 5)
    ensure_layout!(u2, :g)
    second = copy(get_grid_data(u2))

    written = save_field(u2, path, "u")
    @test isfile(written)

    v = ScalarField(domain, "v")
    load_field!(v, written, "u")
    ensure_layout!(v, :g)
    @test get_grid_data(v) == second
end

@testset "save_field refuses to silently discard other variables when re-saving one" begin
    dir = mktempdir()
    path = joinpath(dir, "mixed.nc")
    domain = PeriodicDomain(8)

    a = ScalarField(domain, "a")
    set!(a, (x,) -> sin(x))
    ensure_layout!(a, :g)
    save_field(a, path, "component_1")

    b = ScalarField(domain, "b")
    set!(b, (x,) -> cos(x))
    ensure_layout!(b, :g)
    save_field(b, path, "component_2")

    # Re-saving component_1 would need to delete the file, which would also
    # destroy component_2 -- must throw, not silently discard component_2.
    c = ScalarField(domain, "c")
    set!(c, (x,) -> x)
    ensure_layout!(c, :g)
    err = try
        save_field(c, path, "component_1")
        nothing
    catch e
        e
    end
    @test err !== nothing
    msg = sprint(showerror, err)
    @test occursin("component_1", msg)
    @test occursin("component_2", msg)

    # component_2's data must still be intact on disk, untouched.
    loaded2 = ScalarField(domain, "loaded2")
    load_field!(loaded2, path, "component_2")
    ensure_layout!(loaded2, :g)
    ensure_layout!(b, :g)
    @test get_grid_data(loaded2) == get_grid_data(b)
end

# --- Fix round: _slab_output_path! must not deadlock other ranks ---
#
# Under MPI, if rank 0's mkpath throws, it must not leave every other rank
# blocked in MPI.Barrier forever. That path needs >1 rank to exercise (owned
# by Task 5's MPI rank-count matrix); this serial test guards the path that
# IS reachable here -- resolving a path whose parent directory already
# exists, which must keep working unchanged and without requiring MPI.

@testset "save_field resolves the correct serial path when its parent directory already exists" begin
    dir = mktempdir()
    @test isdir(dir)  # the parent directory already exists before save_field runs
    path = joinpath(dir, "already_there.nc")

    domain = PeriodicDomain(8)
    u = ScalarField(domain, "u")
    set!(u, (x,) -> sin(2x))
    ensure_layout!(u, :g)

    written = save_field(u, path, "u")
    @test written == path
    @test isfile(written)
end

function _decay_solver(stepper; dt=0.02)
    domain = PeriodicDomain(16)
    u = ScalarField(domain, "u")
    set!(u, (x,) -> sin(x) + 0.25cos(2x))
    problem = InitialValueProblem([u])
    add_equation!(problem, "dt(u) = -u")
    return InitialValueSolver(problem, stepper; dt)
end

@testset "Restart from a selected checkpoint generation" begin
    mktempdir() do dir
        stem = joinpath(dir, "flow.v1")
        writer = _decay_solver(RK222())
        reader = _decay_solver(RK222())
        @test_throws ArgumentError restart!(reader, stem)
        for i in 1:10
            step!(writer)
            i in (2, 10) && save_state(writer, "$(stem)_iteration$i")
        end
        # These entries do not belong to the published series.
        mkdir("$(stem)_iteration11.tarang-publish")
        touch("$(stem)_iteration20.nc.partial")
        touch("$(stem)_iteration0100.nc")
        touch("$(stem)_other_iteration100.nc")

        @test restart!(reader, stem * ".nc") === reader
        @test (reader.iteration, reader.sim_time, reader.dt) ==
              (writer.iteration, writer.sim_time, writer.dt)
        @test grid_data!(only(reader.state)) == grid_data!(only(writer.state))
        lockdir = mkdir("$(stem)_iteration10.tarang-publish")
        previous = joinpath(lockdir, "previous.nc")
        mv("$(stem)_iteration10.nc", previous)
        restart!(reader, stem)
        @test reader.iteration == 10
        mv(previous, "$(stem)_iteration10.nc")
        restart!(reader, stem; iteration=2)
        @test reader.iteration == 2
        old_data = copy(grid_data!(only(reader.state)))
        old_clock = (reader.iteration, reader.sim_time, reader.dt)
        @test_throws ArgumentError restart!(reader, stem; iteration=-1)
        @test_throws ArgumentError restart!(reader, stem; iteration=true)
        @test_throws Exception restart!(reader, stem; iteration=9)

        latest_file = "$(stem)_iteration10.nc"
        for (key, value, original) in (("dt", NaN, writer.dt), ("dt", 0.0, writer.dt),
                                       ("sim_time", Inf, writer.sim_time), ("iteration", -1, 10))
            Tarang.ncputatt(latest_file, "global", Dict(key => value))
            @test_throws ErrorException restart!(reader, stem)
            @test (reader.iteration, reader.sim_time, reader.dt) == old_clock
            @test grid_data!(only(reader.state)) == old_data
            Tarang.ncputatt(latest_file, "global", Dict(key => original))
        end

        cp("$(stem)_iteration10.nc", "$(stem)_iteration11.nc")
        @test_throws ErrorException restart!(reader, stem)
        write("$(stem)_iteration11.nc", "corrupt")
        @test_throws Exception restart!(reader, stem)
        @test (reader.iteration, reader.sim_time, reader.dt) == old_clock
        @test grid_data!(only(reader.state)) == old_data
        restart!(reader, stem; iteration=10)
        @test reader.iteration == 10
    end
end

@testset "checkpointers write only completed scheduled iterations" begin
    mktempdir() do dir
        solver = _decay_solver(RK222())
        reference = _decay_solver(RK222())
        base = joinpath(dir, "decay")
        writer = Checkpointer(base * ".nc"; interval=2)
        @test_throws ArgumentError Checkpointer(base; interval=0)
        @test_throws ArgumentError Checkpointer(".nc")
        @test add_checkpointer!(solver, writer) === writer
        add_checkpointer!(solver, writer)
        @test length(solver.checkpointers) == 1
        add_checkpointer!(solver, Checkpointer(joinpath(dir, "more"); interval=3, overwrite=false))

        @test_throws ArgumentError step!(solver, 0.0)
        @test isempty(readdir(dir))
        step!(solver)
        @test isempty(readdir(dir))
        step!(solver)
        checkpoint = base * ".nc"
        @test readdir(dir) == [basename(checkpoint)]
        restored = _decay_solver(RK222())
        load_state!(restored, checkpoint)
        @test (restored.iteration, restored.sim_time, restored.dt) ==
              (solver.iteration, solver.sim_time, solver.dt)
        @test grid_data!(only(restored.state)) ≈ grid_data!(only(solver.state))

        run!(solver; stop_iteration=4, progress=false)
        for _ in 1:4
            step!(reference)
        end
        @test grid_data!(only(solver.state)) ≈ grid_data!(only(reference.state))
        @test readdir(dir) == ["decay.nc", "more_iteration3.nc"]
        load_state!(restored, checkpoint)
        @test restored.iteration == 4
        @test grid_data!(only(restored.state)) ≈ grid_data!(only(reference.state))
    end
end

@testset "rolling saves reuse coefficient staging across distinct fields" begin
    mktempdir() do dir
        domain = PeriodicDomain(32)
        u, v = ScalarField(domain, "u"), ScalarField(domain, "v")
        prob = InitialValueProblem([u, v])
        add_equation!(prob, "dt(u) = 0")
        add_equation!(prob, "dt(v) = 0")
        solver = InitialValueSolver(prob, RK222(); dt=0.01)
        previous_work = nothing
        for amplitude in (1.0, 3.0)
            set!(u, x -> amplitude * sin(x))
            set!(v, x -> -2amplitude * cos(2x))
            expected = map(f -> copy(grid_data!(f)), (u, v))
            coeffs = map(f -> copy(coeff_data!(f)), (u, v))
            path = save_state(solver, joinpath(dir, "rolling"))
            for (i, f) in enumerate((u, v))
                @test f.current_layout === :c
                @test get_coeff_data(f) == coeffs[i]
                @test Tarang.ncread(path, f.name) ≈ expected[i]
            end
            work = solver.checkpoint_workspace.field
            @test work !== u && work !== v
            isnothing(previous_work) || @test work === previous_work
            previous_work = work
        end
        @test readdir(dir) == ["rolling.nc"]
    end
end

@testset "Failed replacement preserves the last complete checkpoint" begin
    mktempdir() do dir
        # The non-ASCII stem exercises character-safe suffix handling. On Windows the
        # NetCDF C library opens files through the ANSI code page, so the staged
        # file would not carry the UTF-8 name the rename expects; use ASCII there.
        stem = Sys.iswindows() ? "recovery_a" : "recovery_α"
        path = joinpath(dir, stem)
        source = _decay_solver(RK222())
        step!(source)
        written = save_state(source, path)
        saved = read(written)

        u = ScalarField(PeriodicDomain(8; dtype=ComplexF64), "u")
        problem = InitialValueProblem([u])
        add_equation!(problem, "dt(u) = 0")
        failing = InitialValueSolver(problem, RK111(); dt=0.1)
        add_checkpointer!(failing, Checkpointer(path))
        @test_throws Exception run!(failing; stop_iteration=0, checkpoint_at_end=true, progress=false)
        @test readdir(dir) == [stem * ".nc"]
        @test read(written) == saved
        restored = _decay_solver(RK222())
        load_state!(restored, written)
        @test (restored.sim_time, restored.iteration) == (source.sim_time, source.iteration)
        @test grid_data!(only(restored.state)) == grid_data!(only(source.state))
    end
end

@testset "Interrupted publication and a rolling read overlapping replacement" begin
    mktempdir() do dir
        stem = joinpath(dir, "rolling")
        writer = _decay_solver(RK222())
        saved = save_state(writer, stem)
        journal = mkdir(stem * ".tarang-publish")
        mv(saved, joinpath(journal, "previous.nc"))
        step!(writer)
        save_state(writer, stem)
        @test readdir(dir) == ["rolling.nc"]
        # A job can also be killed while it is still writing the staged slabs.
        partial = mkpath(joinpath(stem * ".tarang-publish", "writing"))
        write(joinpath(partial, "partial.nc"), "unfinished")
        save_state(writer, stem)
        @test readdir(dir) == ["rolling.nc"]
        attempts = Ref(0)
        dist = only(writer.state).dist
        iteration = Tarang._read_checkpoint_generation(dist, stem) do stem
            attempts[] += 1
            clock = Tarang._checkpoint_clock(Tarang.open_slab_source(stem), stem)
            if attempts[] == 1
                step!(writer)
                save_state(writer, stem)
            end
            clock.iteration
        end
        @test attempts[] == 2
        @test iteration == writer.iteration == 2
    end
end

@testset "save_state / load_state! restores fields and clock" begin
    dir = mktempdir()
    path = joinpath(dir, "chk")

    a = _decay_solver(RK222())
    for _ in 1:10
        step!(a, 0.02)
    end
    written = save_state(a, path)
    @test isfile(written)

    ensure_layout!(a.state[1], :g)
    expected = copy(get_grid_data(a.state[1]))

    b = _decay_solver(RK222())
    load_state!(b, path)
    @test b.sim_time ≈ a.sim_time
    @test b.iteration == a.iteration
    @test b.dt ≈ a.dt
    ensure_layout!(b.state[1], :g)
    @test get_grid_data(b.state[1]) == expected

    ensure_layout!(b.state[1], :c)
    Tarang.set_grid_data!(b.state[1], Float64[])
    load_state!(b, path)
    @test b.state[1].current_layout === :g
    @test get_grid_data(b.state[1]) == expected
end

@testset "a one-step scheme continues exactly across a restart" begin
    dir = mktempdir()
    path = joinpath(dir, "chk")

    uninterrupted = _decay_solver(RK222())
    for _ in 1:20
        step!(uninterrupted, 0.02)
    end
    ensure_layout!(uninterrupted.state[1], :g)
    reference = copy(get_grid_data(uninterrupted.state[1]))

    first_half = _decay_solver(RK222())
    for _ in 1:10
        step!(first_half, 0.02)
    end
    save_state(first_half, path)

    second_half = _decay_solver(RK222())
    load_state!(second_half, path)
    for _ in 1:10
        step!(second_half, 0.02)
    end
    ensure_layout!(second_half.state[1], :g)
    @test get_grid_data(second_half.state[1]) ≈ reference atol=1e-13
end

@testset "multistep restart preserves accepted time levels and variable step sizes" begin
    mktempdir() do dir
        for scheme in (CNAB2, Tarang.MCNAB2, Tarang.CNLF2, SBDF2, SBDF3, SBDF4,
                       Tarang.ETD_CNAB2, Tarang.ETD_SBDF2, Tarang.DiagonalIMEX_SBDF2)
            writer = _decay_solver(scheme())
            for dt in (0.018, 0.023, 0.021, 0.019, 0.025)
                step!(writer, dt)
            end
            path = save_state(writer, joinpath(dir, "θ", string(scheme)))
            restored = _decay_solver(scheme())
            load_state!(restored, path)
            @test restored.timestepper_state.dt_history == writer.timestepper_state.dt_history
            for dt in (0.022, 0.017)
                step!(writer, dt)
                step!(restored, dt)
            end
            @test grid_data!(only(restored.state)) == grid_data!(only(writer.state))
        end

        writer = _decay_solver(SBDF4())
        step!(writer)  # Checkpoint during startup, before the longer history exists.
        path = save_state(writer, joinpath(dir, "startup"))
        restored = _decay_solver(SBDF4())
        load_state!(restored, path)
        for dt in (0.012, 0.017, 0.025, 0.024)
            step!(writer, dt)
            step!(restored, dt)
        end
        @test grid_data!(only(restored.state)) == grid_data!(only(writer.state))

        previous = restored.timestepper_state
        clock = (restored.iteration, restored.dt, restored.sim_time)
        values = copy(grid_data!(only(restored.state)))
        bytes = Tarang.ncread(path, Tarang._HISTORY_VAR)
        bytes[end] = xor(bytes[end], Int8(1))
        Tarang.ncwrite(bytes, path, Tarang._HISTORY_VAR)
        @test_throws ErrorException load_state!(restored, path)
        @test restored.timestepper_state === previous
        @test (restored.iteration, restored.dt, restored.sim_time) == clock
        @test grid_data!(only(restored.state)) == values
    end
end

@testset "a changed model reseeds accepted tendencies" begin
    function model(equation, rate)
        u = ScalarField(PeriodicDomain(8), "u")
        set!(u, x -> 1.0)
        p = InitialValueProblem([u])
        add_parameters!(p; rate)
        add_equation!(p, equation)
        return InitialValueSolver(p, CNAB2(); dt=0.05)
    end
    mktempdir() do dir
        equation = "dt(u) = -rate*u"
        donor = model(equation, 1.0)
        for _ in 1:3
            step!(donor)
        end
        path = save_state(donor, joinpath(dir, "model"))
        for target in (model("dt(u) = 0", 1.0), model(equation, 0.0))
            @test_logs (:warn, r"re-seeds") load_state!(target, path)
            @test target.timestepper_state === nothing
            initial = copy(grid_data!(only(target.state)))
            step!(target)
            @test grid_data!(only(target.state)) ≈ initial
        end
    end
end

@testset "an attached diagonal operator survives restart into a running solver" begin
    mktempdir() do dir
        writer = _decay_solver(SBDF2())
        restored = _decay_solver(SBDF2())
        for solver in (writer, restored)
            step!(solver)
            op = SpectralLinearOperator(only(solver.state), :laplacian; ν=0.1)
            set_spectral_linear_operator!(solver, op)
        end
        for _ in 1:3
            step!(writer)
        end
        path = save_state(writer, joinpath(dir, "operator"))
        op = Tarang._get_spectral_linear_operator(restored)
        load_state!(restored, path)
        @test Tarang._get_spectral_linear_operator(restored) === op
        step!(writer)
        step!(restored)
        @test grid_data!(only(restored.state)) == grid_data!(only(writer.state))
    end
end

@testset "CNAB2 pickup checks the actual forcing field" begin
    function forced_model(rate; wrapped=false)
        dom = PeriodicDomain(8)
        u, force = ScalarField(dom, "u"), ScalarField(dom, "force")
        set!(u, 0.)
        set!(force, rate)
        p = InitialValueProblem([u])
        forcing = wrapped ? Tarang.MultiplyOperator(Tarang.ConstantOperator(1.), force) : force
        add_parameters!(p; forcing)
        add_equation!(p, "dt(u) = forcing")
        return InitialValueSolver(p, CNAB2(); dt=0.1), u, force
    end
    for wrapped in (false, true)
        writer, _, force = forced_model(1.; wrapped)
        foreach(_ -> step!(writer), 1:3)
        coeff_data!(force)
        path = save_state(writer, joinpath(mktempdir(), "forced"))
        @test force.current_layout === :c
        same, u, _ = forced_model(1.; wrapped)
        load_state!(same, path)
        @test same.timestepper_state !== nothing
        step!(same)
        @test all(≈(0.4), grid_data!(u))
        changed, v, _ = forced_model(0.; wrapped)
        @test_logs (:warn, r"re-seeds") load_state!(changed, path)
        @test changed.timestepper_state === nothing
        step!(changed)
        @test all(≈(0.3), grid_data!(v))
    end
end

@testset "legacy checkpoints reseed with a scheme-specific warning" begin
    mktempdir() do dir
        donor = _decay_solver(RK222())
        step!(donor)
        path = save_state(donor, joinpath(dir, "legacy"))
        for ts in (SBDF2(), SBDF3(), SBDF4(), Tarang.CNLF2())
            target = _decay_solver(ts)
            @test_logs (:warn, Regex(string(nameof(typeof(ts)), " restart re-seeds"))) load_state!(target, path)
            @test target.iteration == donor.iteration
            @test target.timestepper_state === nothing
        end
    end
end

# --- Final review wave: the clock attributes are REQUIRED ---
#
# `load_state!` used to apply each clock attribute only `haskey(attrs, ...)`.
# With none present every assignment was skipped and the call RETURNED
# SUCCESSFULLY: fields correctly restored, clock silently left at
# sim_time = 0.0, iteration = 0, no warning. The restart then integrates for
# the wrong duration and evaluates any time-dependent forcing at the wrong
# time, with correct-looking field values — this repo's dominant bug class.
#
# Two reachable producers of a clock-less file, one testset each below.

@testset "load_state! refuses a checkpoint whose write died before the clock attributes" begin
    dir = mktempdir()
    path = joinpath(dir, "truncated.nc")

    # save_state writes every field first and stamps the three global
    # attributes LAST, so a run that died during the (slow) field writes leaves
    # exactly this: correct field data, no clock. Reproduce it by writing the
    # field slab the same way save_state does and stopping before the ncputatt.
    donor = _decay_solver(RK222())
    for _ in 1:5
        step!(donor, 0.02)
    end
    field = donor.state[1]
    @test field.name == "u"
    ensure_layout!(field, :g)
    gshape, _, lstart = Tarang._field_slab_geometry(field)
    Tarang.write_local_slab(path, field.name,
                            Array(Tarang.get_local_data(get_grid_data(field))), lstart, gshape)

    target = _decay_solver(RK222())
    err = try
        load_state!(target, path)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    msg = sprint(showerror, err)
    @test occursin("sim_time", msg)
    @test occursin("iteration", msg)
    @test occursin("dt", msg)
    @test occursin("truncated", msg)
    @test occursin("incomplete", msg)
    # It must not have quietly succeeded with a zero clock.
    @test target.iteration == 0 || target.iteration == donor.iteration
end

@testset "load_state! refuses save_field output, which carries no clock at all" begin
    dir = mktempdir()
    path = joinpath(dir, "fieldonly")

    donor = _decay_solver(RK222())
    for _ in 1:5
        step!(donor, 0.02)
    end
    # save_field accepts the same suffix-less path form load_state! does and
    # writes no global attributes whatsoever.
    save_field(donor.state[1], path, "u")

    target = _decay_solver(RK222())
    err = try
        load_state!(target, path)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    msg = sprint(showerror, err)
    @test occursin("save_field", msg)
    @test occursin("clock attribute", msg)
    @test target.sim_time == 0.0   # not silently continued from a bogus clock
end

# --- Final review wave: the reseed roster must cover the whole timestepper
# roster ---
#
# `_MULTISTEP_RESEED_STEPS` listed only CNAB2/SBDF2/SBDF3/SBDF4, so MCNAB2,
# CNLF2, ETD_CNAB2, ETD_SBDF2 and DiagonalIMEX_SBDF2 all restarted with a
# silently re-seeded history and no warning — and the warning text and
# docs/src/api/io.md both asserted that DiagonalIMEX_* restarts exactly, which
# is affirmatively false for DiagonalIMEX_SBDF2 (its own docstring calls it a
# multi-step method).
#
@testset "every timestepper is classified as multistep-reseeding or one-step" begin
    all_schemes = sort(String[string(nameof(T)) for T in subtypes(Tarang.TimeStepper)
                             if isconcretetype(T)])
    @test length(all_schemes) >= 19   # the scanner must actually be finding types

    classified = union(Set(keys(Tarang._MULTISTEP_RESEED_STEPS)), Tarang._ONE_STEP_SCHEMES)
    unclassified = sort([s for s in all_schemes if !(s in classified)])
    # A new scheme added to types.jl lands here and must be put in one table or
    # the other; omission is what makes a restart silently lossy.
    @test isempty(unclassified)

    # And neither table may name a scheme that no longer exists.
    stale = sort([s for s in classified if !(s in all_schemes)])
    @test isempty(stale)

    # The schemes the roster was missing, named explicitly so a revert is loud.
    for scheme in ("MCNAB2", "CNLF2", "ETD_CNAB2", "ETD_SBDF2", "DiagonalIMEX_SBDF2")
        @test haskey(Tarang._MULTISTEP_RESEED_STEPS, scheme)
        @test Tarang._MULTISTEP_RESEED_STEPS[scheme] >= 1
    end
    @test Tarang._MULTISTEP_RESEED_STEPS["SBDF3"] == 2
    @test Tarang._MULTISTEP_RESEED_STEPS["SBDF4"] == 3

end

@testset "load_state! rejects a checkpoint from a different resolution" begin
    dir = mktempdir()
    path = joinpath(dir, "chk")
    save_state(_decay_solver(RK222()), path)

    domain = PeriodicDomain(32)
    u = ScalarField(domain, "u")
    set!(u, (x,) -> sin(x))
    problem = InitialValueProblem([u])
    add_equation!(problem, "dt(u) = -u")
    wrong = InitialValueSolver(problem, RK222(); dt=0.02)
    @test_throws ErrorException load_state!(wrong, path)
end

@testset "failed restart leaves fields, clock, and timestepper history intact" begin
    mktempdir() do dir
        donor = _decay_solver(RK222())
        set!(donor.state[1], 12.0)
        path = save_state(donor, joinpath(dir, "incomplete_for_target"))

        domain = PeriodicDomain(16)
        u = ScalarField(domain, "u")
        v = ScalarField(domain, "v")
        set!(u, 2.0)
        set!(v, 3.0)
        problem = InitialValueProblem([u, v])
        add_equation!(problem, "dt(u) + u = 0")
        add_equation!(problem, "dt(v) + v = 0")
        target = InitialValueSolver(problem, RK222(); dt=0.25)
        step!(target)
        before = map(target.state) do field
            ensure_layout!(field, :c)
            copy(get_coeff_data(field))
        end
        history = target.timestepper_state
        clock = (target.sim_time, target.iteration, target.dt)

        @test_throws ErrorException load_state!(target, path)
        @test (target.sim_time, target.iteration, target.dt) == clock
        @test target.timestepper_state === history
        @test all(field -> field.current_layout === :c, target.state)
        @test get_coeff_data.(target.state) == before
        @test get_coeff_data.([u, v]) == before
    end
end

# --- Fix round: Finding 3 -- the tau/algebraic-field skip path had zero
# test coverage.
#
# `save_state`/`load_state!` both skip fields with `isempty(field.bases)`
# (zero-dimensional tau/Lagrange-multiplier variables that carry no spatial
# data -- see the docstrings). Every test above uses `PeriodicDomain`, which
# is pure Fourier and never has a tau variable in `solver.state`, so that
# skip branch has never executed anywhere in this suite. This repo's audit
# history records shape/skip mismatches resolving to a plausible zero as its
# dominant bug class, and only a value assertion catches them.
#
# Build a genuine Chebyshev x Fourier diffusion InitialValueProblem with lift-based tau
# terms and boundary conditions -- the same problem shape as
# test/test_mpi_sbdf_high_order.jl's `_sbdf_diffusion_error`, adapted to
# serial and to a checkpoint round-trip instead of an MPI convergence-rate
# check. `tau_b1`/`tau_b2` are declared with `()` bases (zero-dimensional),
# so they hit the exact skip branch under test.

function _cheb_tau_solver(stepper; dt=0.02, Nz=12, Nx=8, κ=0.1)
    coords = CartesianCoordinates("z", "x")
    dist   = Distributor(coords; dtype=Float64, device=CPU())
    zbasis = ChebyshevT(coords["z"]; size=Nz, bounds=(0.0, 1.0))
    xbasis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, 2pi))
    domain = Domain(dist, (zbasis, xbasis))

    b = ScalarField(domain, "b")
    set!(b, (z, x) -> sin(pi*z) * (1 + 0.5cos(2x)))

    τ1 = ScalarField(dist, "tau_b1", (), Float64)   # zero-dim: isempty(bases) == true
    τ2 = ScalarField(dist, "tau_b2", (), Float64)   # zero-dim: isempty(bases) == true

    # unit_vector_fields returns COORDINATE order, and z is the FIRST coordinate
    # here -- `_, ez = ...` would bind the x unit vector and lift the tau along x.
    ez, _ = unit_vector_fields(coords, dist)
    lift_basis = derivative_basis(zbasis, 1)
    τ_lift(A) = lift(A, lift_basis, -1)
    grad_b = grad(b) + ez * τ_lift(τ1)

    problem = InitialValueProblem([b, τ1, τ2])
    add_parameters!(problem, kappa=κ, ez=ez, grad_b=grad_b, τ_lift=τ_lift)
    add_equation!(problem, "dt(b) - kappa*div(grad_b) + τ_lift(tau_b2) = 0")
    add_bc!(problem, "b(z=0) = 0")
    add_bc!(problem, "b(z=1) = 0")

    return InitialValueSolver(problem, stepper; dt=dt)
end

@testset "checkpoint restores mixed-basis multistep rings" begin
    mktempdir() do dir
        writer = _cheb_tau_solver(SBDF3())
        restored = _cheb_tau_solver(SBDF3())
        for dt in (0.018, 0.020, 0.015, 0.022)
            step!(writer, dt)
        end
        path = save_state(writer, joinpath(dir, "tau"))
        load_state!(restored, path)
        @test haskey(restored.timestepper_state.timestepper_data, :sp_multistep_F_rings)
        for dt in (0.016, 0.021)
            step!(writer, dt)
            step!(restored, dt)
        end
        @test grid_data!(first(writer.state)) == grid_data!(first(restored.state))
    end
end

@testset "checkpoint/restart round-trips a Chebyshev tau problem (zero-dim tau skip path)" begin
    dir = mktempdir()
    path = joinpath(dir, "chk")

    # Confirm the skip path is actually exercised: the tau fields in
    # solver.state really are zero-dimensional.
    probe = _cheb_tau_solver(RK222())
    @test isempty(probe.state[2].bases)
    @test isempty(probe.state[3].bases)

    uninterrupted = _cheb_tau_solver(RK222())
    for _ in 1:20
        step!(uninterrupted, 0.02)
    end
    ensure_layout!(uninterrupted.state[1], :g)
    reference = copy(get_grid_data(uninterrupted.state[1]))
    # Oracle sanity: the field must carry real signal, not have decayed (or
    # been silently zeroed) into a trivial all-zero match.
    @test maximum(abs, reference) > 0.05

    first_half = _cheb_tau_solver(RK222())
    for _ in 1:10
        step!(first_half, 0.02)
    end
    save_state(first_half, path)

    second_half = _cheb_tau_solver(RK222())
    load_state!(second_half, path)
    for _ in 1:10
        step!(second_half, 0.02)
    end
    ensure_layout!(second_half.state[1], :g)
    restarted = get_grid_data(second_half.state[1])

    @test restarted ≈ reference atol=1e-9
end

# --- Fix round (2026-08-20 MPI review, O2): a stale MPI slab DIRECTORY of the
# same stem must not shadow a newer serial checkpoint. `_slab_files` prefers a
# directory over `<stem>.nc`, and the serial save path never removed one — so
# `load_state!` silently restored the OLD multi-rank state including its clock.

@testset "serial save_state removes a stale MPI slab directory" begin
    dir = mktempdir()
    path = joinpath(dir, "chk")

    # Simulate a leftover np=2 checkpoint directory with rank slab files.
    mkpath(path)
    for r in 0:1
        write(joinpath(path, "chk_p$r.nc"), "stale")
    end

    a = _decay_solver(RK222())
    for _ in 1:5
        step!(a, 0.02)
    end
    written = save_state(a, path)
    @test isfile(written)
    @test !isdir(path)                      # stale slab dir cleaned up

    b = _decay_solver(RK222())
    load_state!(b, path)
    @test b.sim_time ≈ a.sim_time           # pre-fix: stale dir shadowed the file
    @test b.iteration == a.iteration
end

@testset "serial save_state refuses a conflicting non-slab directory" begin
    dir = mktempdir()
    path = joinpath(dir, "chk2")
    mkpath(path)
    write(joinpath(path, "unrelated.txt"), "keep me")

    a = _decay_solver(RK222())
    step!(a, 0.02)
    # Deleting arbitrary user files would be worse than failing: refuse loudly.
    @test_throws Exception save_state(a, path)
    @test isfile(joinpath(path, "unrelated.txt"))

    target = mkdir(joinpath(dir, "archive"))
    link = joinpath(dir, "linked")
    write(joinpath(target, "linked_p0.nc"), "previous data")
    symlink(target, link; dir_target=true)
    @test_throws ErrorException save_state(a, link)
    @test_throws ErrorException save_field(a.state[1], link)
    @test islink(link)
    @test read(joinpath(target, "linked_p0.nc"), String) == "previous data"
end

@testset "Checkpoint history includes constants in operator-valued forcing" begin
    function weighted_model(weight)
        domain = PeriodicDomain(8)
        u, f = ScalarField(domain, "u"), ScalarField(domain, "f")
        set!(u, 0.)
        set!(f, 1.)
        problem = InitialValueProblem([u])
        forcing = Tarang.parse_expression("$weight * f", Dict{String,Any}("f" => f))
        add_parameters!(problem; forcing)
        add_equation!(problem, "dt(u) = forcing")
        return InitialValueSolver(problem, CNAB2(); dt=0.1), u
    end
    writer, _ = weighted_model(1.0)
    foreach(_ -> step!(writer), 1:3)
    file = save_state(writer, joinpath(mktempdir(), "weighted"))
    for weight in (0., 1.)
        reader, u = weighted_model(weight)
        load_state!(reader, file)
        @test (reader.timestepper_state === nothing) == iszero(weight)
        step!(reader)
        @test all(≈(0.3 + 0.1weight), grid_data!(u))
    end
end

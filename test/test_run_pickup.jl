using Test
using Tarang

@testset "run! checkpoint pickup" begin
    function heat_solver()
        u = ScalarField(PeriodicDomain(8), "u")
        set!(u, sin)
        problem = InitialValueProblem([u])
        add_equation!(problem, "dt(u) - 0.1*lap(u) = 0")
        return InitialValueSolver(problem, RK222(); dt=0.01)
    end

    mktempdir() do dir
        prefix = joinpath(dir, "heat")
        reference = heat_solver()
        run!(reference; stop_iteration=7, progress=false)
        s = heat_solver()
        writer = add_checkpointer!(s, Checkpointer(prefix; interval=2, overwrite=false))
        @test add_checkpointer!(s, Checkpointer(prefix * ".nc"; interval=2, overwrite=false)) === writer
        @test_throws ArgumentError add_checkpointer!(s, Checkpointer(prefix; interval=3, overwrite=false))
        @test_throws ArgumentError add_checkpointer!(s, Checkpointer(prefix; interval=2))
        run!(s; stop_iteration=5, checkpoint_at_end=true, progress=false)
        @test sort(readdir(dir)) == ["heat_iteration2.nc", "heat_iteration4.nc", "heat_iteration5.nc"]

        for pickup in (true, 2, joinpath(dir, "heat_iteration4.nc"))
            resumed = heat_solver()
            pickup isa AbstractString || add_checkpointer!(resumed, Checkpointer(prefix; interval=20, overwrite=false))
            iterations = Int[]
            run!(resumed; pickup, stop_iteration=7, progress=false,
                 callbacks=[(1, solver -> push!(iterations, solver.iteration))])
            from = pickup === true ? 5 : pickup == 2 ? 2 : 4
            @test iterations == collect(from+1:7)
            @test resumed.sim_time == reference.sim_time
            @test grid_data!(only(resumed.state)) ≈ grid_data!(only(reference.state)) atol=1e-12
        end
        @test_throws ArgumentError run!(heat_solver(); pickup=true, stop_iteration=1)
        add_checkpointer!(s, Checkpointer(joinpath(dir, "second"); interval=3))
        @test_throws ArgumentError run!(s; pickup=2, stop_iteration=5)

        # End-of-step callbacks may change prognostic data.
        run!(s; stop_iteration=6, progress=false,
             callbacks=[(1, solver -> fill!(grid_data!(only(solver.state)), 3.0))])
        load_state!(reference, joinpath(dir, "heat_iteration6"))
        @test all(==(3.0), grid_data!(only(reference.state)))

        resumed = heat_solver()
        cfl = CFL(resumed; initial_dt=0.2, cadence=10)
        run!(resumed; pickup=joinpath(dir, "heat_iteration4.nc"), cfl,
             stop_iteration=5, progress=false)
        @test cfl.iteration_count == 5
        @test resumed.dt == 0.01

        # Appending diagnostics in a fresh run should record the checkpoint
        # iteration only once, including when the output cadence is every step.
        output_path = joinpath(dir, "diagnostics")
        s = heat_solver()
        handler = add_file_handler(output_path, s; iter=1, parallel="gather")
        add_task!(handler, only(s.problem.variables); name="u")
        run!(s; stop_iteration=4, progress=false)
        target = heat_solver()
        handler = add_file_handler(output_path, target; iter=1, parallel="gather", mode="append")
        add_task!(handler, only(target.problem.variables); name="u")
        run!(target; pickup=joinpath(dir, "heat_iteration2.nc"), stop_iteration=5, progress=false)
        @test Tarang.group_ncread(Tarang.current_file(handler), "time", "iteration") == collect(0:5)

        cd(dir) do
            # A final snapshot is useful for short runs without a schedule.
            s = heat_solver()
            run!(s; stop_iteration=1, checkpoint_at_end=true, progress=false)
            @test isfile("checkpoint.nc")
            target = heat_solver()
            run!(target; pickup="checkpoint.nc", stop_iteration=1, progress=false)
            @test target.iteration == 1
            @test grid_data!(only(target.state)) ≈ grid_data!(only(s.state))
        end
    end

    mktempdir() do dir
        prefix = joinpath(dir, "flow")
        archive = heat_solver()
        add_checkpointer!(archive, Checkpointer(prefix; interval=4, overwrite=false))
        run!(archive; stop_iteration=4, progress=false)

        # An existing numbered checkpoint can bootstrap the first fixed-path save.
        resumed = heat_solver()
        add_checkpointer!(resumed, Checkpointer(prefix; interval=2))
        iterations = Int[]
        run!(resumed; pickup=true, stop_iteration=7, checkpoint_at_end=true, progress=false,
             callbacks=[(1, s -> push!(iterations, s.iteration))])
        @test iterations == [5, 6, 7]
        @test readdir(dir) == ["flow.nc", "flow_iteration4.nc"]

        # Each writer picks up its own latest save even when the other is newer.
        run!(archive; stop_iteration=8, progress=false)
        target = heat_solver()
        add_checkpointer!(target, Checkpointer(prefix; interval=2))
        run!(target; pickup=true, stop_iteration=7, progress=false)
        @test target.iteration == 7
        @test grid_data!(only(target.state)) ≈ grid_data!(only(resumed.state))
        run!(target; pickup=4, stop_iteration=4, progress=false)
        @test target.iteration == 4
        run!(target; pickup=7, stop_iteration=7, progress=false)
        @test target.iteration == 7
        @test_throws Exception run!(target; pickup=6, stop_iteration=6, progress=false)
        @test target.iteration == 7
        run!(target; stop_iteration=10, progress=false)
        @test readdir(dir) == ["flow.nc", "flow_iteration4.nc", "flow_iteration8.nc"]

        target = heat_solver()
        add_checkpointer!(target, Checkpointer(prefix; overwrite=false))
        run!(target; pickup=true, stop_iteration=8, progress=false)
        @test target.iteration == 8
    end
end

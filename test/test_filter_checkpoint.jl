using Test
using Tarang

function _filter_restart_solver(; α=0.5, register=true, name="u")
    domain = PeriodicDomain(8)
    u = ScalarField(domain, name)
    set!(u, (x,) -> cos(x))
    problem = InitialValueProblem([u])
    add_equation!(problem, "dt($name) = -$name")
    mean = ExponentialMean((8,); α)
    butter = ButterworthFilter((8,); α)
    if register
        add_temporal_filter!(problem, :μέσος, mean, Symbol(name))
        add_temporal_filter!(problem, :low_pass, butter, Symbol(name))
    end
    return InitialValueSolver(problem, CNAB2(); dt=0.1), mean, butter
end

@testset "Temporal filter checkpoint and continuation" begin
    mktempdir() do dir
        writer, mean, butter = _filter_restart_solver()
        for _ in 1:4
            step!(writer)
        end
        path = save_state(writer, joinpath(dir, "filtered"))
        target, mean2, butter2 = _filter_restart_solver()
        retained_mean = get_mean(mean2)
        retained_aux = get_auxiliary(butter2)
        load_state!(target, path)
        for _ in 1:2
            @test retained_mean === get_mean(mean2)
            @test retained_aux === get_auxiliary(butter2)
            @test retained_mean == get_mean(mean)
            @test retained_aux == get_auxiliary(butter)
            @test mean2.h̄_prev == mean.h̄_prev
            @test butter2.h̄ == butter.h̄
            @test butter2.h̄_prev == butter.h̄_prev
            @test butter2.h̃_prev == butter.h̃_prev
            step!(writer)
            step!(target)
        end

        # A mismatch must preserve all the destination's pre-existing state.
        wrong, wrong_mean, _ = _filter_restart_solver(; α=0.7)
        step!(wrong)
        before = copy(get_mean(wrong_mean))
        @test_throws ErrorException load_state!(wrong, path)
        @test get_mean(wrong_mean) == before
        @test wrong.iteration == 1

        collision, _, _ = _filter_restart_solver(; name="__tarang_filter_1_mean")
        @test_throws ErrorException save_state(collision, path)
        load_state!(target, path)
        @test target.iteration == 4

        # Reusing a solver with a legacy checkpoint must clear stale accumulators.
        plain, _, _ = _filter_restart_solver(; register=false)
        step!(plain)
        legacy = save_state(plain, joinpath(dir, "legacy"))
        @test_logs (:warn, r"no temporal filter state") load_state!(target, legacy)
        @test all(iszero, retained_mean) && all(iszero, mean2.h̄_prev)
        @test all(iszero, retained_aux) && all(iszero, butter2.h̄)
        @test all(iszero, butter2.h̄_prev) && all(iszero, butter2.h̃_prev)

        # Damage the final accumulator's geometry after restoring a valid file.
        load_state!(target, path)
        step!(target)
        values = copy(get_mean(mean2))
        aux = copy(get_auxiliary(butter2))
        clock = (target.iteration, target.sim_time)
        Tarang.ncputatt(path, "__tarang_filter_2_previous_mean", Dict("global_shape" => [9]))
        @test_throws ErrorException load_state!(target, path)
        @test clock == (target.iteration, target.sim_time)
        @test get_mean(mean2) == values && get_auxiliary(butter2) == aux
    end
end

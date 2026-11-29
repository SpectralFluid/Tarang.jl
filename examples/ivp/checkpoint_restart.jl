# Run these commands from the repository root in two separate Julia processes:
#   julia --project=. examples/ivp/checkpoint_restart.jl start checkpoints/heat 10
#   julia --project=. examples/ivp/checkpoint_restart.jl resume checkpoints/heat 20
using Tarang

function run_heat(mode, prefix, stop_iteration)
    mode in ("start", "resume") || throw(ArgumentError("choose start or resume"))
    domain = PeriodicDomain(32)
    u = ScalarField(domain, "u")
    problem = InitialValueProblem([u])
    add_equation!(problem, "dt(u) - 0.1*lap(u) = 0")
    mode == "start" && set!(u, sin)
    solver = InitialValueSolver(problem, RK222(); dt=0.01)
    add_checkpointer!(solver, Checkpointer(prefix; interval=5))
    run!(solver; pickup=(mode == "resume"), stop_iteration, checkpoint_at_end=true)
    return solver
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("Usage: checkpoint_restart.jl start|resume PREFIX STOP_ITERATION")
    run_heat(ARGS[1], ARGS[2], parse(Int, ARGS[3]))
end

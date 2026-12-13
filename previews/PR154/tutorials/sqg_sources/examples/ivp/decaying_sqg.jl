# Free decay of surface quasi-geostrophic turbulence on a periodic square.
# Initial condition III, Eq. (38), Teitelbaum & Mininni (2012), doi:10.1103/PhysRevE.86.016323.
# Run with: julia --project=. examples/ivp/decaying_sqg.jl output/sqg.jls
using Tarang
using Serialization: serialize

function run_decaying_sqg(output; n=256, nu=5e-4, dt=0.0025, steps=6400, save_every=40)
    n >= 8 && isfinite(nu) && nu > 0 && isfinite(dt) && dt > 0 && steps > 0 && save_every > 0 ||
        throw(ArgumentError("Use n ≥ 8 and positive viscosity, timestep, step count and output interval"))
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords; device=CPU(), dtype=Float64, comm=Tarang.MPI.COMM_SELF)
    try
        bases = Tuple(RealFourier(coords[name]; size=n, bounds=(0.0, 2π), dealias=3/2)
                      for name in ("x", "y"))
        theta = ScalarField(Domain(dist, bases), "theta")
        x, y = local_grids(dist, bases...)
        initial = @. cos(2x) * cos(y') + sin(x) * sin(y') + cos(2x) * sin(3y')
        copyto!(grid_data!(theta), initial)

        problem = InitialValueProblem([theta])
        add_parameters!(problem; nu, psi=invsqrtlap(theta))
        # u = (-∂y(psi), ∂x(psi)); the RHS is -u⋅∇(theta).
        add_equation!(problem, "dt(theta) - nu*lap(theta) = ∂y(psi)*∂x(theta) - ∂x(psi)*∂y(theta)")
        solver = InitialValueSolver(problem, RK222(); dt)

        saves = collect(0:save_every:steps)
        last(saves) == steps || push!(saves, steps)
        time = Vector{Float64}(undef, length(saves))
        buoyancy = Array{Float32}(undef, n, n, length(saves))
        front_strength = similar(buoyancy)
        for (frame, target) in enumerate(saves)
            while solver.iteration < target
                step!(solver)
            end
            time[frame] = solver.sim_time
            gx, gy = evaluate(grad(theta), :g).components
            buoyancy[:, :, frame] = Array(grid_data!(theta))
            front_strength[:, :, frame] = Array(hypot.(grid_data!(gx), grid_data!(gy)))
            all(isfinite, view(buoyancy, :, :, frame)) && all(isfinite, view(front_strength, :, :, frame)) ||
                error("Nonfinite SQG field at t=$(solver.sim_time)")
            if frame == 1 || frame == length(saves) || (frame - 1) % 20 == 0
                @info "Saved SQG frame" frame t=solver.sim_time
            end
        end
        mkpath(dirname(abspath(output)))
        serialize(output, (; x=collect(x), y=collect(y), time, buoyancy, front_strength, nu, dt))
        return output
    finally
        close(dist)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 1 || error("Usage: julia --project=. examples/ivp/decaying_sqg.jl [output.jls]")
    run_decaying_sqg(isempty(ARGS) ? "decaying_sqg.jls" : only(ARGS))
end

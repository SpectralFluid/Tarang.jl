# Doubly periodic, barotropic quasi-geostrophic flow on an f-plane.
using Tarang, Metal
using Random: MersenneTwister, randn
using LinearAlgebra: dot
using Serialization: serialize

# On the periodic square, E = -mean(ψ q)/2, with Δψ = q and mean(ψ) = 0.
function qg_kinetic_energy(q)
    psigrid = grid_data!(streamfunction_spectral_invert(q))
    qgrid = grid_data!(q)
    return -dot(vec(psigrid), vec(qgrid)) / (2 * length(qgrid))
end

function initialize_qg_noise!(q)
    noise = randn(MersenneTwister(42), Float32, size(grid_data!(q)))
    noise .-= sum(noise) / length(noise)
    copyto!(grid_data!(q), noise)
    # A single amplitude factor sets the initial energy while preserving the white spectrum.
    scale = sqrt(0.24f0 / qg_kinetic_energy(q))
    grid_data!(q) .*= scale
    return q
end

# ν₈ = 10⁻¹⁴ at 256² on a 2π square (Boffetta et al. 1997, Table I).
# Each Fourier amplitude decays at rate ν₈ (kx² + ky²)⁴ under this term.
function run_barotropic_qg(output; forced::Bool, n=256, dt=0.0025, steps=3200, save_every=40,
                          nu8=1f-14, initialize! = initialize_qg_noise!)
    nu8 = Float32(nu8)
    isfinite(nu8) && nu8 > 0 || throw(ArgumentError("nu8 must be finite and positive"))
    forced && n < 24 && throw(ArgumentError("the grid must resolve the forcing ring around k=8"))
    dt > 0 && steps > 0 && save_every > 0 || throw(ArgumentError("dt, steps and save_every must be positive"))
    Metal.functional() || error("This example requires a functional Apple Metal GPU.")
    arch = GPU(backend=:metal)
    L = 2π
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords; device=arch, dtype=Float32, comm=Tarang.MPI.COMM_SELF)
    try
        bases = Tuple(RealFourier(coords[name]; size=n, bounds=(0.0, L), dealias=3/2)
                      for name in ("x", "y"))
        domain = Domain(dist, bases)
        q, psi = ScalarField(domain, "q"), ScalarField(domain, "psi")
        u = VectorField(domain, "u")
        tau = ScalarField(dist, "tau", (), Float32)

        prob = InitialValueProblem([q, psi, u, tau])
        add_parameters!(prob; nu8)
        add_equation!(prob, "dt(q) + nu8*Δ⁴(q) = -u⋅∇(q)")
        add_equation!(prob, "Δ(psi) + tau - q = 0")
        add_equation!(prob, "u - skew(grad(psi)) = 0")
        add_bc!(prob, "integ(psi) = 0")

        if forced
            ring = StochasticForcing(field_size=(n, n), domain_size=(L, L),
                k_forcing=8, dk_forcing=1, energy_injection_rate=0.05,
                injection_metric=:vorticity_kinetic, spectrum_type=:ring,
                enforce_hermitian=true, dt=dt, architecture=arch, dtype=Float32,
                rng=MersenneTwister(17))
            add_stochastic_forcing!(prob, :q, ring)
        end

        x = Float32.(range(0; step=L/n, length=n))
        y = copy(x)
        initialize!(q)
        solver = InitialValueSolver(prob, RK222(); dt=dt)

        frame_steps = collect(0:save_every:steps)
        last(frame_steps) == steps || push!(frame_steps, steps)
        q_frames = Array{Float32}(undef, n, n, length(frame_steps))
        time = Vector{Float64}(undef, length(frame_steps))
        energy = similar(time)
        for (frame, target) in enumerate(frame_steps)
            while solver.iteration < target
                step!(solver)
            end
            # Diagnose the accepted PV, including the initial condition at t=0.
            energy[frame] = qg_kinetic_energy(q)
            qgrid = grid_data!(q)
            time[frame] = solver.sim_time
            q_frames[:, :, frame] = Array(qgrid)
            isfinite(energy[frame]) && energy[frame] >= 0 &&
                all(isfinite, view(q_frames, :, :, frame)) ||
                error("Invalid QG state at iteration $(solver.iteration)")
            if (frame - 1) % 10 == 0
                @info "QG energy" forced t=time[frame] energy=energy[frame]
            end
        end
        mkpath(dirname(abspath(output)))
        serialize(output, (; x, y, time, energy, q=q_frames, forced, hyperviscosity_order=8, nu8))
        @info "Wrote QG trajectory" output device=Metal.device().name frames=length(time) final_time=last(time) initial_energy=first(energy) final_energy=last(energy)
        return output
    finally
        close(dist)
    end
end

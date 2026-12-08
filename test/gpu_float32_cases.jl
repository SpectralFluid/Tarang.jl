# Device paths that a Float32-only GPU (Apple Metal) exposes: a Float64 constant,
# weight or allocation that reaches a kernel compiles fine on CUDA and ROCm but
# is an InvalidIRError ("unsupported use of double value") on Metal. Each case
# compares the device result with the same Float32 computation on the CPU.
# Also covers the even-Nx RealFourier Nyquist mode, whose pressure constant is
# undetermined, so every GPU must factor a rank-deficient stage matrix.
#
# Caller loads Test, Tarang, LinearAlgebra and Random, and passes a GPU architecture.

_f32_host(a) = Array(a)
_f32_relerr(a, b) = maximum(abs, _f32_host(a) .- _f32_host(b)) / max(maximum(abs, _f32_host(b)), eps(Float32))

function _f32_velocity(arch; N=16)
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords; dtype=Float32, device=arch, comm=Tarang.MPI.COMM_SELF)
    xb = RealFourier(coords["x"]; size=N, bounds=(0.0, 2π), dealias=3/2)
    yb = RealFourier(coords["y"]; size=N, bounds=(0.0, 2π), dealias=3/2)
    dom = Domain(dist, (xb, yb))
    u = VectorField(dom, "u")
    set!(u.components[1], (x, y) -> sin(3x) * cos(2y))
    set!(u.components[2], (x, y) -> cos(x) + 0.5sin(5y))
    return dist, dom, u
end

# Run `f(arch)` on the device and on the CPU at Float32 and return both results.
function _f32_on_both(f, arch)
    return map((arch, CPU())) do a
        dist, dom, u = _f32_velocity(a)
        try
            f(dist, dom, u)
        finally
            close(dist)
        end
    end
end

function _f32_rayleigh_benard(arch, T; Nx, Nz=12, ts, steps=4)
    coords = CartesianCoordinates("x", "z")
    dist = Distributor(coords; dtype=T, device=arch, comm=Tarang.MPI.COMM_SELF)
    try
        xb = RealFourier(coords["x"]; size=Nx, bounds=(0.0, 4.0), dealias=3/2)
        zb = ChebyshevT(coords["z"]; size=Nz, bounds=(0.0, 1.0), dealias=3/2)
        dom = Domain(dist, (xb, zb))
        p, b, u = ScalarField(dom, "p"), ScalarField(dom, "b"), VectorField(dom, "u")
        tau_p = ScalarField(dist, "tau_p", (), T)
        tau_b1, tau_b2 = ScalarField(dist, "tau_b1", (xb,), T), ScalarField(dist, "tau_b2", (xb,), T)
        tau_u1 = VectorField(dist, coords, "tau_u1", (xb,), T)
        tau_u2 = VectorField(dist, coords, "tau_u2", (xb,), T)
        ex, ez = unit_vector_fields(coords, dist)
        lb = derivative_basis(zb, 1)
        τl(A) = lift(A, lb, -1)
        grad_u = grad(u) + ez * τl(tau_u1)
        grad_b = grad(b) + ez * τl(tau_b1)
        prob = InitialValueProblem([p, b, u, tau_p, tau_b1, tau_b2, tau_u1, tau_u2])
        add_parameters!(prob; buoy=1e4, ez, grad_u, grad_b, τl)
        add_equation!(prob, "trace(grad_u) + tau_p = 0")
        add_equation!(prob, "∂t(b) - div(grad_b) + τl(tau_b2) = -u⋅∇(b)")
        add_equation!(prob, "∂t(u) - div(grad_u) + ∇(p) - buoy*b*ez + τl(tau_u2) = -u⋅∇(u)")
        add_bc!(prob, "b(z=0) = 1"); add_bc!(prob, "b(z=1.0) = 0")
        add_bc!(prob, "u(z=0) = 0"); add_bc!(prob, "u(z=1.0) = 0")
        add_bc!(prob, "integ(p) = 0")
        solver = InitialValueSolver(prob, ts; dt=1e-3)
        g = Tarang.get_grid_coordinates(dom; on_device=false)
        copyto!(grid_data!(b), T.([1 - z + 1e-2 * z * (1 - z) * sin(π * x / 2) for x in g["x"], z in g["z"]]))
        for _ in 1:steps
            step!(solver)
        end
        return (b=_f32_host(grid_data!(b)), uz=_f32_host(grid_data!(u.components[2])))
    finally
        close(dist)
    end
end

function check_scaled_field_diagnostics(arch)
    @testset "Scaled device IMEX, physical indexing, and nonfinite CFL" begin
        domain = PeriodicDomain(8; device=arch, dtype=Float32)
        try
            u = ScalarField(domain, "u")
            set_scales!(u, 9/8)
            set!(u, x -> sin(4x))
            problem = InitialValueProblem([u])
            add_equation!(problem, "dt(u) + d(u,x) = 0")
            solver = InitialValueSolver(problem, Tarang.DiagonalIMEX_RK222(); dt=0.001)
            step!(solver)
            expected = sin.(4 .* ((0:8) .* (2π/9) .- 0.001))
            @test maximum(abs.(Array(grid_data!(u)) .- expected)) < 3f-5
            sample = Tarang.parse_expression("u[2]", problem.namespace)
            @test evaluate(sample, :c) ≈ expected[2] atol=3f-5
            velocity = VectorField(domain, "velocity")
            set!(velocity[1], Float32(NaN))
            cfl = CFL(solver; initial_dt=0.1)
            add_velocity!(cfl, velocity)
            @test_throws DomainError compute_timestep(cfl)
        finally
            close(domain.dist)
        end
    end
    @testset "Scaled initialization, full spectra and complex velocity" begin
        dom = PeriodicDomain(16, 16; device=arch, dtype=Float32)
        try
            velocity = VectorField(dom, "velocity")
            set_scales!(velocity, 1.5)
            set!(velocity, ((x,y) -> cos(5x), (x,y) -> 0f0))
            grid = Array(grid_data!(velocity[1]))
            @test size(grid) == (24,24)
            expected = Float32[cospi(10i / 24) for i in 0:23, j in 0:23]
            @test grid ≈ expected atol=5f-6

            for (spectrum, field) in ((energy_spectrum, velocity), (power_spectrum, velocity[1]))
                full = spectrum(field; radial_average=false)
                limited = spectrum(field; radial_average=false, max_wavenumber=2)
                radial = spectrum(field)
                expected_power = zeros(length(radial.power))
                expected_counts = zeros(Int, length(radial.power))
                radial_cutoff = minimum(size(grid)) ÷ 2  # both axes span 2π
                nyquist_x = maximum(k -> abs(k[1]), keys(full))  # even, real grid
                for (k, p) in full
                    radius = hypot(k...)
                    radius <= radial_cutoff || continue
                    bin = searchsortedlast(radial.bin_edges, radius)
                    1 <= bin <= length(expected_power) || continue
                    expected_power[bin] += p
                    # Each interior RFFT entry already includes both modes' power.
                    expected_counts[bin] += 0 < abs(k[1]) < nyquist_x ? 2 : 1
                end
                for i in eachindex(expected_power)
                    expected_counts[i] == 0 && continue
                    expected_power[i] *= 2π * radial.k[i] / expected_counts[i]
                end
                @test radial.bin_counts == expected_counts
                @test radial.power ≈ expected_power rtol=5f-6
                @test argmax(full) == (5.0, 0.0)
                @test !haskey(limited, (5.0, 0.0))
                @test all(k -> hypot(k...) <= 2, keys(limited))
                @test maximum(values(limited)) < maximum(values(full)) * 1f-8
            end
        finally
            close(dom.dist)
        end

        complex_dom = PeriodicDomain(8, 8; device=arch, dtype=ComplexF32)
        try
            velocity = VectorField(complex_dom, "complex_velocity")
            set!(velocity[1], ComplexF32(im))
            set!(velocity[2], ComplexF32(0))
            @test Tarang.reynolds_number(velocity, 1.0) ≈ 1.0
            @test total_kinetic_energy(velocity) ≈ Float32(2π^2)
        finally
            close(complex_dom.dist)
        end
    end
end

function check_device_rolling_pickup(arch)
    function heat_solver(initial)
        domain = PeriodicDomain(16; device=arch, dtype=Float32)
        u = ScalarField(domain, "u")
        set!(u, initial)
        problem = InitialValueProblem([u])
        add_equation!(problem, "dt(u) - 0.2*lap(u) = 0")
        return InitialValueSolver(problem, RK222(); dt=0.025)
    end

    @testset "Rolling checkpoint and pickup on the device" begin
        mktempdir() do dir
            path = joinpath(dir, "heat")
            initial(x) = sin(x) + 0.25 * cos(2x)
            reference = heat_solver(initial)
            history = Dict{Int,Tuple{Float64,Vector{Float32}}}()
            try
                function record_step(s)
                    history[s.iteration] = (s.sim_time, Array(grid_data!(only(s.state))))
                end
                run!(reference; stop_iteration=7, progress=false, callbacks=[(1, record_step)])
                @test maximum(abs, history[7][2] .- history[1][2]) > 0.01f0
            finally
                close(only(reference.state).dist)
            end

            first_run = heat_solver(initial)
            try
                add_checkpointer!(first_run, Checkpointer(path; interval=2))
                for stop_iteration in (2, 5)
                    run!(first_run; stop_iteration, progress=false)
                    @test readdir(dir) == ["heat.nc"]
                end
            finally
                close(only(first_run.state).dist)
            end

            resumed = heat_solver(-7f0)
            try
                add_checkpointer!(resumed, Checkpointer(path; interval=2))
                iterations = Int[]
                function compare_step(s)
                    push!(iterations, s.iteration)
                    expected_time, expected_grid = history[s.iteration]
                    @test s.sim_time == expected_time
                    @test Array(grid_data!(only(s.state))) ≈ expected_grid atol=4f-6 rtol=4f-6
                end
                run!(resumed; pickup=true, stop_iteration=7, progress=false, callbacks=[(1, compare_step)])
                @test iterations == [5, 6, 7]
                @test resumed.iteration == 7
                @test Tarang.architecture(grid_data!(only(resumed.state))) == arch
                @test readdir(dir) == ["heat.nc"]
                # The most recent scheduled write was at step 6.
                run!(resumed; pickup=true, stop_iteration=6, progress=false)
                @test resumed.iteration == 6
                compare_step(resumed)
            finally
                close(only(resumed.state).dist)
            end
        end
    end
end

function check_float32_device_paths(arch)
    @testset "Float32-only device paths" begin
        @testset "Forcing phases in half precision" begin
            f = StochasticForcing(; field_size=(8,), k_forcing=2, dtype=Float16,
                                  architecture=arch, rng=MersenneTwister(17))
            values = Array(generate_forcing!(f, 0.0))
            phases = Array(f.random_phases)
            @test all(isfinite, values)
            @test any(!iszero, values)
            @test all(p -> 0 <= p <= Float16(2π), phases)
            @test !allequal(phases)
        end

        @testset "Temporal filter precision follows device prototype" begin
            ref = on_architecture(arch, ones(Float32, 4, 4))
            avg = ExponentialMean(size(ref); array_like=ref)
            @test eltype(Tarang.update!(avg, ref, 0.1)) === Float32
            gql = GQLDecomposition(size(ref), (2π,2π); Λ=1, array_like=ref)
            @test eltype(gql.f_large) === ComplexF32
            velocity = on_architecture(arch, ones(Float32, 4, 4, 2))
            for interpolate in (nothing, (u, ξ) -> u)
                lag = LagrangianFilter(size(ref); filter_type=:exponential, array_like=ref)
                mean_u = update_displacement!(lag, velocity, 0.1; interpolate_fn=interpolate)
                @test all(==(0.05f0), Array(mean_u))
            end
        end

        @testset "AdvectiveCFL on a Fourier–Chebyshev grid" begin
            dom = ChannelDomain(8, 9; arch, dtype=Float32, Lx=2.0, Lz=1.0)
            try
                velocity = VectorField(dom, "u")
                for c in velocity.components
                    fill!(grid_data!(c), 1f0)
                end
                freq = evaluate(Tarang.AdvectiveCFL(velocity, dom.dist.coordsys), :g)
                expected = [4 + 18 / (π * sinpi((j - 0.5)/9)) for i in 1:8, j in 1:9]
                @test Array(grid_data!(freq)) ≈ expected rtol=2f-6
            finally
                close(dom.dist)
            end
        end

        @testset "vorticity-streamfunction constraint refresh" begin
            # u - skew(grad(psi)) = 0 is refreshed in coefficient space with a sign flip.
            res = map((arch, CPU())) do a
                coords = CartesianCoordinates("x", "y")
                dist = Distributor(coords; dtype=Float32, device=a, comm=Tarang.MPI.COMM_SELF)
                try
                    xb = RealFourier(coords["x"]; size=16, bounds=(0.0, 2π), dealias=3/2)
                    yb = RealFourier(coords["y"]; size=16, bounds=(0.0, 2π), dealias=3/2)
                    dom = Domain(dist, (xb, yb))
                    q, psi, u = ScalarField(dom, "q"), ScalarField(dom, "psi"), VectorField(dom, "u")
                    tau = ScalarField(dist, "tau", (), Float32)
                    prob = InitialValueProblem([q, psi, u, tau])
                    add_parameters!(prob; nu=1e-3)
                    add_equation!(prob, "∂t(q) - nu*Δ(q) = -u⋅∇(q)")
                    add_equation!(prob, "Δ(psi) + tau - q = 0")
                    add_equation!(prob, "u - skew(grad(psi)) = 0")
                    add_bc!(prob, "integ(psi) = 0")
                    set!(q, (x, y) -> sin(2x) * cos(3y) + cos(x))
                    s = InitialValueSolver(prob, SBDF2(); dt=1e-2)
                    for _ in 1:3
                        step!(s)
                    end
                    _f32_host(grid_data!(u.components[1]))
                finally
                    close(dist)
                end
            end
            @test _f32_relerr(res[1], res[2]) < 1e-4
        end

        @testset "Scaled volume quadrature and view reductions" begin
            _f32_on_both(arch) do dist, dom, velocity
                q = ScalarField(dom, "q")
                problem = InitialValueProblem([q])
                add_equation!(problem, "dt(q) = 0")
                flow = GlobalFlowProperty(InitialValueSolver(problem, RK222()))
                add_property!(flow, q, "q")
                set_scales!(q, (1.5, 2))
                fill!(grid_data!(q), 1f0)
                @test volume_integral(flow, "q") ≈ Float32((2π)^2)
                @test volume_average(flow, "q") ≈ 1f0
                selection = view(on_architecture(dist.architecture, Float32[-100,3,4,200]), 2:3)
                @test (global_min(dist, selection), global_max(dist, selection), global_sum(dist, selection)) == (3,4,7)
            end
        end

        @testset "CFL timestep" begin
            dts = _f32_on_both(arch) do dist, dom, u
                q = ScalarField(dom, "q")
                prob = InitialValueProblem([q])
                add_equation!(prob, "dt(q) = 0")
                cfl = CFL(InitialValueSolver(prob, RK222(); dt=0.1); initial_dt=0.1, cadence=1,
                          safety=0.5, max_dt=1.0)
                add_velocity!(cfl, u)
                compute_timestep(cfl)
            end
            @test dts[1] ≈ dts[2] rtol=1e-5
        end

        @testset "spectra and flow diagnostics" begin
            for name in (:power_spectrum, :energy_spectrum, :enstrophy_spectrum)
                spectra = _f32_on_both(arch) do dist, dom, u
                    name === :power_spectrum ? power_spectrum(u.components[1]) :
                    name === :energy_spectrum ? energy_spectrum(u) : enstrophy_spectrum(u)
                end
                values = map(s -> hasproperty(s, :power) ? s.power : s.spectrum, spectra)
                @test _f32_relerr(values[1], values[2]) < 1e-4
            end
            for diagnostic in (streamfunction, kinetic_energy, enstrophy, u -> energy_dissipation_rate(u, 1e-3))
                fields = _f32_on_both(arch) do dist, dom, u
                    _f32_host(grid_data!(diagnostic(u)))
                end
                @test _f32_relerr(fields[1], fields[2]) < 1e-4
            end
        end

        @testset "field writes, fills and scalar arithmetic" begin
            dist, dom, u = _f32_velocity(arch)
            try
                q = ScalarField(dom, "q")
                fill_random!(q, "g")                                   # unseeded: backend RNG
                fill_random!(q, "g"; seed=3, reproducible=false)
                fill_random!(q, "g"; seed=3, distribution="uniform", reproducible=false)
                @test all(x -> -1 <= x <= 1, _f32_host(grid_data!(q)))
                set!(q, 1.5)
                @test all(==(1.5f0), _f32_host(grid_data!(q)))
                doubled = q * 2.0   # Julia promotion, narrowed where the device has no Float64
                @test doubled.dtype === (Tarang._device_supports_float64(arch) ? Float64 : Float32)
                @test all(==(3), _f32_host(grid_data!(doubled)))
                g = Tarang.get_grid_coordinates(dom; on_device=false)
                host = [sin(x) * cos(y) for x in g["x"], y in g["y"]]   # Float64 host data
                q["g"] = host
                @test _f32_host(grid_data!(q)) ≈ Float32.(host)
                @test Tarang.architecture(get_grid_data(q)) == arch
                buffer = similar(get_grid_data(q))
                Tarang.vectorized_axpy!(buffer, 2.0, get_grid_data(q), get_grid_data(q))
                @test _f32_host(buffer) ≈ 3 .* Float32.(host)
            finally
                close(dist)
            end
        end

        @testset "integration on Fourier × Chebyshev" begin
            coords = CartesianCoordinates("x", "z")
            dist = Distributor(coords; dtype=Float32, device=arch, comm=Tarang.MPI.COMM_SELF)
            try
                xb = RealFourier(coords["x"]; size=16, bounds=(0.0, 2π))
                zb = ChebyshevT(coords["z"]; size=17, bounds=(-1.0, 2.0))
                u = ScalarField(Domain(dist, (xb, zb)), "u")
                set!(u, (x, z) -> sin(2x) * z^3 + cos(x) * z + 1)
                @test evaluate(Tarang.integrate(u, coords)) ≈ 6π rtol=1e-5
                line = evaluate(Tarang.integrate(u, coords["z"]))
                @test line.dtype === Float32
                @test Tarang.architecture(get_grid_data(line)) == arch
            finally
                close(dist)
            end
        end

        @testset "deterministic forcing written with Float64 constants" begin
            forced = _f32_on_both(arch) do dist, dom, u
                q = ScalarField(dom, "q")
                set!(q, 0f0)
                f = DeterministicForcing((x, y, t, p) -> p[:A] .* sin.(x) .* cos.(y) .* cos(p[:ω] * t),
                                         (16, 16); parameters=Dict(:A => 0.1, :ω => 2.0),
                                         architecture=dist.architecture)
                prob = InitialValueProblem([q])
                add_equation!(prob, "dt(q) = 0")
                add_stochastic_forcing!(prob, :q, f)
                s = InitialValueSolver(prob, RK222(); dt=0.01)
                for _ in 1:3
                    step!(s)
                end
                _f32_host(grid_data!(q))
            end
            @test maximum(abs, forced[2]) > 0
            @test _f32_relerr(forced[1], forced[2]) < 1e-5
        end

        @testset "Nyquist pressure mode of an even-Nx channel" begin
            # The CPU factors this mode with sparse QR. The GPU pins the free unknown
            # and must reach the same fields to single-precision accuracy.
            for ts in (RK222(), SBDF2())
                reference = _f32_rayleigh_benard(CPU(), Float64; Nx=16, ts)
                device = _f32_rayleigh_benard(arch, Float32; Nx=16, ts)
                @test _f32_relerr(device.b, reference.b) < 1e-4
                @test _f32_relerr(device.uz, reference.uz) < 1e-2
            end
        end
    end
end

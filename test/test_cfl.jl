using Test
using Tarang

@testset "CFL rejects nonfinite inputs before updating the timestep" begin
    domain = PeriodicDomain(8)
    u = VectorField(domain, "u")
    problem = InitialValueProblem([u])
    add_equation!(problem, "dt(u) = 0")
    solver = InitialValueSolver(problem, RK111())
    for value in (NaN, Inf, -Inf)
        cfl = CFL(solver; initial_dt=0.1)
        add_velocity!(cfl, u)
        set!(u[1], 1.)
        grid_data!(u[1])[2] = value
        @test_throws DomainError compute_timestep(cfl)
        @test cfl.current_dt == 0.1
        diffusion = CFL(solver; initial_dt=0.1)
        add_diffusivity!(diffusion, [0.1, value]; domain)
        @test_throws DomainError compute_timestep(diffusion)
    end
end

@testset "CFL Fourier domain" begin
    for N in (16, 32), L in (1.0, 2.0), safety in (0.2, 0.4), velocity_mag in (0.5, 3.0)
        coords = CartesianCoordinates("x")
        dist = Distributor(coords; dtype=Float64)

        x_coord = coords["x"]
        xb = RealFourier(x_coord; size=N, bounds=(0.0, L), dtype=Float64)

        u = VectorField(dist, coords, "u", (xb,), Float64)
        Tarang.ensure_layout!(u.components[1], :g)
        fill!(Tarang.get_grid_data(u.components[1]), velocity_mag)

        problem = InitialValueProblem([u]; namespace=Dict("u" => u))
        Tarang.add_equation!(problem, "∂t(u) = 0")

        solver = InitialValueSolver(problem, RK111(); device="cpu")
        cfl = CFL(solver; initial_dt=1.0, safety=safety, cadence=1)
        Tarang.add_velocity!(cfl, u)

        dt = Tarang.compute_timestep(cfl)

        @test isempty(cfl.diffusivities)
        expected_dt = safety * (L / N) / abs(velocity_mag)

        @test isapprox(dt, expected_dt; rtol=1e-6)
    end
end

@testset "CFL multi-dimensional advective frequency" begin
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords; dtype=Float64)

    x_coord = coords["x"]
    y_coord = coords["y"]
    xb = RealFourier(x_coord; size=16, bounds=(0.0, 1.0), dtype=Float64)
    yb = RealFourier(y_coord; size=16, bounds=(0.0, 1.0), dtype=Float64)

    u = VectorField(dist, coords, "u", (xb, yb), Float64)
    Tarang.ensure_layout!(u.components[1], :g)
    Tarang.ensure_layout!(u.components[2], :g)
    fill!(Tarang.get_grid_data(u.components[1]), 1.0)
    fill!(Tarang.get_grid_data(u.components[2]), 1.0)

    problem = InitialValueProblem([u]; namespace=Dict("u" => u))
    Tarang.add_equation!(problem, "∂t(u) = 0")

    safety = 0.5
    solver = InitialValueSolver(problem, RK111(); device="cpu")
    cfl = CFL(solver; initial_dt=1.0, safety=safety, cadence=1)
    Tarang.add_velocity!(cfl, u)

    dt = Tarang.compute_timestep(cfl)

    dx, dy = Tarang.grid_spacing(u.domain)
    expected_dt = safety / (1.0 / dx + 1.0 / dy)

    @test isapprox(dt, expected_dt; rtol=1e-6)
end

@testset "CFL uses the minimum polynomial node spacing" begin
    coords = CartesianCoordinates("z")
    dist = Distributor(coords; dtype=Float64)
    for basis_type in (Legendre, ChebyshevU, ChebyshevV)
        basis = basis_type(coords["z"]; size=32, bounds=(-1.0, 1.0))
        u = VectorField(dist, coords, "u", (basis,), Float64)
        fill!(grid_data!(only(u.components)), 1.0)
        problem = InitialValueProblem([u])
        add_equation!(problem, "dt(u) = 0")
        cfl = CFL(InitialValueSolver(problem, RK111()); initial_dt=1.0, safety=0.5)
        add_velocity!(cfl, u)
        spacing = minimum(diff(vec(Tarang.local_grid(basis, dist, 1))))
        @test only(Tarang.grid_spacing(u.domain)) ≈ spacing
        if basis isa Legendre
            frequency = evaluate(advective_cfl(u, coords))
            @test grid_data!(frequency) ≈ fill(inv(spacing), 32)
        end
        @test compute_timestep(cfl) ≈ 0.5 * spacing
    end
end

@testset "CFL tracks anisotropic changes to the velocity grid" begin
    domain = PeriodicDomain(8, 8)
    u = ScalarField(domain, "u")
    v = VectorField(domain, "v")
    set!(v[1], 1)
    set!(v[2], 2)
    p = InitialValueProblem([u])
    add_equation!(p, "dt(u) = 0")
    cfl = CFL(InitialValueSolver(p, RK111()); safety=1.0, threshold=0.0)
    add_velocity!(cfl, v)
    for scales in ((1., 1.), (2., 1.5), (0.75, 1.))
        set_scales!(v, scales)
        nx, ny = size(v[1]["g"])
        @test compute_timestep(cfl) ≈ 2π / (nx + 2ny)
    end
end

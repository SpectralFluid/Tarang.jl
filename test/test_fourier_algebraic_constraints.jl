using Test
using Tarang

@testset "An indexed scalar in an algebraic diagnostic samples the physical grid" begin
    domain = PeriodicDomain(8)
    u, p = ScalarField(domain, "u"), ScalarField(domain, "p")
    set!(u, x -> cos(x))
    problem = InitialValueProblem([u, p])
    add_equation!(problem, "dt(u) = 0")
    add_equation!(problem, "p = u[1]")
    solver = InitialValueSolver(problem, RK111(); dt=0.1)
    output = NetCDFFileHandler(joinpath(mktempdir(), "samples"), u.dist, Dict("p"=>p))
    add_task!(output, p; name="p")
    Tarang.process!(output, solver)
    @test all(≈(1.), Tarang.group_ncread(current_file(output), "vars", "p"))
    close(output)
    expr = Tarang.parse_expression("u[2]", problem.namespace)
    @test evaluate(expr, :c) ≈ cos(2π/8)
end

@testset "Array parameters denote physical grid samples in algebraic equations" begin
    for T in (Float64, ComplexF64)
        domain = PeriodicDomain(8; dtype=T)
        u, p = ScalarField(domain, "u"), ScalarField(domain, "p")
        x = (0:7) .* (2π/8)
        f = T <: Real ? 1 .+ cos.(x) : exp.(im .* x)
        problem = InitialValueProblem([u, p])
        add_parameters!(problem; f)
        add_equation!(problem, "dt(u) = 0")
        add_equation!(problem, "p = f")
        solver = InitialValueSolver(problem, RK111(); dt=0.1)
        output = NetCDFFileHandler(joinpath(mktempdir(), "samples"), u.dist, Dict("p" => p))
        add_task!(output, p; name="p")
        Tarang.process!(output, solver)
        close(output)
        @test grid_data!(p) ≈ f
        f .*= 2
        step!(solver)
        @test grid_data!(p) ≈ f
        @test_throws DimensionMismatch Tarang.evaluate_solver_expression(f[1:5], [u,p]; template=p, layout=:c)
    end
end

@testset "Global implicit stages impose samples of the stage state" begin
    for ts in (RK111(), RK222(), CNAB2())
        domain = PeriodicDomain(8)
        u, p = ScalarField(domain, "u"), ScalarField(domain, "p")
        set!(u, cos)
        problem = InitialValueProblem([u,p])
        add_equation!(problem, "dt(u) = 1")
        add_equation!(problem, "p = u[1]")
        solver = InitialValueSolver(problem, ts; dt=0.1)
        for _ in 1:2
            step!(solver)
            @test all(≈(1 + solver.sim_time), grid_data!(p))
        end
    end
    for T in (Float64, ComplexF64), ts in (RK111(), CNAB1())
        domain = PeriodicDomain(8; dtype=T)
        u, p = ScalarField(domain, "u"), ScalarField(domain, "p")
        set!(u, T <: Real ? cos : x -> cis(x))
        original = copy(grid_data!(u))
        problem = InitialValueProblem([u,p])
        add_equation!(problem, "dt(u) + p = 0")
        add_equation!(problem, "p = u[2]")
        solver = InitialValueSolver(problem, ts; dt=0.1)
        step!(solver)
        expected = ts isa RK111 ? original[2] / 1.1 : original[2] * (0.95/1.05)
        @test grid_data!(u) ≈ original .+ (expected - original[2])
        @test all(≈(expected), grid_data!(p))
    end
end

@testset "2D Fourier streamfunction velocity algebraic solve" begin
    Nx, Ny = 16, 16
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords; dtype=Float64, device=CPU())
    xbasis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, 2pi), dealias=3/2)
    ybasis = RealFourier(coords["y"]; size=Ny, bounds=(0.0, 2pi), dealias=3/2)
    domain = Domain(dist, (xbasis, ybasis))

    psi = ScalarField(domain, "psi")
    u = VectorField(domain, "u")

    problem = InitialValueProblem([psi, u])
    add_equation!(problem, "∂t(psi) = 0")
    add_equation!(problem, "u - skew(grad(psi)) = 0")

    solver = InitialValueSolver(problem, SBDF1(); dt=1e-3)

    x = Tarang.get_grid_coordinates(domain; on_device=false)["x"]
    y = Tarang.get_grid_coordinates(domain; on_device=false)["y"]
    psi["g"] = sin.(x) .* cos.(y')

    step!(solver, 1e-3)

    ensure_layout!(u.components[1], :g)
    ensure_layout!(u.components[2], :g)

    expected_ux = sin.(x) .* sin.(y')
    expected_uy = cos.(x) .* cos.(y')

    @test get_grid_data(u.components[1]) ≈ expected_ux atol=1e-10
    @test get_grid_data(u.components[2]) ≈ expected_uy atol=1e-10
end

@testset "Serial lazy RHS refreshes algebraic state before nonlinear RHS" begin
    Nx, Ny = 16, 16
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords; dtype=Float64, device=CPU())
    xbasis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, 2pi), dealias=3/2)
    ybasis = RealFourier(coords["y"]; size=Ny, bounds=(0.0, 2pi), dealias=3/2)
    domain = Domain(dist, (xbasis, ybasis))

    q = ScalarField(domain, "q")
    psi = ScalarField(domain, "psi")
    u = VectorField(domain, "u")
    tau_psi = ScalarField(dist, "tau_psi", (), Float64)

    problem = InitialValueProblem([q, psi, u, tau_psi])
    add_equation!(problem, "∂t(q) = -u⋅∇(q)")
    add_equation!(problem, "Δ(psi) + tau_psi - q = 0")
    add_equation!(problem, "u - skew(grad(psi)) = 0")
    add_bc!(problem, "integ(psi) = 0")

    solver = InitialValueSolver(problem, SBDF1(); dt=1e-3)
    @test solver.rhs_plan !== nothing
    @test solver.rhs_plan.is_compiled

    x = Tarang.get_grid_coordinates(domain; on_device=false)["x"]
    y = Tarang.get_grid_coordinates(domain; on_device=false)["y"]
    q["g"] = sin.(x) .* cos.(y') .+ 0.25 .* cos.(2 .* x) .* sin.(y')

    rhs = Tarang.evaluate_rhs(solver, solver.state, 0.0)[1]
    ensure_layout!(rhs, :g)
    ensure_layout!(u.components[1], :g)
    ensure_layout!(u.components[2], :g)

    @test maximum(abs.(get_grid_data(u.components[1]))) > 1e-6
    @test maximum(abs.(get_grid_data(u.components[2]))) > 1e-6
    @test maximum(abs.(get_grid_data(rhs))) > 1e-6
end

@testset "Initial diagnostic output uses physical constants and complex weights" begin
    for (dtype, equation, expected) in (
        (Float64, "p = 1/(1+u)", x -> 1 / (1 + 0.25cos(x))),
        (Float64, "p = (1+u)^2", x -> (1 + 0.25cos(x))^2),
        (ComplexF64, "p = c*u", x -> im * 0.25cos(x)))
        domain = PeriodicDomain(8; dtype)
        u, p = ScalarField(domain, "u"), ScalarField(domain, "p")
        set!(u, x -> 0.25cos(x))
        problem = InitialValueProblem([u, p])
        add_parameters!(problem; c=im)
        add_equation!(problem, "dt(u) = 0")
        add_equation!(problem, equation)
        solver = InitialValueSolver(problem, RK111())
        handler = NetCDFFileHandler(joinpath(mktempdir(), "initial"), u.dist, Dict("p" => p))
        add_task!(handler, p; name="p")
        @test Tarang.process!(handler, solver)
        data = Tarang.group_ncread(current_file(handler), "vars", "p")
        values = dtype <: Complex ? complex.(data[1, 1, :], data[1, 2, :]) : data[1, :]
        @test values ≈ expected.((0:7) .* (2π/8)) atol=1e-12
        close(handler)
    end
end

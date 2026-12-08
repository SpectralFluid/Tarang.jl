using Test
using Tarang

@testset "Field squares honor Fourier dealiasing" begin
    for dealias in (1.0, 1.5)
        domain = PeriodicDomain(12; dealias)
        u = ScalarField(domain, "u")
        set!(u, x -> cos(5x))
        initial = copy(u["g"])
        # The square has only modes 0 and 10. On the base grid mode 10 folds to 2.
        expected = dealias == 1 ? initial.^2 : fill(0.5, 12)
        @test evaluate(Power(u, 2))["g"] ≈ expected atol=1e-12

        problem = InitialValueProblem([u])
        add_equation!(problem, "dt(u) = u^2")
        solver = InitialValueSolver(problem, RK111(); dt=0.01)
        @test solver.rhs_plan.is_compiled
        step!(solver)
        @test u["g"] ≈ initial .+ solver.dt .* expected atol=1e-12
    end
end

@testset "Lazy RHS preserves complex singleton parameters" begin
    coords = CartesianCoordinates("x")
    dist = Distributor(coords; dtype=ComplexF64, device=CPU())
    basis = ComplexFourier(coords["x"]; size=8, bounds=(0.0, 2pi))
    out = ScalarField(Domain(dist, (basis,)), "out")
    parameter = ScalarField(dist, "parameter", (), ComplexF64)
    Tarang.set_grid_data!(parameter, ComplexF64[1im])
    expr = Tarang.translate_to_lazy(parameter, [out]; target=out)
    @test expr isa Tarang.LazyParamField
    workspace = Tarang.LazyWorkspace()

    for value in (1im, 2 + 3im, 4 + 0im)
        Tarang.grid_data!(parameter) .= value
        Tarang.evaluate_lazy!(out, expr, [out], workspace)
        @test Tarang.grid_data!(out) == fill(ComplexF64(value), 8)
    end
end

@testset "Lazy RHS Fourier differentiation" begin
    @testset "second RealFourier axis uses FFT wavenumber ordering" begin
        N = 32
        coords = CartesianCoordinates("x", "y")
        dist = Distributor(coords; dtype=Float64, device=CPU())
        xbasis = RealFourier(coords["x"]; size=N, bounds=(0.0, 2pi), dealias=3/2)
        ybasis = RealFourier(coords["y"]; size=N, bounds=(0.0, 2pi), dealias=3/2)
        domain = Domain(dist, (xbasis, ybasis))

        q = ScalarField(domain, "q")
        problem = InitialValueProblem([q])
        add_equation!(problem, "∂t(q) = d(q,y)")
        solver = InitialValueSolver(problem, SBDF1(); dt=1e-3)

        @test solver.rhs_plan !== nothing
        @test solver.rhs_plan.is_compiled

        mesh = Tarang.create_meshgrid(domain)
        x, y = mesh["x"], mesh["y"]
        q["g"] = @. sin(3 * x - 5 * y)

        rhs = Tarang.evaluate_rhs(solver, solver.state, 0.0)[1]
        ensure_layout!(rhs, :g)

        expected = @. -5 * cos(3 * x - 5 * y)
        @test get_grid_data(rhs) ≈ expected atol=1e-10 rtol=1e-10
    end

    @testset "fractional hyperlaplacian compiles on an explicit RHS" begin
        N = 16
        ν = 2e-5
        coords = CartesianCoordinates("x", "y")
        dist = Distributor(coords; dtype=Float64, device=CPU())
        xbasis = RealFourier(coords["x"]; size=N, bounds=(0.0, 2π))
        ybasis = RealFourier(coords["y"]; size=N, bounds=(0.0, 2π))
        domain = Domain(dist, (xbasis, ybasis))

        q = ScalarField(domain, "q")
        mesh = Tarang.create_meshgrid(domain)
        x, y = mesh["x"], mesh["y"]
        q["g"] = @. sin(2x - 3y)

        problem = InitialValueProblem([q])
        add_parameters!(problem; ν)
        add_equation!(problem, "∂t(q) = -ν*Δ⁴(q)")
        solver = InitialValueSolver(problem, RK222(); dt=1e-3)

        @test solver.rhs_plan !== nothing
        @test solver.rhs_plan.is_compiled

        rhs = Tarang.evaluate_rhs(solver, solver.state, 0.0)[1]
        ensure_layout!(rhs, :g)
        expected = @. -ν * (2^2 + 3^2)^4 * sin(2x - 3y)
        @test get_grid_data(rhs) ≈ expected atol=1e-9 rtol=1e-10
    end

    @testset "fractional wavenumber cache distinguishes domain bounds" begin
        N = 16
        coords = CartesianCoordinates("x")
        dist = Distributor(coords; dtype=Float64, device=CPU())

        # Populate the cache with the same array shape/backend but a different
        # physical period before constructing the actual regression case.
        reference_basis = RealFourier(coords["x"]; size=N, bounds=(0.0, 2π))
        reference_domain = Domain(dist, (reference_basis,))
        reference_q = ScalarField(reference_domain, "reference_q")
        reference_x = Tarang.create_meshgrid(reference_domain)["x"]
        reference_q["g"] = sin.(reference_x)
        reference_problem = InitialValueProblem([reference_q])
        add_equation!(reference_problem, "∂t(reference_q) = -Δ⁴(reference_q)")
        reference_solver = InitialValueSolver(reference_problem, RK222(); dt=1e-3)
        Tarang.evaluate_rhs(reference_solver, reference_solver.state, 0.0)

        basis = RealFourier(coords["x"]; size=N, bounds=(0.0, 4π))
        domain = Domain(dist, (basis,))
        q = ScalarField(domain, "q")
        x = Tarang.create_meshgrid(domain)["x"]
        q["g"] = sin.(x)

        problem = InitialValueProblem([q])
        add_equation!(problem, "∂t(q) = -Δ⁴(q)")
        solver = InitialValueSolver(problem, RK222(); dt=1e-3)
        @test solver.rhs_plan.is_compiled

        rhs = Tarang.evaluate_rhs(solver, solver.state, 0.0)[1]
        ensure_layout!(rhs, :g)
        @test get_grid_data(rhs) ≈ .-sin.(x) atol=1e-9 rtol=1e-10
    end
end

@testset "Copied fields and indexed parameters in explicit equations" begin
    u = ScalarField(PeriodicDomain(8), "u")
    set!(u, 2)
    source = copy(u)
    set!(u, 0)
    p = InitialValueProblem([u])
    add_parameters!(p; source)
    add_equation!(p, "dt(u) = source")
    s = InitialValueSolver(p, RK111(); dt=0.1)
    @test s.rhs_plan.is_compiled
    step!(s)
    @test u["g"] ≈ fill(0.2, 8)
    @test source["g"] == fill(2.0, 8)

    for forcing in (source, [3.0, 2.0])
        set!(u, 0)
        p = InitialValueProblem([u])
        add_parameters!(p; f=forcing)
        add_equation!(p, "dt(u) = f[2]")
        s = InitialValueSolver(p, RK111(); dt=0.1)
        step!(s)
        @test u["g"] ≈ fill(0.2, 8)
    end
end

@testset "RHS fields and timestep matrices use the working grid" begin
    for layout in (:g, :c)
        u = ScalarField(PeriodicDomain(8), "u")
        set!(u, 2)
        ensure_layout!(u, layout)
        set_scales!(u, 1.5)
        p = InitialValueProblem([u])
        add_equation!(p, "dt(u) = u^2")
        solver = InitialValueSolver(p, RK111(); dt=0.1)
        rhs = only(Tarang.evaluate_rhs(solver, solver.state, 0.0))
        @test rhs["g"] ≈ fill(4.0, 12)
        step!(solver)
        @test u["g"] ≈ fill(2.4, 12)
        step!(solver)
        @test u["g"] ≈ fill(2.976, 12)
        @test u.scales == (1.5,)
    end

    for ts in (RK111(), SBDF1())
        domain = ChannelDomain(8, 8; Lx=2π, Lz=2)
        u = ScalarField(domain, "u")
        set_scales!(u, (1.5, 1.25))
        set!(u, (x, z) -> sin(5x))
        initial = copy(u["g"])
        p = InitialValueProblem([u])
        equation = ts isa RK111 ? "dt(u) = u" : "dt(u) - d(d(u,x),x) = 0"
        add_equation!(p, equation)
        solver = InitialValueSolver(p, ts; dt=0.01)
        step!(solver)
        factor = ts isa RK111 ? 1.01 : inv(1 + 0.01 * 5^2)
        @test u["g"] ≈ factor .* initial atol=1e-12
    end

    # Mode five exists only on the refined grid of this base-eight field.
    u = ScalarField(PeriodicDomain(8), "u")
    set_scales!(u, 1.5)
    set!(u, x -> sin(5x))
    p = InitialValueProblem([u])
    add_equation!(p, "dt(u) = d(u,x)")
    solver = InitialValueSolver(p, RK111(); dt=0.01)
    x = (0:11) .* (2π/12)
    step!(solver)
    @test u["g"] ≈ sin.(5x) .+ 0.05 .* cos.(5x) atol=1e-12
end

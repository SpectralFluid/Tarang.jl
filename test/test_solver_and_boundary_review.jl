using Test
using Tarang

@testset "Equation forcing and algebraic constraints" begin
    coords = CartesianCoordinates("x", "z")
    dist = Distributor(coords; dtype=Float64)
    xb = RealFourier(coords["x"]; size=8, bounds=(0., 2π))
    zb = ChebyshevT(coords["z"]; size=12, bounds=(0., 1.))
    domain = Domain(dist, (xb, zb))

    @testset "mixed vector and scalar forcing" begin
        u, f = VectorField(domain, "u"), VectorField(domain, "f")
        q, g = ScalarField(domain, "q"), ScalarField(domain, "g")
        t1, t2 = (ScalarField(dist, n, (xb,), Float64) for n in ("t1", "t2"))
        set!(f.components[1], (x,z) -> 1 + sin(x))
        set!(f.components[2], (x,z) -> 3 + cos(x))
        set!(g, -2.)
        problem = LinearBoundaryValueProblem([u,q,t1,t2])
        lift_basis = derivative_basis(zb, 2)
        add_parameters!(problem; f, g, l1=lift(t1,lift_basis,-1), l2=lift(t2,lift_basis,-2))
        add_equation!(problem, "u = f")
        add_equation!(problem, "lap(q) + l1 + l2 = g")
        add_equation!(problem, "q(z=0) = 0")
        add_equation!(problem, "q(z=1) = 0")
        solve!(BoundaryValueSolver(problem))
        for (a,b) in zip(u.components, f.components)
            @test grid_data!(a) ≈ grid_data!(b)
        end
        set!(g, (x,z) -> z*(1-z))
        @test grid_data!(q) ≈ grid_data!(g)
    end

    @testset "full-field stage constraint" begin
        for rhs in ("1", "f"), batched in (false, true)
            u, q, f = (ScalarField(domain, n) for n in ("u", "q", "f"))
            set!(f, (x,z) -> 1 + cos(x)*z)
            expected = rhs == "1" ? ones(size(grid_data!(f))) : copy(grid_data!(f))
            grid_data!(q) .= expected
            problem = InitialValueProblem([u,q])
            add_parameters!(problem; f)
            add_equation!(problem, "dt(u) + u - q = 0")
            add_equation!(problem, "q = " * rhs)
            solver = InitialValueSolver(problem, RK222(); dt=0.1, batched_modes=batched)
            step!(solver)
            @test grid_data!(q) ≈ expected
            @test grid_data!(u) ≈ 0.09519953635866225 .* expected
        end
    end


end

@testset "Fixed simulation-time callback cadence" begin
    u = ScalarField(PeriodicDomain(8),"u")
    p = InitialValueProblem([u])
    add_equation!(p, "dt(u) = 0")
    solver = InitialValueSolver(p,RK111(); dt=0.1)
    calls = Int[]
    run!(solver; stop_iteration=10, progress=false, callbacks=[(0.2, s -> push!(calls,s.iteration))])
    @test calls == [2,4,6,8,10]
end

include("solver_surface_cases.jl")
check_solver_surface_cases(CPU())

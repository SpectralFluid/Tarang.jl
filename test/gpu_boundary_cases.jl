function check_steady_boundary(arch; T=Float64, expected_solver=nothing, alloc_bytes=nothing)
    coords = CartesianCoordinates("x", "z")
    dist = Distributor(coords; device=arch, dtype=T, comm=MPI.COMM_SELF)
    try
        xb = RealFourier(coords["x"]; size=8, bounds=(0.0, 2π))
        zb = ChebyshevT(coords["z"]; size=10, bounds=(0.0, 1.0))
        u = ScalarField(Domain(dist, (xb, zb)), "u")
        t1 = ScalarField(dist, "t1", (xb,), T)
        t2 = ScalarField(dist, "t2", (xb,), T)
        db = derivative_basis(zb, 2)
        problem = LinearBoundaryValueProblem([u, t1, t2])
        add_parameters!(problem; l1=lift(t1, db, -1), l2=lift(t2, db, -2))
        add_equation!(problem, "-lap(u) + l1 + l2 = 0")
        add_bc!(problem, "u(z=0) = 1")
        add_bc!(problem, "u(z=1) = 2")
        solver = BoundaryValueSolver(problem; batched_modes=false)
        if expected_solver !== nothing
            @test solver.base.matsolver === expected_solver
            @test_throws ArgumentError BoundaryValueSolver(problem; matsolver=:cuda_sparse)
        end
        solve!(solver)
        z = (1 .- cospi.((0:9) ./ 9)) ./ 2
        values = grid_data!(u)
        @test Tarang.architecture(values) == arch
        @test Array(values) ≈ [1+v for i in 1:8, v in z] atol=max(2e-8, 300eps(T))
        dz = Tarang.evaluate_differentiate(Differentiate(u, coords["z"], 1), :g)
        @test Array(get_grid_data(dz)) ≈ ones(8,10) atol=max(2e-8, 300eps(T))

        initial = T[cospi(i / 4) * sinpi(v) for i in 0:7, v in z]
        ivp = InitialValueProblem([u, t1, t2])
        add_parameters!(ivp; l1=lift(t1, db, -1), l2=lift(t2, db, -2))
        add_equation!(ivp, "dt(u) - 0.2*lap(u) + l1 + l2 = 0")
        add_bc!(ivp, "u(z=0) = 0")
        add_bc!(ivp, "u(z=1) = 0")
        for (ts, batched) in ((RK222(), true), (SBDF2(), false))
            copyto!(grid_data!(u), initial)
            fill!(grid_data!(t1), 0)
            fill!(grid_data!(t2), 0)
            ivs = InitialValueSolver(ivp, ts; dt=0.002, batched_modes=batched)
            for _ in 1:3
                step!(ivs)
            end
            if alloc_bytes !== nothing && ts isa RK222
                Tarang.synchronize(arch)
                before = alloc_bytes()
                step!(ivs)
                Tarang.synchronize(arch)
                @test alloc_bytes() == before
            end
            expected = exp(-0.2 * (1 + π^2) * ivs.sim_time) .* initial
            # SBDF2 starts with a first-order step. Check pointwise solution error.
            @test maximum(abs, Array(grid_data!(u)) .- expected) < 3e-5
        end
    finally
        close(dist)
    end
end

include("solver_surface_cases.jl")
include("periodic_forcing_cases.jl")

function check_device_constraint_cases(arch)
    check_solver_surface_cases(arch)
    check_periodic_steady_forcing(arch)
    T = Tarang._default_field_dtype(arch)
    coords = CartesianCoordinates("x", "z")
    dist = Distributor(coords; dtype=T, device=arch, comm=Tarang.MPI.COMM_SELF)
    x = RealFourier(coords["x"]; size=8, bounds=(0.,2π))
    z = ChebyshevT(coords["z"]; size=8, bounds=(0.,1.))
    dom = Domain(dist, (x,z))
    rtol = 1000eps(T)
    @testset "Coupled full-field constraints" begin
        for target in ("1", "f")
            u, q, f = (ScalarField(dom,n) for n in ("u","q","f"))
            set!(f, (x,z) -> 1+cos(x)*z)
            expected = target == "1" ? ones(T,8,8) : Array(grid_data!(f))
            copyto!(grid_data!(q), expected)
            p = InitialValueProblem([u,q])
            add_parameters!(p; f)
            add_equation!(p,"dt(u) + u - q = 0")
            add_equation!(p,"q = " * target)
            step!(InitialValueSolver(p, RK222(); dt=0.1))
            @test Tarang.is_gpu_array(grid_data!(q))
            @test Array(grid_data!(q)) ≈ expected rtol=rtol
            @test Array(grid_data!(u)) ≈ T(0.09519953635866225) .* expected rtol=rtol
        end
    end
    @testset "Mixed vector and scalar steady forcing" begin
        u, f = VectorField(dom,"u"), VectorField(dom,"f")
        q, g = ScalarField(dom,"q"), ScalarField(dom,"g")
        t1,t2 = (ScalarField(dist,n,(x,),T) for n in ("t1","t2"))
        set!(f.components[1],(x,z)->1+sin(x))
        set!(f.components[2],(x,z)->3+cos(x))
        set!(g,-2)
        p = LinearBoundaryValueProblem([u,q,t1,t2])
        lift_basis = derivative_basis(z,2)
        add_parameters!(p; f,g,l1=lift(t1,lift_basis,-1),l2=lift(t2,lift_basis,-2))
        add_equation!(p,"u = f")
        add_equation!(p,"lap(q) + l1 + l2 = g")
        add_bc!(p,"q(z=0) = 0")
        add_bc!(p,"q(z=1) = 0")
        solve!(BoundaryValueSolver(p))
        set!(g,(x,z)->z*(1-z))
        @test Array(grid_data!(q)) ≈ Array(grid_data!(g)) rtol=rtol
        for (a,b) in zip(u.components, f.components)
            @test Array(grid_data!(a)) ≈ Array(grid_data!(b)) rtol=rtol
        end
    end
    close(dist)
end

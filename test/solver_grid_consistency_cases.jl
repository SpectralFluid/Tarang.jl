# Shared by the CPU suite and the single-device CUDA, AMDGPU and Metal runners.
function check_solver_grid_consistency(arch)
    R = Tarang._default_field_dtype(arch)
    atol = R === Float32 ? 5f-5 : 1e-12
    distributors = Distributor[]
    function periodic(; kwargs...)
        domain = PeriodicDomain(8; device=arch, kwargs...)
        push!(distributors, domain.dist)
        return domain
    end
    function host_grid(f)
        data = grid_data!(f)
        @test Tarang.architecture(data) == arch
        return Array(data)
    end

    try
        @testset "Grid consistency across solver operations" begin
            @testset "First CFL step after refinement" begin
                for via_output in (false, true)
                    u = ScalarField(periodic(), "u")
                    set!(u, cos)
                    p = InitialValueProblem([u])
                    add_equation!(p, "dt(u) = lap(u)")
                    s = InitialValueSolver(p, RK111(); dt=0.001)
                    step!(s)
                    c = CFL(s; initial_dt=1.0, safety=0.5, cadence=2, min_change=0.5)
                    add_diffusivity!(c, 1.0)
                    @test compute_timestep(c) == 1.0
                    @test compute_timestep(c) ≈ 1/16
                    set_scales!(u, 2.0)
                    set!(u, x -> cos(7x))
                    # An output can reassemble the solver before the controller runs.
                    if via_output
                        mktempdir() do dir
                            save_state(s, joinpath(dir, "refined"))
                        end
                        @test compute_timestep(c) ≈ 1/64
                    end
                    run!(s; stop_iteration=2, cfl=c, progress=false)
                    @test s.dt ≈ 1/64
                    @test maximum(abs, host_grid(u)) ≈ 1 - 49/64 atol=atol
                end
            end

            @testset "Scaled products use the retained Fourier modes" begin
                # Alternate working resolutions on the same basis and reuse pool slots.
                for T in (R, Complex{R})
                    u = ScalarField(periodic(; dtype=T), "u")
                    for n in (8, 9, 12, 6, 8, 9, 12, 6, 9, 8)
                        set_scales!(u, n/8)
                        k = (n-1) ÷ 2
                        set!(u, x -> cos(k*x))
                        product = u * u
                        @test product.scales == u.scales
                        @test host_grid(product) ≈ fill(0.5, n) atol=atol
                    end
                end
                for scale in (1.0, 0.99, 1.5)
                    u = ScalarField(periodic(; dealias=1.5), "u")
                    set_scales!(u, scale)
                    n = length(grid_data!(u))
                    k = (n-1) ÷ 2
                    set!(u, x -> cos(k*x))
                    p = InitialValueProblem([u])
                    add_equation!(p, "dt(u) = u^2")
                    s = InitialValueSolver(p, RK111(); dt=0.01)
                    before = host_grid(u)
                    step!(s)
                    @test host_grid(u) ≈ before .+ 0.5*s.dt atol=atol
                end
                u = ScalarField(periodic(; dealias=1), "u")
                set_scales!(u, 1.5)
                set!(u, x -> cos(5x))
                @test host_grid(u*u) ≈ host_grid(u).^2 atol=atol
            end

            @testset "Forcing uses the target's nodes and normalization" begin
                for (n, m) in ((8,8), (9,8), (9,9), (12,12))
                    u = ScalarField(periodic(), "u")
                    set_scales!(u, n/8)
                    set!(u, 0.0)
                    p = InitialValueProblem([u])
                    add_equation!(p, "dt(u) = 0")
                    force = DeterministicForcing((x,t,params) -> 1 .+ sin.(x), (m,); architecture=arch)
                    add_stochastic_forcing!(p, :u, force)
                    s = InitialValueSolver(p, RK111(); dt=0.1)
                    if n == m
                        step!(s)
                        x = (0:n-1) .* (2π/n)
                        @test host_grid(u) ≈ 0.1 .* (1 .+ sin.(x)) atol=atol
                    else
                        @test_throws "target field's local grid size" step!(s)
                        @test s.iteration == 0
                    end
                end
            end

            @testset "An equal rfft length does not ensure a common grid" begin
                for (n, m, equation) in ((8,9,"v - u = 0"), (9,8,"v - u = 0"),
                                         (8,9,"v = u"), (9,8,"v = u"), (9,9,"v - u = 0"))
                    d = periodic()
                    u, v = ScalarField(d, "u"), ScalarField(d, "v")
                    set_scales!(u, n/8)
                    set_scales!(v, m/8)
                    set!(u, 1.0)
                    p = InitialValueProblem([u,v])
                    add_equation!(p, "dt(u) = 0")
                    add_equation!(p, equation)
                    if n == m
                        step!(InitialValueSolver(p, RK111(); dt=0.1))
                        @test host_grid(v) ≈ ones(m) atol=atol
                    else
                        @test_throws "same grid" InitialValueSolver(p, RK111(); dt=0.1)
                    end
                end
            end

            @testset "A reused BVP tracks the Nyquist mode and matrix size" begin
                d = periodic()
                u, f = ScalarField(d, "u"), ScalarField(d, "f")
                p = LinearBoundaryValueProblem([u])
                add_parameters!(p; f)
                add_equation!(p, "u + d(u,x) = f")
                s = BoundaryValueSolver(p)
                for n in (8, 9, 12, 8)
                    set_scales!(u, n/8)
                    set_scales!(f, n/8)
                    k = (n-1) ÷ 2
                    set!(f, x -> cos(k*x) - k*sin(k*x))
                    solve!(s)
                    @test host_grid(u) ≈ cos.(k .* (0:n-1) .* (2π/n)) atol=atol
                end
                set_scales!(u, 9/8)
                @test_throws "same grid" solve!(s)
                set_scales!(f, 9/8)
                solve!(s)
                @test host_grid(u) ≈ cos.(3 .* (0:8) .* (2π/9)) atol=atol
            end

            @testset "A linear BVP requires prescribed forcing" begin
                for rhs in ("1 + 0.5*u", "1 + 0.5*u[1]", "sin(u)")
                    u = ScalarField(periodic(), "u")
                    p = LinearBoundaryValueProblem([u])
                    add_equation!(p, "u - lap(u) = " * rhs)
                    @test_throws "all unknowns on the left" BoundaryValueSolver(p)
                end
                u = ScalarField(periodic(), "u")
                p = LinearBoundaryValueProblem([u])
                add_equation!(p, "0.5*u - lap(u) = 1")
                solve!(BoundaryValueSolver(p))
                @test host_grid(u) ≈ fill(2.0, 8) atol=atol
            end
        end

        @testset "Boundary grids and multistep history" begin
            function heat_problem(scheme; bc="0")
                coords = CartesianCoordinates("x", "z")
                dist = Distributor(coords; device=arch, dtype=R)
                push!(distributors, dist)
                xb = RealFourier(coords["x"]; size=8, bounds=(0.0, 2π))
                zb = ChebyshevT(coords["z"]; size=12, bounds=(0.0, 1.0))
                u = ScalarField(Domain(dist, (xb, zb)), "u")
                a, b = (ScalarField(dist, name, (xb,), R) for name in ("a","b"))
                p = InitialValueProblem([u,a,b])
                lb = derivative_basis(zb, 2)
                add_parameters!(p; l1=lift(a, lb, -1), l2=lift(b, lb, -2))
                add_equation!(p, "dt(u) - lap(u) + l1 + l2 = 0")
                add_bc!(p, "u(z=0) = " * bc)
                add_bc!(p, "u(z=1) = 0")
                set!(u, (x,z) -> cos(x) * sinpi(z))
                return InitialValueSolver(p, scheme; dt=0.001), u, a, b
            end

            @testset "Tangential tau fields survive a restart" begin
                for scheme in (SBDF2(), CNAB2(), RK222())
                    w, u, _, _ = heat_problem(scheme)
                    step!(w)
                    step!(w)
                    mktempdir() do dir
                        path = save_state(w, joinpath(dir, "restart"))
                        r, v, _, _ = heat_problem(scheme)
                        load_state!(r, path)
                        scheme isa RK222 || @test r.timestepper_state !== nothing
                        step!(w)
                        step!(r)
                        @test host_grid(v) ≈ host_grid(u) atol=atol
                    end
                end
            end

            @testset "Resize generated boundary coordinates and retain overrides" begin
                for bc in ("cos(2*x)", "(1+t)*cos(2*x)")
                    s, u, a, b = heat_problem(RK222(); bc)
                    step!(s)
                    set_scales!(u, (1.5, 1.0))
                    set_scales!(a, 1.5)
                    set_scales!(b, 1.5)
                    step!(s)
                    x = (0:11) .* (2π/12)
                    amplitude = occursin("t", bc) ? 1 + s.sim_time : 1.0
                    @test host_grid(u)[:,1] ≈ amplitude .* cos.(2x) atol=atol
                    override = reverse(x)
                    Tarang.add_coordinate_field!(s.problem.bc_manager, "x", override)
                    Tarang._auto_register_coordinate_fields!(s.problem)
                    @test s.problem.bc_manager.coordinate_fields["x"] === override
                end
            end

            function source_problem(kind, strength)
                u = ScalarField(periodic(), "u")
                set!(u, 0.0)
                p = InitialValueProblem([u])
                if kind == :callback
                    add_parameters!(p; source=()->strength)
                    add_equation!(p, "dt(u) = source()")
                elseif kind == :opaque
                    settings = Dict(:strength => strength)
                    add_parameters!(p; source=()->settings[:strength])
                    add_equation!(p, "dt(u) = source()")
                else
                    add_equation!(p, "dt(u) = 0")
                    if kind == :parameter
                        f = DeterministicForcing((x,t,q) -> q[:k] .+ 0 .* x, (8,);
                                                 architecture=arch, parameters=Dict(:k => strength))
                        add_stochastic_forcing!(p, :u, f)
                    elseif kind == :capture
                        f = DeterministicForcing((x,t,q) -> strength .+ 0 .* x, (8,); architecture=arch)
                        add_stochastic_forcing!(p, :u, f)
                    end
                end
                return InitialValueSolver(p, CNAB2(); dt=0.1), u
            end

            @testset "Only matching deterministic sources reuse CNAB2 tendencies" begin
                mktempdir() do dir
                    writer, _ = source_problem(:opaque, 1.0)
                    foreach(_ -> step!(writer), 1:3)
                    path = save_state(writer, joinpath(dir, "opaque"))
                    reader, v = source_problem(:opaque, 0.0)
                    @test_logs (:warn, r"could not be verified") load_state!(reader, path)
                    @test reader.timestepper_state === nothing
                    step!(reader)
                    @test host_grid(v) ≈ fill(0.3, 8) atol=atol
                end
                for kind in (:callback, :capture, :parameter)
                    w, u = source_problem(kind, 1.0)
                    foreach(_ -> step!(w), 1:3)
                    @test host_grid(u) ≈ fill(0.3, 8) atol=atol
                    mktempdir() do dir
                        path = save_state(w, joinpath(dir, "source"))
                        same, v = source_problem(kind, 1.0)
                        load_state!(same, path)
                        @test same.timestepper_state !== nothing
                        step!(same)
                        @test host_grid(v) ≈ fill(0.4, 8) atol=atol
                        for target in (kind == :callback ? (kind,) : (kind, :removed))
                            changed, y = source_problem(target, 0.0)
                            @test_logs (:warn, r"re-seeds") load_state!(changed, path)
                            @test changed.timestepper_state === nothing
                            step!(changed)
                            @test host_grid(y) ≈ fill(0.3, 8) atol=atol
                        end
                    end
                end
            end
        end
    finally
        foreach(close, distributors)
    end
end

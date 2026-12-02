# Shared by the CPU, CUDA, AMDGPU and Metal suites.
function check_solver_surface_cases(arch)
    T = Tarang._default_field_dtype(arch)
    @testset "complex coefficients and static boundary data" begin
        function amplitude(as_field)
            u = ScalarField(PeriodicDomain(8; dtype=Complex{T}, device=arch), "u")
            set!(u, 1)
            problem = InitialValueProblem([u])
            a = as_field ? ScalarField(u.dist, "a", (), Complex{T}) : im
            as_field && Tarang.set_grid_data!(a, Tarang.on_architecture(arch, Complex{T}[im]))
            add_parameters!(problem; a)
            add_equation!(problem, "dt(u) + a*u = 0")
            step!(InitialValueSolver(problem, RK222(); dt=0.1))
            return Array(grid_data!(u))
        end
        @test amplitude(true) ≈ amplitude(false) rtol=100eps(T)
        cz = CartesianCoordinates("z")
        d = Distributor(cz; dtype=Complex{T}, device=arch)
        z = ChebyshevT(cz["z"]; size=8, bounds=(0.,1.))
        u = ScalarField(d, "u", (z,), Complex{T})
        t1, t2 = (ScalarField(d, n, (), Complex{T}) for n in ("t1","t2"))
        problem = LinearBoundaryValueProblem([u,t1,t2])
        lb = derivative_basis(z,2)
        add_parameters!(problem; a=im, l1=lift(t1,lb,-1), l2=lift(t2,lb,-2))
        add_equation!(problem, "lap(u) + l1 + l2 = 0")
        add_equation!(problem, "u(z=0) = a")
        add_equation!(problem, "u(z=1) = a")
        solve!(BoundaryValueSolver(problem))
        @test Array(grid_data!(u)) ≈ fill(im, 8) rtol=100eps(T)
    end

    @testset "Boundary sources see simultaneous fields and stage clocks" begin
        for method in (:Euler, :RK2, :SSPRK3, :RK4)
            boundaries = [BoundarySpec(s,:z,z) for (s,z) in (("a",0.),("b",1.))]
            model = boundary_advection_diffusion_setup(Lx=2π,Ly=2π,Nx=8,Ny=8,
                boundaries=boundaries, velocity_source=PrescribedVelocity(), device=arch, dtype=T)
            for (name, other) in (("a","b"),("b","a"))
                set!(model.fields[name], 0.)
                for component in model.velocities[name].components
                    set!(component, 0.)
                end
                bad_add_source!(model, name, (b, _) -> grid_data!(b.fields[other]) .+ T(b.time))
            end
            bad_step!(model, 0.2; timestepper=method)
            expected = Dict(:Euler=>0., :RK2=>0.02, :SSPRK3=>0.02133333333333334,
                            :RK4=>0.0214)[method]
            @test Tarang.architecture(grid_data!(model.fields["a"])) == arch
            @test Array(grid_data!(model.fields["a"])) ≈ fill(T(expected),8,8)
            @test Array(grid_data!(model.fields["b"])) ≈ fill(T(expected),8,8)
        end
    end

    @testset "QG Runge–Kutta snapshots after coefficient-space edits" begin
        for (method, amplitude) in ((:RK2,1.81), (:RK4,1.809675))
            qg = qg_system_setup(Lx=2π,Ly=2π,H=1.,Nx=4,Ny=4,Nz=6,κ=0.5,α=1.,device=arch, dtype=T)
            for surface in (qg.θ_bot, qg.θ_top)
                set!(surface,(x,y)->cos(x))
                coeff_data!(surface) .*= 2
            end
            qg_step!(qg, 0.2; timestepper=method)
            @test maximum(grid_data!(qg.θ_bot)) ≈ T(amplitude)
            @test maximum(grid_data!(qg.θ_top)) ≈ T(amplitude)
            # The Neumann solution is proportional to sinh(z - 1/2) cos(x).
            @test qg_energy(qg) ≈ amplitude^2 * tanh(0.5) rtol=3e-4
        end
    end
end

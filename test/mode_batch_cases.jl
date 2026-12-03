# Shared channel problems for CPU and CUDA batched-mode comparisons.
# A nonzero lower boundary exercises the inhomogeneous RHS in the batched solve.
function _parity_channel_solver(; nx=16, nz=8, dt=1e-3, bc_low="0",
                                  device=Tarang.CPU(), kwargs...)
    coords = CartesianCoordinates("x", "z")
    dist = Distributor(coords; dtype=Float64, device=device)
    xbasis = RealFourier(coords["x"]; size=nx, bounds=(0.0, 2π), dealias=3 / 2)
    zbasis = ChebyshevT(coords["z"]; size=nz, bounds=(0.0, 1.0))
    domain = Domain(dist, (xbasis, zbasis))

    b = ScalarField(domain, "b")
    tau1 = ScalarField(dist, "tau1", (xbasis,), Float64)
    tau2 = ScalarField(dist, "tau2", (xbasis,), Float64)
    _, ez = unit_vector_fields(coords, dist)
    lift_basis = derivative_basis(zbasis, 1)
    tau_lift(A) = lift(A, lift_basis, -1)
    grad_b = grad(b) + ez * tau_lift(tau1)

    problem = InitialValueProblem([b, tau1, tau2])
    add_parameters!(problem; kappa=0.1, grad_b, tau_lift)
    add_equation!(problem,
                  "∂t(b) - kappa*div(grad_b) + tau_lift(tau2) = -b*∂x(b)")
    add_bc!(problem, "b(z=0) = $bc_low")
    add_bc!(problem, "b(z=1) = 0")
    solver = InitialValueSolver(problem, RK222(); dt, kwargs...)
    return solver, b, tau1, tau2
end

function _seed_parity_ic!(b)
    grid = grid_data!(b)
    # Seed every mode on the host, then copy once to either backend.
    host = [sin(0.3 * sum(Tuple(idx))) + 0.1 * prod(Tuple(idx)) % 1
            for idx in CartesianIndices(grid)]
    copyto!(grid, host)
    return b
end

function _parity_channel_solver_3d(; nx=6, ny=5, nz=8, dt=1e-3, ts=RK222(), bc_low="1 + sin(t)",
                                     device=Tarang.CPU(), kwargs...)
    coords = CartesianCoordinates("x", "y", "z")
    dist = Distributor(coords; dtype=Float64, device=device)
    xbasis = RealFourier(coords["x"]; size=nx, bounds=(0.0, 2π), dealias=3 / 2)
    ybasis = RealFourier(coords["y"]; size=ny, bounds=(0.0, 2π), dealias=3 / 2)
    zbasis = ChebyshevT(coords["z"]; size=nz, bounds=(0.0, 1.0))
    domain = Domain(dist, (xbasis, ybasis, zbasis))

    b = ScalarField(domain, "b")
    tau1 = ScalarField(dist, "tau1", (xbasis, ybasis), Float64)
    tau2 = ScalarField(dist, "tau2", (xbasis, ybasis), Float64)
    _, _, ez = unit_vector_fields(coords, dist)
    lift_basis = derivative_basis(zbasis, 1)
    tau_lift(A) = lift(A, lift_basis, -1)
    grad_b = grad(b) + ez * tau_lift(tau1)

    problem = InitialValueProblem([b, tau1, tau2])
    add_parameters!(problem; kappa=0.1, grad_b, tau_lift)
    add_equation!(problem,
                  "∂t(b) - kappa*div(grad_b) + tau_lift(tau2) = -b*∂x(b)")
    add_bc!(problem, "b(z=0) = $bc_low")
    add_bc!(problem, "b(z=1) = 0")
    solver = InitialValueSolver(problem, ts; dt, kwargs...)
    return solver, b
end

function _check_3d_mode_batch_parity(; device=CPU())
    for ts in (RK111(), RK222(), RK443())
        ref, ref_b = _parity_channel_solver_3d(; ts, batched_modes=false)
        bat, bat_b = _parity_channel_solver_3d(; ts, device,
            batched_modes=device isa CPU ? true : nothing)
        host = [0.1*sin(2pi*i/6)*cos(2pi*j/5)*sin(pi*(k-1)/7)
                for i in 1:6, j in 1:5, k in 1:8]
        ref_b["g"] = host
        bat_b["g"] = host
        for dt in (1e-3, 1e-3, 7e-4)
            step!(ref, dt)
            step!(bat, dt)
        end
        plan = get(bat.timestepper_state.timestepper_data, :_sp_rk_mode_batches, nothing)
        @test plan !== nothing
        plan === nothing && continue
        @test isempty(plan.leftovers)
        @test sum(b -> b.nmodes, plan.batches) == 20
        ensure_layout!(ref_b, :g)
        ensure_layout!(bat_b, :g)
        @test Array(get_grid_data(bat_b)) ≈ Array(get_grid_data(ref_b)) rtol=2e-10 atol=2e-11
        # Every field, including the reduced-rank Fourier tau fields, agrees
        # with the established per-mode gather at asymmetric Fourier sizes.
        fields = bat.timestepper_state.timestepper_data[:_sp_state_fields][2]
        foreach(f -> ensure_layout!(f, :c), fields)
        sps = bat.problem.compiled.subproblems
        for (batch, ws) in zip(plan.batches, plan.workspaces)
            device isa CPU || @test Tarang.is_gpu_array(ws.Xg)
            Tarang._batched_gather_state!(ws.Xg, ws, batch, fields)
            packed = Array(ws.Xg)
            for (m, index) in enumerate(batch.sp_indices)
                @test packed[:, m] ≈ Array(Tarang.gather_inputs(sps[index], fields))
            end
            before = [copy(Array(get_coeff_data(f))) for f in fields]
            Tarang._batched_scatter_state!(ws, batch, fields, ws.Xg)
            for (field, original) in zip(fields, before)
                @test Array(get_coeff_data(field)) ≈ original
            end
        end
    end
end

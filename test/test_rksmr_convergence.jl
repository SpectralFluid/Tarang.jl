"""
Test suite for RKSMR — the Spalart–Moser–Rogers semi-implicit (IMEX) RK3.

RKSMR was previously a fully-EXPLICIT SSP-RK3 (Shu-Osher) that ignored the stiff
linear operator L entirely (it only warned). It is now the genuine SMR IMEX
scheme: the nonlinear term F is treated explicitly (3rd order) and the linear
term L implicitly (Crank–Nicolson, 2nd order, stable for stiff diffusion), stored
as a 4-stage ESDIRK additive-Runge–Kutta (ARK) tableau and run through the shared
`step_rk_imex!` driver.

The tableau checks its stage coefficients and stiff limit. The field solves
check explicit order under time-dependent forcing and implicit order and
stability on Fourier heat modes.
"""

using Test
using Tarang

@testset "RKSMR (Spalart–Moser–Rogers IMEX-RK3)" begin

    @testset "ARK tableau structure + consistency" begin
        ts = RKSMR()
        @test ts.stages == 4

        # Stage times are the row sums of each tableau (explicit and implicit agree).
        for s in 1:4
            @test isapprox(sum(ts.A_explicit[s, :]), ts.c_explicit[s]; atol=1e-13)
            @test isapprox(sum(ts.A_implicit[s, :]), ts.c_implicit[s]; atol=1e-13)
        end
        @test isapprox(ts.c_explicit, [0.0, 8/15, 2/3, 1.0]; atol=1e-13)

        # Consistency: both weight vectors sum to 1 (1st-order condition).
        @test isapprox(sum(ts.b_explicit), 1.0; atol=1e-13)
        @test isapprox(sum(ts.b_implicit), 1.0; atol=1e-13)

        # Stiffly accurate: weights equal the last stage row.
        @test ts.b_explicit == ts.A_explicit[4, :]
        @test ts.b_implicit == ts.A_implicit[4, :]

        # Explicit first stage (ERK) and lower-triangular tableaux.
        @test all(ts.A_explicit[1, :] .== 0)
        @test all(ts.A_implicit[1, :] .== 0)
        for s in 1:4, j in (s+1):4
            @test ts.A_explicit[s, j] == 0
            @test ts.A_implicit[s, j] == 0
        end
        # Implicit diagonal carries the SMR β = (37/160, 5/24, 1/6) on stages 2..4.
        @test isapprox([ts.A_implicit[s, s] for s in 2:4], [37/160, 5/24, 1/6]; atol=1e-13)
    end

    @testset "RKSMR integrates a time-dependent forcing at third order" begin
        domain = PeriodicDomain(8)
        try
            x = (0:7) .* (2π / 8)
            exact = sin(1.0) .* cos.(x)
            errors = map((10, 20, 40)) do steps
                u = ScalarField(domain, "u")
                set!(u, 0.0)
                problem = InitialValueProblem([u])
                add_equation!(problem, "dt(u) = 0")
                force = DeterministicForcing((x, t, p) -> cos(t) .* cos.(x), (8,))
                add_stochastic_forcing!(problem, :u, force)
                solver = InitialValueSolver(problem, RKSMR(); dt=1.0 / steps)
                for _ in 1:steps
                    step!(solver)
                end
                maximum(abs, grid_data!(u) .- exact)
            end
            for i in 2:length(errors)
                @test log2(errors[i-1] / errors[i]) > 2.7
            end
        finally
            close(domain.dist)
        end
    end

    @testset "RKSMR stiff-limit amplification" begin
        # At infinite stiffness the first stage is 1 and the remaining stages
        # satisfy A[2:end, :] * stages = 0. The last stage is the step result.
        A = RKSMR().A_implicit
        remaining = -(A[2:end, 2:end] \ A[2:end, 1])
        @test last(remaining) ≈ 87 / 185 rtol=1e-13
    end

    @testset "Tarang heat equation: 2nd-order accuracy + stiff stability" begin
        function heat_run(k, dt, T)
            coords = CartesianCoordinates("x")
            dist = Distributor(coords; mesh=(1,), dtype=Float64)
            xb = RealFourier(coords["x"]; size=32, bounds=(0.0, 2π))
            u = ScalarField(dist, "u", (xb,), Float64)
            ensure_layout!(u, :g)
            xs = collect(range(0, 2π, length=33))[1:32]
            Tarang.get_grid_data(u) .= cos.(k .* xs)
            prob = InitialValueProblem([u])
            add_equation!(prob, "dt(u) - lap(u) = 0")   # dt(u)=Δu ; mode k -> exp(-k^2 t)
            solver = InitialValueSolver(prob, RKSMR(); dt=dt)
            for _ in 1:round(Int, T/dt); step!(solver); end
            ensure_layout!(u, :g)
            return Tarang.get_grid_data(u)[1], cos(k*xs[1])
        end

        T = 0.5; k = 2
        v1, c0 = heat_run(k, 0.05, T)
        v2, _  = heat_run(k, 0.025, T)
        exact = exp(-k^2 * T) * c0
        e1, e2 = abs(v1 - exact), abs(v2 - exact)
        @test e1 < 1e-2
        @test log2(e1 / e2) > 1.7        # ~2nd order (implicit linear treatment)

        # Stiff mode k=10 (λ=-100): dt=0.05 gives dt·λ=-5 — the old explicit RKSMR
        # blew up here. IMEX must stay bounded and decay toward zero.
        vstiff, _ = heat_run(10, 0.05, 0.5)
        @test isfinite(vstiff) && abs(vstiff) < 1e-3
    end

    @testset "RKSMR type instantiation" begin
        @test RKSMR() isa Tarang.TimeStepper
    end
end

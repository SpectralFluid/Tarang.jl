"""
A BVP whose operator cannot be assembled must refuse, not return a confident
wrong answer.

`subproblem_matrix_build.jl` validated each equation×variable block against its
slot and, on a mismatch, logged `@error` and `continue`d — "skip this block to
avoid crash". Skipping drops an entire coupling out of the operator and then
solves what remains, so the caller gets a plausible array back with the failure
buried in the log.

The reachable case: a pure-Fourier LinearBoundaryValueProblem. A periodic axis has no boundary, so a
point boundary condition like `u(x=0) = 0` has nowhere to place its tau row and
produces a full (N,N) block where a single row is expected. `Δu = f` with
`f = sin(x)` then came back as **exactly zero** instead of `-sin(x)` — no error
raised, only a log line. Every pre-existing field-RHS BVP test uses a mixed
Fourier×Chebyshev basis, which has a real boundary and assembles cleanly, which is
why this went unseen.

These tests assert on VALUES and on refusal, because a zero solution is
indistinguishable from a correct one by any shape, type, or did-it-throw check.
"""

using Test
using Tarang

@testset "Periodic Helmholtz equations need no wall rows" begin
    for problem_type in (LinearBoundaryValueProblem, NonlinearBoundaryValueProblem)
        domain = PeriodicDomain(8)
        u, f = ScalarField(domain, "u"), ScalarField(domain, "f")
        set!(f, x -> 2 + cos(2x))
        problem = problem_type([u])
        add_parameters!(problem; f)
        add_equation!(problem, "u - lap(u) = f")
        solve!(BoundaryValueSolver(problem))
        @test grid_data!(u) ≈ 2 .+ 0.2 .* cos.(2 .* (0:7) .* (2π / 8)) atol=1e-11
    end
end

@testset "Real wall data supplies both signed Fourier modes of a complex solution" begin
    coords = CartesianCoordinates("z", "x")
    dist = Distributor(coords; dtype=ComplexF64)
    bz = ChebyshevT(coords["z"]; size=16, bounds=(0., 2.))
    bx = RealFourier(coords["x"]; size=8, bounds=(0., 2π))
    u = ScalarField(dist, "u", (bz,bx), ComplexF64)
    a, b = (ScalarField(dist, name, (), ComplexF64) for name in ("a","b"))
    p = LinearBoundaryValueProblem([u,a,b])
    lb = derivative_basis(bz, 1)
    add_parameters!(p; l1=lift(a,lb,-1), l2=lift(b,lb,-2))
    add_equation!(p, "lap(u) + l1 + l2 = 0")
    add_bc!(p, "u(z=0) = cos(x)")
    add_bc!(p, "u(z=2) = 0")
    solve!(BoundaryValueSolver(p))
    z = Tarang._native_grid(bz, 1) .+ 1
    @test grid_data!(u) ≈ sinh.(2 .- z) ./ sinh(2) .* cos.((0:7)' .* (2π / 8)) atol=1e-10
end

@testset "A pure-Fourier LinearBoundaryValueProblem with a point BC refuses instead of returning zero" begin
    N = 16
    domain = PeriodicDomain(N)
    u = ScalarField(domain, "u")
    f = ScalarField(domain, "f")
    set!(f, (x,) -> sin(x))

    prob = LinearBoundaryValueProblem([u])
    add_parameters!(prob, f = f)
    add_equation!(prob, "lap(u) = f")
    add_bc!(prob, "u(x=0) = 0")

    err = try
        solver = BoundaryValueSolver(prob)
        solve!(solver)
        nothing
    catch e
        e
    end

    @test err !== nothing
    msg = sprint(showerror, err)
    # The message must name what did not fit and why no answer is being returned —
    # the old behaviour logged exactly this text and then returned zero anyway.
    @test occursin("Block size mismatch", msg)
    @test occursin("cannot be assembled", msg)
    @test occursin("periodic", msg)
end

@testset "The refusal does not depend on the RHS form" begin
    # The forcing was dropped for a field, a scaled field, a sum and a negation
    # alike. Whatever the RHS, an unassemblable operator must refuse rather than
    # return whichever wrong answer the truncated system happens to produce.
    N = 16
    for rhs in ("f", "2*f", "c*f", "-f", "f + g")
        domain = PeriodicDomain(N)
        u = ScalarField(domain, "u")
        f = ScalarField(domain, "f"); set!(f, (x,) -> sin(x))
        g = ScalarField(domain, "g"); set!(g, (x,) -> cos(2x))

        prob = LinearBoundaryValueProblem([u])
        add_parameters!(prob, f = f, g = g, c = 3.0)
        add_equation!(prob, "lap(u) = $rhs")
        add_bc!(prob, "u(x=0) = 0")

        @test_throws ErrorException begin
            solver = BoundaryValueSolver(prob)
            solve!(solver)
        end
    end
end

@testset "A coupled Fourier×Chebyshev LinearBoundaryValueProblem still solves to its analytic answer" begin
    # The guard now throws where it used to skip, so pin the case that legitimately
    # assembles: every block fits, and the solve must be unaffected.
    Nx, Nz, Lz = 8, 24, 1.0
    coords = CartesianCoordinates("x", "z")
    dist = Distributor(coords; dtype = Float64, device = CPU())
    xb = RealFourier(coords["x"]; size = Nx, bounds = (0.0, 2π), dealias = 1.0)
    zb = ChebyshevT(coords["z"]; size = Nz, bounds = (0.0, Lz), dealias = 1.0)
    dom = Domain(dist, (xb, zb))

    u = ScalarField(dom, "u")
    tau1 = ScalarField(dist, "tau1", (xb,), Float64)
    tau2 = ScalarField(dist, "tau2", (xb,), Float64)
    fld = ScalarField(dom, "f")
    lb2 = derivative_basis(zb, 2)

    xg = vec(Array(Tarang.local_grid(xb, dist, 1)))
    zg = vec(Array(Tarang.local_grid(zb, dist, 1)))
    uex(x, z) = sin(π * z / Lz) * cos(2x)
    λ = (π / Lz)^2 + 4
    ensure_layout!(fld, :g)
    fd = get_grid_data(fld)
    for i in 1:Nx, k in 1:Nz
        fd[i, k] = -λ * uex(xg[i], zg[k])
    end

    prob = LinearBoundaryValueProblem([u, tau1, tau2])
    prob.namespace["f"] = fld
    add_parameters!(prob; Lz = Lz, l1 = lift(tau1, lb2, -1), l2 = lift(tau2, lb2, -2))
    add_equation!(prob, "Δ(u) + l1 + l2 = f")
    add_bc!(prob, "u(z=0) = 0")
    add_bc!(prob, "u(z=Lz) = 0")

    solver = BoundaryValueSolver(prob)
    solve!(solver)
    ensure_layout!(u, :g)
    g = Array(get_grid_data(u))

    @test maximum(abs, g) > 0.5          # non-trivial, so the comparison below means something
    for i in 1:Nx, k in 1:Nz
        @test isapprox(g[i, k], uex(xg[i], zg[k]); atol = 1e-9)
    end
end

include("periodic_forcing_cases.jl")
check_periodic_steady_forcing(CPU())

@testset "The global forcing vector refuses a non-constant RHS instead of zeroing it" begin
    # `build_forcing_vector` can only place a scalar per equation block: any RHS that
    # is not a ConstantOperator is written as ZERO. A solve that consumes that vector
    # is wrong by exactly the dropped forcing, and zero is a plausible-looking answer.
    # The predicate that drives the guard is checked directly, because the solve path
    # that consumes the vector is only reached when no per-mode subproblems exist.
    domain = PeriodicDomain(8)

    # Constant RHS: nothing dropped, the global vector can carry it.
    u1 = ScalarField(domain, "u")
    p1 = LinearBoundaryValueProblem([u1])
    add_equation!(p1, "lap(u) = 3.0")
    add_bc!(p1, "u(x=0) = 0")
    Tarang.build_matrix_expressions!(p1)
    @test isempty(Tarang._global_forcing_dropped_equations(p1))

    # Field-valued RHS: dropped, so the guard must name that equation.
    u2 = ScalarField(domain, "u")
    f2 = ScalarField(domain, "f"); set!(f2, (x,) -> sin(x))
    p2 = LinearBoundaryValueProblem([u2])
    add_parameters!(p2, f = f2)
    add_equation!(p2, "lap(u) = f")
    add_bc!(p2, "u(x=0) = 0")
    Tarang.build_matrix_expressions!(p2)
    @test !isempty(Tarang._global_forcing_dropped_equations(p2))

    # And the vector really is zero there — the reason the guard exists.
    eqn_sizes = [8 for _ in p2.equation_data]
    Fv = Tarang.build_forcing_vector(p2, eqn_sizes, 8 * length(p2.equation_data))
    @test all(iszero, Fv)
end

@testset "Fourier steady equations retain their operators and compatibility conditions" begin
    domain = PeriodicDomain(8)
    u, f = ScalarField(domain, "u"), ScalarField(domain, "f")
    x = (0:7) .* (2π / 8)
    function steady(equation)
        problem = LinearBoundaryValueProblem([u])
        add_parameters!(problem; f)
        add_equation!(problem, equation)
        return BoundaryValueSolver(problem)
    end
    set!(f, x -> cos(2x))
    solve!(steady("u + fraclap(u, 1) = f"))
    @test grid_data!(u) ≈ cos.(2x) ./ 5 atol=1e-13
    @test_throws ArgumentError solve!(steady("u + u[1] = f"))

    set!(f, x -> 1 + cos(x))
    set!(u, 7.)
    solver = steady("lap(u) = f")
    @test_throws "Inconsistent boundary-value system" solve!(solver)
    @test all(≈(7.), grid_data!(u))
    set!(f, cos)
    solve!(solver)
    @test grid_data!(u) ≈ -cos.(x) atol=1e-12
end

@testset "Steady forcing uses each equation's real or complex field" begin
    for reverse_order in (false, true)
        domain = PeriodicDomain(8)
        r = ScalarField(domain.dist, "r", domain.bases, Float64)
        c = ScalarField(domain.dist, "c", domain.bases, ComplexF64)
        problem = LinearBoundaryValueProblem(reverse_order ? [c,r] : [r,c])
        add_parameters!(problem; ii=1.0im)
        for eq in (reverse_order ? ("c = ii", "r = 1") : ("r = 1", "c = ii"))
            add_equation!(problem, eq)
        end
        solve!(BoundaryValueSolver(problem))
        @test all(≈(1.), grid_data!(r))
        @test all(≈(im), grid_data!(c))
    end
end

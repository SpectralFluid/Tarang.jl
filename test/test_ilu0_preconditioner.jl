"""
Test ILU(0) preconditioner implementation for GPU solvers.

Run with:
    julia --project test/test_ilu0_preconditioner.jl

Requires CUDA-capable GPU.
"""

using Test
using SparseArrays
using LinearAlgebra
using Tarang

# Check if CUDA is available
cuda_available = try
    using CUDA
    if CUDA.functional()
        println("CUDA is available: ", CUDA.name(CUDA.device()))
        true
    else
        println("CUDA found but not functional")
        false
    end
catch e
    println("CUDA not available: $e")
    false
end

if cuda_available
    @testset "ILU(0) Preconditioner Tests" begin

        @testset "CuSparseLU reuses device solve buffers" begin
            n = 8
            A = spdiagm(
                -1 => fill(-1.0 + 0.25im, n - 1),
                 0 => fill(4.0 + 0.5im, n),
                 1 => fill(-0.5 - 0.1im, n - 1),
            )
            rhs_cpu = ComplexF64.(1:n)
            rhs = CUDA.CuArray(rhs_cpu)
            dest = similar(rhs)
            solver = CuSparseLU(A)

            Tarang.MatSolvers.solve!(dest, solver, rhs)
            rhs_buffer = solver.rhs_buffer
            solution_buffer = solver.solution_buffer
            temp_buffer = solver.temp_buffer
            @test rhs_buffer === temp_buffer
            @test solution_buffer !== temp_buffer

            CUDA.synchronize()
            before = CUDA.alloc_stats.alloc_bytes
            Tarang.MatSolvers.solve!(dest, solver, rhs)
            CUDA.synchronize()
            @test CUDA.alloc_stats.alloc_bytes == before
            @test solver.rhs_buffer === rhs_buffer
            @test solver.solution_buffer === solution_buffer
            @test solver.temp_buffer === temp_buffer
            @test Array(dest) ≈ A \ rhs_cpu rtol=1e-10

            A2 = copy(A)
            A2.nzval .*= 1.01
            Tarang.MatSolvers.refactor!(solver, A2)
            @test solver.rhs_buffer === rhs_buffer
            @test solver.solution_buffer === solution_buffer
            @test solver.temp_buffer === temp_buffer
            Tarang.MatSolvers.solve!(dest, solver, rhs)
            @test Array(dest) ≈ A2 \ rhs_cpu rtol=1e-10

            # Float64 selects cuSOLVER RF when the toolkit supplies it.
            real_A = real.(A)
            real_solver = CuSparseLU(real_A)
            real_rhs = eltype(real_solver.solution_buffer).(1:n)
            in_out = CUDA.CuArray(real_rhs)
            Tarang.MatSolvers.solve!(in_out, real_solver, in_out)
            @test Array(in_out) ≈ real_A \ real_rhs rtol=1e-10
            @test real_solver.rhs_buffer === real_solver.temp_buffer
            @test real_solver.solution_buffer !== real_solver.temp_buffer
        end

        @testset "Tarang ILU(0) solves a tridiagonal system exactly" begin
            # Elimination introduces no fill on this nonsymmetric tridiagonal matrix.
            A = spdiagm(-1 => fill(-2.0, 7), 0 => collect(5.0:12.0), 1 => ones(7))
            solver = CuIterativeGMRES(A; preconditioner=:ilu0)
            pc = solver.preconditioner
            @test pc isa Tarang.ILU0Preconditioner
            for rhs in (collect(1.0:8.0), (-1.0) .^ (1:8))
                r = CUDA.CuArray(eltype(pc.tmp).(rhs))
                z = similar(r)
                Tarang._apply_preconditioner!(z, pc, r)
                @test Array(z) ≈ A \ rhs rtol=1e-11
                @test Array(r) == rhs
            end
        end

        @testset "Integration with Tarang solvers" begin
            # Create a test problem - 2D Poisson-like matrix (ill-conditioned)
            n = 50
            N = n^2

            # Create 2D Laplacian (5-point stencil)
            function laplacian_2d(n)
                N = n^2
                I_n = sparse(I, n, n)
                D = spdiagm(-1 => -ones(n-1), 0 => 2*ones(n), 1 => -ones(n-1))
                return kron(I_n, D) + kron(D, I_n)
            end

            A = laplacian_2d(n)
            b = rand(N)

            # Test with Jacobi preconditioner
            println("\nTesting CuIterativeCG with Jacobi preconditioner...")
            solver_jacobi = CuIterativeCG(A; preconditioner=:jacobi, tol=1e-8, maxiter=500)
            x_jacobi = Tarang.MatSolvers.solve(solver_jacobi, b)

            # Test with ILU(0) preconditioner
            println("Testing CuIterativeCG with ILU(0) preconditioner...")
            solver_ilu0 = CuIterativeCG(A; preconditioner=:ilu0, tol=1e-8, maxiter=500)
            x_ilu0 = Tarang.MatSolvers.solve(solver_ilu0, b)

            # Both should give similar solutions
            x_jacobi_cpu = Array(x_jacobi)
            x_ilu0_cpu = Array(x_ilu0)

            # Check solutions are close to each other
            @test norm(x_jacobi_cpu - x_ilu0_cpu) / norm(x_jacobi_cpu) < 0.1

            # Check solutions actually solve the system
            residual_jacobi = norm(A * x_jacobi_cpu - b) / norm(b)
            residual_ilu0 = norm(A * x_ilu0_cpu - b) / norm(b)

            println("  Jacobi residual: $residual_jacobi")
            println("  ILU(0) residual: $residual_ilu0")

            @test residual_jacobi < 1e-6
            @test residual_ilu0 < 1e-6

            println("✓ Tarang solver integration works")
        end

        @testset "ILU(0) with GMRES" begin
            # Non-symmetric matrix
            n = 30
            N = n^2

            # Create non-symmetric convection-diffusion matrix
            function convection_diffusion_2d(n; peclet=10.0)
                N = n^2
                h = 1.0 / (n + 1)
                I_n = sparse(I, n, n)

                # Diffusion (symmetric)
                D = spdiagm(-1 => -ones(n-1), 0 => 2*ones(n), 1 => -ones(n-1)) / h^2
                L_diff = kron(I_n, D) + kron(D, I_n)

                # Convection (non-symmetric)
                C = spdiagm(-1 => -ones(n-1), 1 => ones(n-1)) / (2h)
                L_conv = peclet * kron(I_n, C)

                return L_diff + L_conv
            end

            A = convection_diffusion_2d(n; peclet=5.0)
            b = rand(N)

            # Test GMRES with ILU(0)
            println("\nTesting CuIterativeGMRES with ILU(0) preconditioner...")
            solver = CuIterativeGMRES(A; preconditioner=:ilu0, tol=1e-8, maxiter=200, restart=30)
            x = Tarang.MatSolvers.solve(solver, b)
            @test solver.workspace.H isa Matrix
            @test first(solver.workspace.basis) isa CUDA.CuArray

            x_cpu = Array(x)
            residual = norm(A * x_cpu - b) / norm(b)

            println("  GMRES+ILU(0) residual: $residual")
            @test residual < 1e-6

            println("✓ GMRES with ILU(0) works")
        end

    end

    println("\n" * "="^50)
    println("All ILU(0) preconditioner tests passed!")
    println("="^50)

else
    @warn "Skipping ILU(0) tests - CUDA not available"
    println("\nTo run these tests, you need:")
    println("  1. A CUDA-capable NVIDIA GPU")
    println("  2. CUDA toolkit installed")
    println("  3. CUDA.jl package installed")
end

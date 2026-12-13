# GPU Solvers: Preconditioning

Set `preconditioner` on `CuIterativeCG` or `CuIterativeGMRES` to control
how each iteration approximates the inverse matrix.

## Available Preconditioners

| Preconditioner | Value | Best For |
|----------------|--------|----------|
| Jacobi (diagonal) | `:jacobi` | Diagonally dominant matrices (default) |
| ILU(0) | `:ilu0` | Ill-conditioned matrices, strong off-diagonal coupling |
| IC(0) | `:ic0` | Symmetric positive definite (SPD) matrices |
| None | `:none` | Well-conditioned problems |

Pass one of the four symbols above. A vector of diagonal values is rejected.

```julia
CuIterativeCG(A; preconditioner=d_inv)   # TypeError: in keyword argument preconditioner,
                                         # expected Symbol, got a value of type Vector{Float64}
```

## Requirements

Load Tarang and CUDA in either order to activate the extension. Allocation
and solves require a working NVIDIA driver and device.

```julia
using CUDA, Tarang
@assert CUDA.functional()
@assert Tarang.CUDA_AVAILABLE[]
```

When the CUDA extension is unavailable, every constructor below raises

```
ERROR: CUDA not available. Use CPU solver instead.
```

On the CPU, use `Tarang.MatSolvers.SparseLUSolver`.

```julia
using SparseArrays, LinearAlgebra, Tarang

A = sprand(1_000, 1_000, 5e-3)
A = A + A' + 10I               # symmetric positive definite
b = rand(size(A, 1))

solver = Tarang.MatSolvers.SparseLUSolver(A)
x = Tarang.MatSolvers.solve(solver, b)

norm(A * x - b) / norm(b)      # approximately machine precision
```

## Jacobi Preconditioner (Default)

Simple diagonal scaling using the inverse of the matrix diagonal:

```julia
using CUDA, SparseArrays, LinearAlgebra, Tarang

A = sprand(2_000, 2_000, 2e-3)
A = A + A' + 10I               # symmetric positive definite
b = rand(size(A, 1))

# Jacobi preconditioner (default)
solver = CuIterativeCG(A; preconditioner=:jacobi, tol=1e-10)
x = Tarang.solve(solver, b)
```

Good for diagonally dominant matrices where the diagonal captures most of the matrix structure.

## ILU(0) preconditioner

Incomplete LU factorization with zero fill-in. Uses cuSPARSE for GPU-accelerated
factorization and triangular solves.

```julia
using CUDA, SparseArrays, LinearAlgebra, Tarang

# Create a challenging problem (2D Laplacian)
function laplacian_2d(n)
    I_n = sparse(I, n, n)
    D = spdiagm(-1 => -ones(n-1), 0 => 2*ones(n), 1 => -ones(n-1))
    return kron(I_n, D) + kron(D, I_n)
end

n = 32
A = laplacian_2d(n)            # 1_024 x 1_024, SPD smoke problem
b = rand(size(A, 1))

# ILU(0) preconditioner - much better for ill-conditioned matrices
solver = CuIterativeCG(A; preconditioner=:ilu0, tol=1e-10)
x = Tarang.solve(solver, b)
```

ILU(0) retains the original sparsity pattern and captures off-diagonal coupling.
Its setup and triangular solves cost more than Jacobi. It is useful when
Jacobi converges slowly.

## IC(0) preconditioner

Incomplete Cholesky with zero fill requires a symmetric positive definite matrix.

```julia
using CUDA, SparseArrays, LinearAlgebra, Tarang

function laplacian_2d(n)
    I_n = sparse(I, n, n)
    D = spdiagm(-1 => -ones(n-1), 0 => 2*ones(n), 1 => -ones(n-1))
    return kron(I_n, D) + kron(D, I_n)
end

n = 32
A = laplacian_2d(n)            # this is SPD
b = rand(size(A, 1))

# IC(0) preconditioner - optimal for SPD matrices
solver = CuIterativeCG(A; preconditioner=:ic0, tol=1e-10)
x = Tarang.solve(solver, b)
```

For an SPD matrix, IC(0) stores only the lower triangular factor. Use it with
CG. For a nonsymmetric matrix, use GMRES with an appropriate preconditioner.

## GMRES with ILU(0)

For non-symmetric systems, use `CuIterativeGMRES`:

```julia
using CUDA, SparseArrays, LinearAlgebra, Tarang

# Non-symmetric convection-diffusion problem
function convection_diffusion_1d(n; peclet=10.0)
    h = 1.0 / (n + 1)
    diffusion  = spdiagm(-1 => -ones(n-1), 0 => 2*ones(n), 1 => -ones(n-1)) ./ h^2
    convection = spdiagm(-1 => -ones(n-1), 1 => ones(n-1)) .* (peclet / (2h))
    return diffusion + convection
end

A = convection_diffusion_1d(2_000)   # non-symmetric smoke problem
b = rand(size(A, 1))

# GMRES with ILU(0) preconditioning
solver = CuIterativeGMRES(A;
    preconditioner=:ilu0,
    tol=1e-10,
    restart=50,    # Restart parameter
    maxiter=500
)
x = Tarang.solve(solver, b)
```

## Convergence and Failure

- Both solvers verify the **relative** tolerance `‖b - A*x‖ ≤ tol·‖b‖` before returning.
  `CuIterativeGMRES` recomputes this residual after every restart cycle.
  `CuIterativeCG` checks it when the recurrence indicates convergence and on the
  last iteration. If the check fails and iterations remain, CG restarts from
  the measured residual. A zero right-hand side returns `x = 0` without iterating,
  and a non-finite one throws `ArgumentError`.
- `CuIterativeGMRES` is right-preconditioned, so the preconditioner cannot hide residual
  components from the convergence test.
- `:jacobi` uses 1 wherever the diagonal is zero, as it is on the boundary (tau) rows of
  a tau discretization, so those rows pass through unscaled instead of being dropped.
- Both solvers throw when `tol` is not reached within `maxiter` iterations, and CG also
  throws when it breaks down on an operator that is not Hermitian positive definite. An
  unconverged iterate is never returned.

## See Also

- [GPU Solvers Overview](../pages/solvers.md): Solver types and selection
- [Optimization](../pages/optimization.md): Performance tuning

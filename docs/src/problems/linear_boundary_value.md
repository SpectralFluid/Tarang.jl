# Linear Boundary Value Problems

Use `LinearBoundaryValueProblem` and `BoundaryValueSolver` to solve a steady
linear system with prescribed boundary data.

## Formulation

For ``Lu=f`` with ``Bu=g``, list the solution and tau fields as unknowns. Put
the linear operator and tau terms on the left, forcing on the right, and
wall constraints in `add_bc!`. The solver rejects a right-hand side that
depends on an unknown. For example, write `0.5*u - lap(u) = 1` to include
the linear term `0.5*u` in the operator.

Two tau degrees of freedom jointly enforce the two independent constraints
on a second-order scalar equation.

## Example: Poisson equation

This serial CPU example solves ``u''=-2`` on ``[0,1]``, with ``u(0)=u(1)=0``.
The exact solution is ``u=z(1-z)``. With no tangential coordinate, the taus have
no bases; for a Fourier–Chebyshev domain, boundary taus retain the Fourier bases.

```julia
using Tarang

coords = CartesianCoordinates("z")
dist = Distributor(coords; dtype=Float64, device=CPU())
zb = ChebyshevT(coords["z"]; size=24, bounds=(0.0, 1.0))
domain = Domain(dist, (zb,))
u = ScalarField(domain, "u")
tau1 = ScalarField(dist, "tau1", (), Float64)
tau2 = ScalarField(dist, "tau2", (), Float64)
lift_basis = derivative_basis(zb, 2)

problem = LinearBoundaryValueProblem([u, tau1, tau2])
add_parameters!(problem; l1=lift(tau1, lift_basis, -1),
                         l2=lift(tau2, lift_basis, -2))
add_equation!(problem, "Δ(u) + l1 + l2 = -2")
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=1) = 0")
solver = BoundaryValueSolver(problem)
solve!(solver)

z, = local_grids(dist, zb)
ensure_layout!(u, :g)
@assert maximum(abs.(get_grid_data(u) .- z .* (1 .- z))) < 1e-12
@assert maximum(abs, get_grid_data(u)[[1, end]]) < 1e-12
```

## Results and constraints

`solve!` updates the original fields and returns the solver. Call
`ensure_layout!(u, :g)` before checking the residual and wall values.
A nullspace may require a gauge to make the solution unique.

If you change the resolution of an unknown with `set_scales!` in serial,
the next `solve!` rebuilds the matrices and factorizations. Resize the forcing
and any tangential tau fields to match the new grid before that solve.

Steady solvers evaluate spatial boundary data at `t=0`. For a moving wall,
use an [initial value problem](initial_value.md).

## Further reading

- [2D Poisson application](../tutorials/lbvp_2d_poisson.md): mixed wall conditions, filtered random forcing, and CairoMakie figures.
- [Tau method](../pages/tau_method.md): residual corrections, lift representation, and gauges.
- [Boundary conditions](../tutorials/boundary_conditions.md): Dirichlet, Neumann, Robin, and vector constraints.
- [Nonlinear BVPs](nonlinear_boundary_value.md): when the equation depends nonlinearly on the unknown.
- [Solver reference](../pages/solvers.md#BoundaryValueSolver) and [GPU computing](../pages/gpu_computing.md): solver options and backend support.

# Nonlinear Boundary Value Problems

`BoundaryValueSolver` solves a `NonlinearBoundaryValueProblem` by Newton
iteration, starting from the values in the solution fields.

## Formulation and initial guess

For ``Lu=F(u)``, put the linear part on the left and nonlinear terms on the
right. The per-subproblem Newton solve rebuilds the symbolic Fréchet Jacobian
of ``R(u)=Lu-F(u)`` at each iterate and applies the correction.

Use the same [tau fields and boundary constraints](linear_boundary_value.md)
as for a linear BVP. The initial guess can determine which solution branch Newton finds.

## Example: a manufactured nonlinear equation

Choose ``g(z)=-2-[z(1-z)]^2`` so that ``u''=u^2+g`` has the known solution
``u=z(1-z)`` with homogeneous Dirichlet walls. This serial CPU example starts
Newton iteration from zero and checks the result.

```julia
using Tarang

coords = CartesianCoordinates("z")
dist = Distributor(coords; dtype=Float64, device=CPU())
zb = ChebyshevT(coords["z"]; size=24, bounds=(0.0, 1.0))
domain = Domain(dist, (zb,))
u = ScalarField(domain, "u")
g = ScalarField(domain, "g")
tau1 = ScalarField(dist, "tau1", (), Float64)
tau2 = ScalarField(dist, "tau2", (), Float64)
lift_basis = derivative_basis(zb, 2)

z, = local_grids(dist, zb)
expected = z .* (1 .- z)
ensure_layout!(g, :g)
get_grid_data(g) .= -2 .- expected.^2
ensure_layout!(u, :g)
get_grid_data(u) .= 0.0

problem = NonlinearBoundaryValueProblem([u, tau1, tau2])
add_parameters!(problem; g, l1=lift(tau1, lift_basis, -1),
                           l2=lift(tau2, lift_basis, -2))
add_equation!(problem, "Δ(u) + l1 + l2 = u*u + g")
add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "u(z=1) = 0")
solver = BoundaryValueSolver(problem; tolerance=1e-10, max_iterations=30)
solve!(solver)

ensure_layout!(u, :g)
@assert maximum(abs.(get_grid_data(u) .- expected)) < 1e-8
@assert maximum(abs, get_grid_data(u)[[1, end]]) < 1e-10
```

## Convergence and support

`tolerance` and `max_iterations` control Newton iteration. `solve!` returns
the solver. At the iteration limit, the per-subproblem path warns and the
global fallback raises an error. Check the residual and boundary values.

Nonlinear BVPs require a CPU solve. [GPU computing](../pages/gpu_computing.md)

## Further reading

- [Lane–Emden application](../tutorials/nlbvp_lane_emden.md): radial reduction, the nonzero solution branch, and resolution refinement.
- [Tau method](../pages/tau_method.md) and [boundary conditions](../tutorials/boundary_conditions.md).
- [Problem API](../api/problems.md) and [solver reference](../pages/solvers.md#BoundaryValueSolver).
- [Eigenvalue problems](eigenvalue.md): analyze a linearized operator about a chosen state.

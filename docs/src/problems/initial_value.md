# Initial Value Problems

Evolve an initial state with `InitialValueProblem` and `InitialValueSolver`.
Use `step!` for one timestep or `run!` for a time loop.

## Formulation

For ``M\partial_t X+LX=F(X,t)``, put the time derivative and implicit linear
terms on the left. Register coefficients and substitutions with `add_parameters!`
before naming them in equations.

On a bounded axis, add wall conditions and tau unknowns. The initial state
should satisfy these algebraic constraints. Periodic diffusion needs no wall data.

## Example: periodic diffusion

This serial CPU example evolves ``u(x,0)=\sin x`` under
``\partial_t u=\nu\partial_x^2u`` and checks ``u(x,t)=e^{-\nu t}\sin x``.

```julia
using Tarang

coords = CartesianCoordinates("x")
dist = Distributor(coords; dtype=Float64, device=CPU())
xb = RealFourier(coords["x"]; size=32, bounds=(0.0, 2π))
domain = Domain(dist, (xb,))
u = ScalarField(domain, "u")
x, = local_grids(dist, xb)
ensure_layout!(u, :g)
get_grid_data(u) .= sin.(x)

problem = InitialValueProblem([u])
add_parameters!(problem; nu=0.1)
add_equation!(problem, "dt(u) - nu*Δ(u) = 0")
solver = InitialValueSolver(problem, RK222(); dt=0.01)
run!(solver; stop_iteration=10, progress=false)

ensure_layout!(u, :g)
expected = exp(-0.1 * solver.sim_time) .* sin.(x)
@assert maximum(abs.(get_grid_data(u) .- expected)) < 1e-8
```

## Stepping and output

`step!(solver)` uses `solver.dt`. `step!(solver, dt)` also stores the new step
size. `run!` handles stopping criteria, CFL updates, callbacks, and output.
Read the updated fields, `solver.sim_time`, and `solver.iteration` after the run.

On a serial solver, changing an evolved field's resolution with `set_scales!`
rebuilds the operators and generated boundary coordinates at the next step,
CFL calculation, output, or checkpoint. The first CFL calculation on the new grid
recomputes the stability limit regardless of cadence or timestep change limits.
Multistep methods restart from the resized solution at the current simulation time.

Resize fields coupled by an algebraic constraint together, including their
shared tangential axes. Update any boundary coordinate arrays you supplied
yourself. For a field with an attached spectral operator, registered forcing,
or temporal filter, construct the solver and attachment on the desired grid.

Choose the timestepper and backend together using the
[execution-support table](../pages/timesteppers.md#Where-each-scheme-runs).
See [Analysis & Output](../tutorials/analysis_and_output.md) for diagnostics and
[Running with MPI](../getting_started/running_with_mpi.md) for distributed setup.

## Bounded domains and tutorials

- [Tau method](../pages/tau_method.md): augmented equations and stage constraints.
- [Boundary conditions](../tutorials/boundary_conditions.md): fixed and moving walls.
- [2D Rayleigh–Bénard convection](../tutorials/ivp_2d_rbc.md): coupled velocity, pressure, and temperature.
- [3D turbulence](../tutorials/ivp_3d_turbulence.md): a periodic flow simulation.
- [Surface dynamics](../tutorials/surface_dynamics.md) and [rotating shallow water](../tutorials/rotating_shallow_water.md).

See [equation syntax](../pages/problems.md#Adding-Equations) and
[solver reference](../pages/solvers.md#InitialValueSolver) for shared APIs.

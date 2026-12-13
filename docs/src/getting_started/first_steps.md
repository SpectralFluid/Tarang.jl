# First Steps with Tarang.jl

Solve the heat equation on a rectangle that is periodic in `x`, with a hot
bottom wall (`T = 1`) and a cold top wall (`T = 0`).

```math
\frac{\partial T}{\partial t} = \kappa \nabla^2 T
```

## Domain and boundary conditions

The Fourier basis supplies periodicity in `x`. The Chebyshev basis represents
the walls in `z`. List `z` first so each MPI rank holds the full Chebyshev axis.
The slab mesh `(nprocs,)` splits `x` across the ranks.

Two tau fields enforce the two wall values. Lift one into the temperature
gradient and the other into the evolution equation. Register the gradient,
lift, and diffusivity with `add_parameters!` so equation strings can use them.

## Complete Example

Save the script as `heat_diffusion.jl`. It initializes the temperature on each
rank's local grid and takes 20 steps with `RK222`. The final wall temperatures
should match the prescribed values to roundoff.

```julia
using Tarang, MPI

MPI.Init()

# Setup
coords = CartesianCoordinates("z", "x")
nprocs = MPI.Comm_size(MPI.COMM_WORLD)
dist = Distributor(coords; mesh=(nprocs,), dtype=Float64, device=CPU())

x_basis = RealFourier(coords["x"]; size=32, bounds=(0.0, 2π))
z_basis = ChebyshevT(coords["z"]; size=24, bounds=(0.0, 1.0))

domain = Domain(dist, (z_basis, x_basis))
T = ScalarField(domain, "T")
tau_T1 = ScalarField(dist, "tau_T1", (), Float64)
tau_T2 = ScalarField(dist, "tau_T2", (), Float64)

# Problem
ez, ex = unit_vector_fields(coords, dist)
τ_lift(A) = lift(A, derivative_basis(z_basis, 1), -1)
grad_T = grad(T) + ez * τ_lift(tau_T1)

problem = InitialValueProblem([T, tau_T1, tau_T2])
add_parameters!(problem; kappa=0.01, grad_T=grad_T, τ_lift=τ_lift)
add_equation!(problem, "∂t(T) - kappa*div(grad_T) + τ_lift(tau_T2) = 0")

# Boundary conditions
add_bc!(problem, "T(z=0) = 1")
add_bc!(problem, "T(z=1) = 0")

# Solver
solver = InitialValueSolver(problem, RK222(), dt=0.001)

# Initial conditions on this rank's local grid
z, x = local_grids(dist, z_basis, x_basis)
ensure_layout!(T, :g)
get_grid_data(T) .= 0.5 .+ 0.1 .* exp.(-((z .- 0.5).^2 .+ (x' .- π).^2) ./ 0.1)
ensure_layout!(T, :c)

for _ in 1:20
    step!(solver)
end

MPI.Finalize()
```

Run on one process with `julia --project=. heat_diffusion.jl`. On Unix, macOS,
or WSL, launch four ranks with MPI.jl's wrapper.

```bash
mpiexecjl --project=. -n 4 julia heat_diffusion.jl
```

For launcher setup and native Windows commands, see [Running with MPI](running_with_mpi.md).

## Extending the simulation

- Add velocity and pressure fields for [Rayleigh–Bénard convection](../tutorials/ivp_2d_rbc.md).
- Use [boundary conditions](../tutorials/boundary_conditions.md) to prescribe a flux or a moving wall.
- Save the temperature and compute diagnostics with [Analysis and Output](../tutorials/analysis_and_output.md).

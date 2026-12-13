# Example Gallery

Run the scripts below from the repository root. The [script index](index.md)
lists the example files and their hardware requirements.

## Fluid Dynamics

### 2D Rayleigh–Bénard Convection

Heat drives convection between two no-slip plates. Lifted tau fields enforce the wall
conditions in the first-order equations. The full script uses adaptive time steps and
measures heat transport. Follow the [convection tutorial](../tutorials/ivp_2d_rbc.md)
or [plot the temperature and kinetic energy](../notebooks/rayleigh_benard.md).

`examples/ivp/rayleigh_benard_2d.jl`

```julia
using Tarang
using Printf

# Parameters
Lx, Lz   = 4.0, 1.0
Nx, Nz   = 256, 64
Rayleigh = 2e6
Prandtl  = 1.0

kappa = (Rayleigh * Prandtl)^(-1/2)
nu    = (Rayleigh / Prandtl)^(-1/2)

# Bases
coords = CartesianCoordinates("x", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, Lx), dealias=3/2)
zbasis = ChebyshevT(coords["z"];  size=Nz, bounds=(0.0, Lz), dealias=3/2)
domain = Domain(dist, (xbasis, zbasis))

# Fields and tau variables
p = ScalarField(domain, "p");  b = ScalarField(domain, "b")
u = VectorField(domain, "u")
tau_p  = ScalarField(dist, "tau_p",  (), Float64)
tau_b1 = ScalarField(dist, "tau_b1", (xbasis,), Float64)
tau_b2 = ScalarField(dist, "tau_b2", (xbasis,), Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (xbasis,), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (xbasis,), Float64)

# First-order reduction with lift closures
ex, ez    = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(zbasis, 1)
τ_lift(A)  = lift(A, lift_basis, -1)
grad_u = grad(u) + ez * τ_lift(tau_u1)
grad_b = grad(b) + ez * τ_lift(tau_b1)

# Problem
problem = InitialValueProblem([p, b, u, tau_p, tau_b1, tau_b2, tau_u1, tau_u2])
add_parameters!(problem, kappa=kappa, nu=nu, Lz=Lz, ez=ez,
                grad_u=grad_u, grad_b=grad_b, τ_lift=τ_lift)

add_equation!(problem, "trace(grad_u) + tau_p = 0")
add_equation!(problem, "∂t(b) - kappa*div(grad_b) + τ_lift(tau_b2) = -u⋅∇(b)")
add_equation!(problem, "∂t(u) - nu*div(grad_u) + grad(p) - b*ez + τ_lift(tau_u2) = -u⋅∇(u)")

add_bc!(problem, "b(z=0) = Lz");  add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "b(z=Lz) = 0"); add_bc!(problem, "u(z=Lz) = 0")
add_bc!(problem, "integ(p) = 0")

solver = InitialValueSolver(problem, RK222(); dt=1e-5)
```

**Parameters to Try**:
- Ra = 10⁴ to 10⁷ (different convection regimes)
- Pr = 0.7 (air), 1.0 (water), 7.0 (oils)
- Aspect ratio = 1, 2, 4, 8

### Forced 2D Turbulence

The periodic vorticity field `ζ = Δψ` receives a random source `F` with a
Gaussian spectrum centered at `k_forcing`. Linear drag removes energy at
large scales and eighth-order hyperviscosity damps small scales. Use
`:vorticity_kinetic` so that the requested rate measures kinetic-energy
input. See [Stochastic Forcing](../pages/stochastic_forcing.md) for the
metric, diagnostics, and a short run of `examples/ivp/forced_2d_turbulence.jl`.

```math
\partial_t \zeta + \boldsymbol{u}\cdot\nabla\zeta
= -\mu\zeta - \nu\Delta^4\zeta + F.
```

This smaller version advances one step on a 64 × 64 grid.

```julia
using Tarang, Random

N, L, dt = 64, 2π, 0.001
domain = PeriodicDomain(N, N; L=(L, L))
ζ = ScalarField(domain, "ζ")
ψ = ScalarField(domain, "ψ")
u = VectorField(domain, "u")
tau_ψ = ScalarField(domain.dist, "tau_ψ", (), Float64)

problem = InitialValueProblem([ζ, ψ, u, tau_ψ])
add_parameters!(problem, nu=1e-20, drag=1e-3)
add_equation!(problem, "∂t(ζ) = -u⋅∇(ζ) - drag*ζ - nu*Δ⁴(ζ)")
add_equation!(problem, "Δ(ψ) + tau_ψ - ζ = 0")
add_equation!(problem, "u - skew(grad(ψ)) = 0")
add_bc!(problem, "integ(ψ) = 0")

forcing = StochasticForcing(
    field_size=(N, N), domain_size=(L, L), dt=dt,
    energy_injection_rate=0.1, injection_metric=:vorticity_kinetic,
    spectrum_type=:ring, k_forcing=8.0, dk_forcing=2.0,
    rng=MersenneTwister(42),
)
add_stochastic_forcing!(problem, :ζ, forcing)
solver = InitialValueSolver(problem, RK222(); dt)
store_prevsol!(forcing, ζ)
step!(solver)
@show work_stratonovich(forcing, ζ) / dt
```

The first step starts from rest and gives a rate close to 0.1. On a single
CPU process, the solver can warn about explicit damping and the global
matrix representation of `Gradient` and `Integrate`. When checking the
flow, verify the streamfunction and velocity constraints as well as the
forcing rate.

The full script uses a 512 × 512 grid by default, initializes vorticity
with noise, adapts the time step, and writes snapshots.

```bash
julia --project=. examples/ivp/forced_2d_turbulence.jl

# The domain is all-Fourier, so this one does decompose across ranks
mpiexecjl --project=. -n 4 julia examples/ivp/forced_2d_turbulence.jl
```

### Forced SQG Turbulence

Stochastic ring forcing drives surface buoyancy, and `alpha` sets the order
of hyperdiffusion. For unforced flow, see the [decaying SQG simulation and animation](../tutorials/sqg_turbulence.md).

`examples/ivp/forced_sqg_turbulence.jl`

```
∂t(θ) + u·∇(θ) = -ν (−Δ)^α θ + F
```

where ψ = (−Δ)^{−1/2} θ (SQG inversion) and u = skew(∇ψ).

```julia
using Tarang
using Printf

# Parameters
Nx, Ny  = 512, 512
Lx, Ly  = 2π, 2π
nu      = 1e-16          # Hyperdiffusion coefficient
alpha   = 4.0            # Dissipation exponent: (-Δ)^α
k_f     = 10.0           # Central forcing wavenumber
dk_f    = 2.0
ε       = 0.1            # Energy injection rate

domain = PeriodicDomain(Nx, Ny; L=(Lx, Ly))
dist   = domain.dist

θ     = ScalarField(domain, "θ")          # Surface buoyancy
ψ     = ScalarField(domain, "ψ")          # Streamfunction
u     = VectorField(domain, "u")
tau_ψ = ScalarField(dist, "tau_ψ", (), Float64)

forcing = StochasticForcing(
    field_size            = (Nx, Ny),
    domain_size           = (Lx, Ly),
    energy_injection_rate = ε,
    k_forcing             = k_f,
    dk_forcing            = dk_f,
    dt                    = 2e-3,
    spectrum_type         = :ring,
    enforce_hermitian     = true,
)

problem = InitialValueProblem([θ, ψ, u, tau_ψ])
add_parameters!(problem, nu=nu, alpha=alpha)

# SQG inversion: fraclap(ψ, 0.5) implements (-Δ)^{1/2}
add_equation!(problem, "∂t(θ) + nu*fraclap(θ, alpha) = -u⋅∇(θ)")
add_equation!(problem, "fraclap(ψ, 0.5) + tau_ψ - θ = 0")
add_equation!(problem, "u - skew(grad(ψ)) = 0")
add_bc!(problem, "integ(ψ) = 0")

add_stochastic_forcing!(problem, :θ, forcing)

solver = InitialValueSolver(problem, RK222(); dt=2e-3)
```

```bash
julia --project=. examples/ivp/forced_sqg_turbulence.jl
```

### [3D Rotating Rayleigh–Bénard Convection](@id gallery-rotating-convection)

Rotation adds a Coriolis acceleration `ez × u` to convection. Scaling time by
`H²/κ` and the momentum equation by `E/Pr` gives the Coriolis term unit coefficient.
The horizontal axes are periodic. A Chebyshev basis resolves the vertical walls.

`examples/ivp/rotating_rayleigh_benard_3d.jl`

```
∂t(θ) - Δ(θ)                         = -u⋅∇(θ)
E/Pr * ∂t(u) - E*Δ(u) + ∇(p) + ez×u = Ra*θ*ez - u⋅∇(u)
∇⋅u = 0
```

with no-slip, fixed-temperature walls: θ(z=0)=1, θ(z=1)=0, u(z=0,1)=0.

```julia
using Tarang
using Printf

# Parameters
Lx, Ly, Lz = 2.0, 2.0, 1.0
Nx, Ny, Nz  = 64, 64, 32
Ra  = 1e6;  Pr = 1.0;  Ek = 1e-3
EPr = Ek / Pr          # E/Pr prefactor on ∂t(u)

coords = CartesianCoordinates("x", "y", "z")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=Nx, bounds=(0.0, Lx), dealias=3/2)
ybasis = RealFourier(coords["y"]; size=Ny, bounds=(0.0, Ly), dealias=3/2)
zbasis = ChebyshevT(coords["z"];  size=Nz, bounds=(0.0, Lz), dealias=3/2)
domain = Domain(dist, (xbasis, ybasis, zbasis))

p = ScalarField(domain, "p");  θ = ScalarField(domain, "θ")
u = VectorField(domain, "u")
tau_p  = ScalarField(dist, "tau_p",  (), Float64)
tau_θ1 = ScalarField(dist, "tau_θ1", (xbasis, ybasis), Float64)
tau_θ2 = ScalarField(dist, "tau_θ2", (xbasis, ybasis), Float64)
tau_u1 = VectorField(dist, coords, "tau_u1", (xbasis, ybasis), Float64)
tau_u2 = VectorField(dist, coords, "tau_u2", (xbasis, ybasis), Float64)

ex, ey, ez = unit_vector_fields(coords, dist)
lift_basis  = derivative_basis(zbasis, 1)
τ_lift(A)   = lift(A, lift_basis, -1)
grad_u = grad(u) + ez * τ_lift(tau_u1)
grad_θ = grad(θ) + ez * τ_lift(tau_θ1)

problem = InitialValueProblem([p, θ, u, tau_p, tau_θ1, tau_θ2, tau_u1, tau_u2])
add_parameters!(problem,
    Ra=Ra, Ek=Ek, EPr=EPr, Lz=Lz, ex=ex, ey=ey, ez=ez,
    grad_u=grad_u, grad_θ=grad_θ, τ_lift=τ_lift)

add_equation!(problem, "trace(grad_u) + tau_p = 0")
add_equation!(problem, "∂t(θ) - div(grad_θ) + τ_lift(tau_θ2) = -u⋅∇(θ)")
add_equation!(problem, "EPr*∂t(u) - Ek*div(grad_u) + ∇(p) + ey*component(u, 1) - ex*component(u, 2) + τ_lift(tau_u2) = Ra*θ*ez - u⋅∇(u)")

add_bc!(problem, "θ(z=0) = Lz");  add_bc!(problem, "u(z=0) = 0")
add_bc!(problem, "θ(z=Lz) = 0"); add_bc!(problem, "u(z=Lz) = 0")
add_bc!(problem, "integ(p) = 0")

solver = InitialValueSolver(problem, RK222(); dt=1e-6)
```

With these parameters, buoyancy contributes `Ra/(E/Pr) = 10⁹` to the velocity tendency.
The initial step and CFL cap are both `10⁻⁶`.

Use `RK222()` for the singular mass matrix from the pressure and tau constraints.

Run this Fourier-first example in serial to keep its Chebyshev axis local.
See [Running with MPI](../getting_started/running_with_mpi.md) for distributed layouts.

```bash
julia --project=. examples/ivp/rotating_rayleigh_benard_3d.jl
```

**Parameters to Try**:
- Ek = 10⁻³ to 10⁻⁵ (rotation rate)
- Ra = 10⁵ to 10⁸ (supercriticality)
- Pr = 0.7 (air), 1.0, 7.0 (water)

### 3D Taylor–Green Vortex

Follow the [3D turbulence tutorial](../tutorials/ivp_3d_turbulence.md) to evolve
periodic Navier–Stokes flow. The [2D Taylor–Green notebook](../notebooks/taylor_green.md)
compares energy and enstrophy with their analytic decay.

### Shear and stratified flows

- Compare a [channel flow](../notebooks/channel_flow.md) with the Poiseuille profile.
- Track vorticity as a [Kelvin–Helmholtz shear layer](fluid_dynamics.md#Kelvin-Helmholtz-Instability) rolls up.
- Model [double-diffusive convection](fluid_dynamics.md#Double-Diffusive-Convection) or measure the frequency of [internal gravity waves](fluid_dynamics.md#Internal-Gravity-Waves).

## Heat Transfer

### 1D Heat Diffusion

Two lifted tau variables impose hot and cold Dirichlet walls on a Chebyshev
interval. Compare the decaying temperature perturbation with its exact solution.

```julia
using Tarang, Printf

coords = CartesianCoordinates("x")
dist   = Distributor(coords; dtype=Float64, device=CPU())

xbasis = ChebyshevT(coords["x"]; size=64, bounds=(0.0, 1.0))
domain = Domain(dist, (xbasis,))

T = ScalarField(domain, "T")

# One tau variable per boundary condition, lifted onto the derivative basis
tau_1 = ScalarField(dist, "tau_1", (), Float64)
tau_2 = ScalarField(dist, "tau_2", (), Float64)
lift_basis = derivative_basis(xbasis, 1)
l1 = lift(tau_1, lift_basis, -1)
l2 = lift(tau_2, lift_basis, -2)

problem = InitialValueProblem([T, tau_1, tau_2])
add_parameters!(problem, kappa=0.01, l1=l1, l2=l2)
add_equation!(problem, "∂t(T) - kappa*lap(T) + l1 + l2 = 0")

# Boundary conditions go through add_bc!, never add_equation!
add_bc!(problem, "T(x=0) = 1")
add_bc!(problem, "T(x=1) = 0")

solver = InitialValueSolver(problem, RK222(); dt=1e-3)

# Initial condition: the steady profile 1 - x plus one decaying sine mode
x, = local_grids(dist, xbasis)
ensure_layout!(T, :g)
get_grid_data(T) .= 1.0 .- x .+ 0.5 .* sin.(π .* x)
ensure_layout!(T, :c)

# run! drives the loop to stop_time using the solver's fixed dt (no CFL here).
run!(solver; stop_time=0.5)

# Exact solution: T = 1 - x + 0.5 sin(πx) exp(-κπ²t)
ensure_layout!(T, :g)
exact = 1.0 .- x .+ 0.5 .* sin.(π .* x) .* exp(-0.01 * π^2 * 0.5)
@printf("max error = %.2e\n", maximum(abs, Array(get_grid_data(T)) .- exact))
```

The maximum error is about `9.3e-12`, with both wall temperatures accurate to roundoff.

For steady heat conduction with mixed wall conditions, see [2D Poisson](../tutorials/lbvp_2d_poisson.md).

## Stability Analysis

Compute critical Rayleigh numbers, growth rates, and modes in the
[stability tutorial](../tutorials/eigenvalue_problems.md). The
[eigenvalue examples](eigenvalue_analysis.md) also cover plane Poiseuille flow.

## Atmospheric Flows

### 2D Quasi-Geostrophic Flow

Run decaying and forced barotropic flow on Apple Metal in the
[QG turbulence tutorial](../tutorials/qg_turbulence.md).

## Running Examples

```bash
# Clone repository
git clone https://github.com/SpectralFluid/Tarang.jl.git
cd Tarang.jl

# Install dependencies
julia --project -e 'using Pkg; Pkg.instantiate()'

# Run an example (serial)
julia --project=. examples/ivp/rayleigh_benard_2d.jl

# Run with MPI — only the all-Fourier examples are distributable; a Chebyshev
# axis must stay local, which rules out the Rayleigh-Bénard / channel examples.
mpiexecjl --project=. -n 4 julia examples/ivp/forced_2d_turbulence.jl
```

## Visualization

### During Simulation

An integer callback interval plots every `N` iterations.

```julia
using Plots

run!(solver; stop_time=t_end, cfl=cfl,
     callbacks=[
         on_interval(100) do s
             ensure_layout!(T, :g)
             T_grid = Array(get_grid_data(T))
             heatmap(T_grid')
             savefig("output/T_$(s.iteration).png")
         end
     ])
```

### Post-Processing

Read snapshot tasks from the NetCDF `vars` group with `group_ncread`. The first
axis indexes writes.

```julia
using Plots, Tarang

# webdocs-audit: skip - file is simulation output produced by one of the gallery examples.
file   = "snapshots/snapshots_s1/snapshots_s1.nc"
T_data = group_ncread(file, "vars", "T")        # (write, x, z)
t      = group_ncread(file, "time", "sim_time") # (write,)

# Animate
anim = @animate for n in 1:size(T_data, 1)
    heatmap(T_data[n, :, :]', clims=(0, 1), title="t = $(t[n])")
end
gif(anim, "animation.gif", fps=15)
```

`Tarang.group_variable_names(file, "vars")` lists the task names available in a file.

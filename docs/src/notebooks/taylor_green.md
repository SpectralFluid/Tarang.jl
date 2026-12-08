# Notebook: Taylor-Green Vortex

The 2D Taylor–Green vortex is an exact solution of incompressible
Navier–Stokes. Advection vanishes, so viscosity alone sets the decay rate.
Use it to check velocity, energy, and enstrophy against their analytic values.

Use vorticity and streamfunction on a periodic square.

```math
\begin{aligned}
\partial_t \zeta - \nu \Delta \zeta &= -\mathbf{u} \cdot \nabla \zeta \\
\Delta \psi &= \zeta \\
\mathbf{u} &= (-\partial_y \psi,\; \partial_x \psi)
\end{aligned}
```

The streamfunction formulation enforces incompressibility by construction, so no pressure
variable is needed.

## Setup

```julia
using Tarang
using Statistics
using Printf
using Plots
```

Tarang initializes MPI on import by default. The same script runs in serial or under MPI.

## Parameters

```julia
Re = 100.0       # Reynolds number
nu = 1.0 / Re    # Kinematic viscosity
L = 2π           # Domain size
N = 64           # Resolution
```

## Domain (Doubly Periodic)

```julia
coords = CartesianCoordinates("x", "y")
dist = Distributor(coords; dtype=Float64, device=CPU())

# Fourier bases for periodic boundaries
xbasis = RealFourier(coords["x"]; size=N, bounds=(0.0, L), dealias=3/2)
ybasis = RealFourier(coords["y"]; size=N, bounds=(0.0, L), dealias=3/2)

domain = Domain(dist, (xbasis, ybasis))
```

The default Fourier padding factor, `dealias=3/2`, resolves quadratic products.

## Fields

```julia
ζ     = ScalarField(domain, "ζ")      # Vorticity
ψ     = ScalarField(domain, "ψ")      # Streamfunction
u     = VectorField(domain, "u")      # Velocity
tau_ψ = ScalarField(dist, "tau_ψ", (), Float64)   # Gauge for the Poisson solve
```

`tau_ψ` pins the constant mode of `ψ`, which the Poisson equation leaves undetermined.

## Problem Definition

```julia
problem = InitialValueProblem([ζ, ψ, u, tau_ψ])
add_parameters!(problem, nu=nu)

add_equation!(problem, "∂t(ζ) - nu*lap(ζ) = -u⋅∇(ζ)")   # Vorticity transport
add_equation!(problem, "lap(ψ) + tau_ψ - ζ = 0")        # Poisson: Δψ = ζ
add_equation!(problem, "u - skew(grad(ψ)) = 0")         # u = (-∂y ψ, ∂x ψ)

add_bc!(problem, "integ(ψ) = 0")                        # Fix the constant in ψ
```

Register `nu` with `add_parameters!` before referring to it in an equation.

## Analytical Solution

The Taylor-Green initial condition and its exact time evolution:

```math
\begin{aligned}
\psi(x,y,t)   &= \phantom{-}\cos(x)\cos(y)\, e^{-2\nu t} \\
\zeta(x,y,t)  &= -2\cos(x)\cos(y)\, e^{-2\nu t} \\
u(x,y,t)      &= \phantom{-}\cos(x)\sin(y)\, e^{-2\nu t} \\
v(x,y,t)      &= -\sin(x)\cos(y)\, e^{-2\nu t}
\end{aligned}
```

Because ``\zeta = -2\psi``, the advection term ``\mathbf{u}\cdot\nabla\zeta`` vanishes
identically and the vortex decays at the pure viscous rate ``e^{-2\nu t}``. Energy and
enstrophy, being quadratic, decay twice as fast:

```math
E(t) = \tfrac{1}{4} L^2 e^{-4\nu t}, \qquad
Z(t) = \tfrac{1}{2} L^2 e^{-4\nu t}
```

(These are domain *integrals*, matching what `total_kinetic_energy` and `total_enstrophy`
return.)

## Initial Conditions

Initialize vorticity on the coordinate vectors from `local_grids`. Each rank
then writes its own slab.

```julia
x, y = local_grids(dist, xbasis, ybasis)

ensure_layout!(ζ, :g)
get_grid_data(ζ) .= -2 .* cos.(x) .* cos.(y')
ensure_layout!(ζ, :c)
```

Only `ζ` needs initializing: `ψ` and `u` are diagnosed from it by the constraint equations.

## Diagnostic Functions

```julia
area = L^2
KE_exact(t)  = 0.25 * area * exp(-4 * nu * t)
ENS_exact(t) = 0.5  * area * exp(-4 * nu * t)
```

`total_kinetic_energy(u)` and `total_enstrophy(u)` take a `VectorField` and return a `Float64`
(the domain integral). The un-prefixed `kinetic_energy(u)` and `enstrophy(u)` return the
corresponding `ScalarField`s if you want the spatial distribution.

## Solver

```julia
solver = InitialValueSolver(problem, RK443(); dt=0.01)
@show solver.rhs_plan.is_compiled   # true — the fast compiled RHS is in use

cfl = CFL(solver; initial_dt=0.01, cadence=10, safety=0.5, max_dt=0.05)
add_velocity!(cfl, u)
```

Register the velocity `VectorField` with the solver's CFL controller.

## Simulation

`run!` drives the loop: it applies the CFL controller, fires callbacks, and stops at
`stop_time`.

```julia
t_end = 10.0

times        = Float64[]
KE_numerical = Float64[]
KE_reference = Float64[]

function record!(s)
    t = s.sim_time
    push!(times, t)
    push!(KE_numerical, total_kinetic_energy(u))
    push!(KE_reference, KE_exact(t))
    @printf("t = %6.3f   KE = %.8f   exact = %.8f\n", t, KE_numerical[end], KE_reference[end])
end

run!(solver; stop_time=t_end, cfl=cfl, callbacks=[10 => record!], progress=false)
```

Output (abridged):

```
t =  0.139   KE = 9.81481264   exact = 9.81481264
t =  5.057   KE = 8.06222401   exact = 8.06222401
t =  9.974   KE = 6.62258755   exact = 6.62258755
```

## Results

### Energy Decay

```julia
plot(times, KE_numerical, label="Numerical", marker=:circle)
plot!(times, KE_reference, label="Analytical", linestyle=:dash)
xlabel!("Time")
ylabel!("Kinetic Energy")
title!("Taylor-Green Vortex Energy Decay (Re=$Re)")
```

### Error

```julia
relative_error = abs.(KE_numerical .- KE_reference) ./ KE_reference
@printf("max relative KE error = %.3e\n", maximum(relative_error))   # 9.734e-12

plot(times, relative_error,
    xlabel="Time",
    ylabel="Relative Error",
    title="Energy Error",
    yscale=:log10,
    legend=false
)
```

The remaining error is time-integration error from RK443, not spatial error — the Fourier
representation of the initial condition is exact. Checking the velocity field directly at
``t = 10``:

```julia
ensure_layout!(u, :g)
ux, uy = u.components
uxe =   cos.(x) .* sin.(y') .* exp(-2 * nu * solver.sim_time)
uye = .-sin.(x) .* cos.(y') .* exp(-2 * nu * solver.sim_time)

@printf("max|ux - exact| = %.3e\n", maximum(abs, get_grid_data(ux) .- uxe))   # 4.003e-12
@printf("max|uy - exact| = %.3e\n", maximum(abs, get_grid_data(uy) .- uye))   # 4.003e-12
@printf("enstrophy = %.6f  exact = %.6f\n",
        total_enstrophy(u), ENS_exact(solver.sim_time))   # 13.219147  13.219147
```

### Vorticity Visualization

```julia
ensure_layout!(ζ, :g)
heatmap(x, y, get_grid_data(ζ)',
    xlabel="x", ylabel="y",
    title="Vorticity at t = $(round(solver.sim_time, digits=2))",
    aspect_ratio=:equal, color=:balance
)
```

### Energy Spectrum

All axes are Fourier, so `power_spectrum` applies:

```julia
ps = power_spectrum(ζ)
@printf("peak bin: k = %.2f\n", ps.k[argmax(ps.power)])   # 1.50 — the |k| = √2 mode
```

## Running in Parallel

Launch the script on four ranks. The initialization uses local coordinates,
and the energy diagnostic reduces over the domain.

```bash
mpiexecjl --project=. -n 4 julia taylor_green.jl
```

Verified at 1, 2 and 4 ranks: the kinetic energy agrees with the analytical value to
roundoff (relative error ~5e-15 after 100 steps).

## The Three-Dimensional Taylor-Green Vortex

At `Re = 1600`, the 3D Taylor–Green vortex develops vortex stretching and
transitions to turbulence. Compare its energy and enstrophy with reference
data. The [3D turbulence tutorial](../tutorials/ivp_3d_turbulence.md) uses a
vorticity–vector potential formulation for a triply periodic box.

## Exercises

1. **Convergence study**: N = 16, 32, 64 — the spatial error is already at roundoff, so what
   you are really measuring is the RK443 temporal error. Vary `max_dt` instead.
2. **Reynolds number scan**: Re = 100, 400, 1600. The decay rate should track ``e^{-4\nu t}``
   exactly at every Re, since the solution is exact for all ``\nu``.
3. **Perturbed vortex**: add noise with `fill_random!(ζ, "g"; seed=42, scale=1e-2)` on top of
   the Taylor-Green field and watch the exact-solution agreement break down.
4. **Enstrophy budget**: compare `total_enstrophy(u)` against ``\tfrac{1}{2}L^2 e^{-4\nu t}``.

## References

- Taylor, G.I. & Green, A.E. (1937). Mechanism of the production of small eddies from large ones
- Brachet, M.E. et al. (1983). Small-scale structure of the Taylor-Green vortex

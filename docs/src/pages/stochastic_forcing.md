# Stochastic Forcing

Stochastic forcing adds a random source to an evolution equation. You choose
**which field to drive**, **which spatial scales to excite**, and **how much
energy to inject on average**. Tarang draws new random phases once per time
step and uses the same source at every Runge–Kutta stage of that step.

Use `StochasticForcing` on a periodic Fourier domain. If one direction has
walls, see [Fourier–Chebyshev domains](#Fourier–Chebyshev-domains). For a
prescribed function of position and time, use
[`DeterministicForcing`](../api/stochastic_forcing.md#DeterministicForcing).

## A first forced step

Start with a scalar field `q` at zero on a periodic square. To isolate the
effect of the forcing, leave out advection and diffusion. The equation string
contains only the deterministic part, `∂t(q) = 0`. Registering the source
adds it to the right-hand side, so the solver advances ``\partial_t q = F``.

Run this example in a single Julia process.

```julia
using Tarang, Random

N, L, dt = 32, 2π, 0.01
domain = PeriodicDomain(N, N; L=(L, L))
q = ScalarField(domain, "q")
problem = InitialValueProblem([q])
add_equation!(problem, "∂t(q) = 0")

forcing = StochasticForcing(
    field_size=(N, N), domain_size=(L, L), dt=dt,
    energy_injection_rate=0.1, injection_metric=:direct,
    spectrum_type=:band, k_forcing=6.0, dk_forcing=1.0,
    rng=MersenneTwister(42),
)
add_stochastic_forcing!(problem, :q, forcing)
solver = InitialValueSolver(problem, RK222(); dt)

store_prevsol!(forcing, q)
step!(solver)
work = work_stratonovich(forcing, q)
q_grid = grid_data!(q)
energy = sum(abs2, q_grid) / (2 * length(q_grid))
@show solver.sim_time energy work work / dt
@assert energy ≈ work
@assert work / dt ≈ mean_energy_injection_rate(forcing)
```

After one step, the time is **0.01**, the energy and work are both **0.001**,
and the rate is **0.1** to roundoff. Here energy means half the spatial mean
of `q²`. All of it came from the source. The selected band excludes the zero
and Nyquist modes, so changing the phases preserves the energy of this first
increment. On later steps the new forcing can reinforce or oppose the
existing field. The work in an individual step can even be negative.

If you only need the evolution, omit the diagnostic calls and use
`step!(solver)` or `run!(solver; stop_iteration=100)`. Register the forcing
**before building the solver** and leave its generation and application to
the solver. Adding the source again in the equation would count it twice.

## Choose what the rate measures

`energy_injection_rate` sets a nonnegative target ``\varepsilon`` per unit
time. The meaning of that number depends on `injection_metric`.

| Field receiving the source | Quantity you want to drive | Metric |
|:--|:--|:--|
| Scalar `q` | Half the spatial mean of `q²` | `:direct` (default) |
| 2D vorticity `ζ` | Enstrophy, half the spatial mean of `ζ²` | `:direct` |
| 2D vorticity `ζ = Δψ` | Kinetic energy, half the spatial mean of the squared speed | `:vorticity_kinetic` |

In the last row, each nonzero vorticity mode contributes to kinetic energy
with weight ``1/|\boldsymbol{k}|^2``. Register the forcing on `:ζ` and pass
`ζ` to the work diagnostics. Tarang applies the weight internally. For a
narrow ring near wavenumber 6, a kinetic-energy input of 0.1 corresponds to
an enstrophy input of roughly ``6^2 \times 0.1 = 3.6``. Use
`forcing_enstrophy_injection_rate(forcing)` for the exact value on your grid.

## Choose the spatial scales

Set `field_size` to the global physical grid size, available as
`get_scaled_shape(q)`. Set `domain_size` to the physical lengths of the
periodic directions. The default length is ``2\pi`` on each axis.

A mode with ``m`` wavelengths across a box of length ``L`` has wavenumber
``2\pi m/L``. To excite six wavelengths across a box of length 1, use
`k_forcing=6 * 2π`. On the example's ``2\pi`` square, `k_forcing=6.0` does
the same job. In multiple dimensions the spectrum uses the magnitude
``k = |\boldsymbol{k}|``.

| `spectrum_type` | Which modes receive power? |
|:--|:--|
| `:ring` (default) | A Gaussian centered at `k_forcing`. Its power has standard deviation `dk_forcing` and extends beyond that width. |
| `:band` | Equal power where `abs(k - k_forcing) < dk_forcing`. The first example selects `5 < k < 7`. |
| `:lowk` | Equal power where `0 < k < k_forcing`. The width is ignored. |
| `:kolmogorov` | Gaussian ring power multiplied by `k / k_forcing`, cut off at `k_forcing + dk_forcing`. |

Every spectrum leaves the zero mode unforced. Use a positive width when
the spectrum takes one and a positive center for `:kolmogorov`. If a sharp
band misses every nonzero mode, widen it or move its center onto a resolved
mode. Tarang rejects an empty spectrum with a positive target rate.

### Compare the four spectra

These plots use the [first example](#A-first-forced-step) with its 32 × 32
grid, `k_forcing=6`, `dk_forcing=1`, and `:direct` input rate of 0.1.
Only `spectrum_type` changes. The vertical axis shows the percentage of
the total input assigned to **one Fourier mode** at wavenumber ``k``.

![Power per Fourier mode for the Gaussian ring, sharp band, low-wavenumber and Kolmogorov spectra. The ring peaks at 6, the band selects 5 < k < 7, and the other two cut off at 6 and 7.](../assets/figures/forcing/forcing_spectra.svg)

The dots mark sampled grid values along each curve. The dashed line marks
``k=6``. Each inset shows the central part of the Fourier plane, from
−10 to 10 on both axes, with zero frequency at the center.

The sharp band splits the input equally among **64 modes** (1.5625% each).
The Gaussian ring spreads it over more modes, so its peak is lower
(about 1.06%).

[Download PNG](../assets/figures/forcing/forcing_spectra.png) ·
[Download SVG](../assets/figures/forcing/forcing_spectra.svg) ·
[All Fourier modes (CSV)](../assets/figures/forcing/forcing_spectra.csv)

The [plotting script](https://github.com/SpectralFluid/Tarang.jl/blob/main/docs/figures/stochastic_forcing.jl)
squares the amplitudes returned by `get_forcing_spectrum` and checks that
the mode contributions sum to the target rate. To regenerate the figure
from the repository root, run

```bash
julia --project=docs/figures -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs/figures docs/figures/stochastic_forcing.jl
```

## Measure the input over time

`mean_energy_injection_rate(forcing)` returns the **configured target**.
To measure the **realized rate**, sum the work over the interval and divide
by the elapsed simulation time. This also works when the time step varies.

Continue with the solver from [the first example](#A-first-forced-step).

```julia
function measure_rate!(solver, forcing, q, steps)
    start_time = solver.sim_time
    total_work = 0.0
    for _ in 1:steps
        store_prevsol!(forcing, q)
        step!(solver)
        total_work += work_stratonovich(forcing, q)
    end
    return total_work / (solver.sim_time - start_time)
end

@show measure_rate!(solver, forcing, q, 100)
```

Compute the work before the next draw replaces the cached source. In this
undamped example the field accumulates random increments. Compare independent
runs to estimate the ensemble mean. In a statistically steady flow, average
over many steps after the initial transient and compare the input with the
energy removed by drag and dissipation.

- **Stratonovich work** uses the midpoint of the field before and after the
  step. Call `store_prevsol!` before **each** step. Without an initial
  snapshot, `work_stratonovich` returns zero.
- **Itô work** uses the pre-step field and adds ``\varepsilon\,\Delta t``.
  Save a separate copy before advancing and pass that copy to `work_ito`
  after the draw. The [API example](../api/stochastic_forcing.md#Worked-Example)
  shows both calculations.
- **Instantaneous power** pairs the field you pass with the current source.
  For average power over one step, divide the midpoint work by that step's
  duration.

These work and power functions support `StochasticForcing`. They handle the
missing conjugate modes in real Fourier transforms automatically.

## Forced 2D turbulence

The [forced turbulence script](https://github.com/SpectralFluid/Tarang.jl/blob/main/examples/ivp/forced_2d_turbulence.jl)
advects vorticity, solves for the streamfunction and velocity, and removes
energy through linear drag and eighth-order hyperviscosity. It uses
`:ring` and `:vorticity_kinetic` to inject kinetic energy around a chosen
wavenumber.

For a short CPU run from the repository root, use a smaller grid and move
the ring inside its resolved range.

```bash
TARANG_FORCED_2D_NX=64 TARANG_FORCED_2D_KF=8 TARANG_FORCED_2D_EPSILON=0.1 \
TARANG_FORCED_2D_MAX_DT=0.001 TARANG_FORCED_2D_STOP_ITERATION=10 \
TARANG_FORCED_2D_LOG_INTERVAL=5 julia --project=. examples/ivp/forced_2d_turbulence.jl
```

The script prints the maximum absolute vorticity at steps 5 and 10. This
short run checks that the model advances. The script treats drag and
hyperviscosity explicitly, so check the time step again when increasing
the grid size or dissipation. Set
`TARANG_FORCED_2D_DEVICE=gpu` for CUDA. See the
[example gallery](../examples/gallery.md#Forced-2D-Turbulence) for the
equations and the [QG tutorial](../tutorials/qg_turbulence.md) for a visual
comparison of forced and decaying flows.

## Fourier–Chebyshev domains

Use `SeparableStochasticForcing` when the final axis is a `ChebyshevT`
basis. Each draw consists of a random horizontal pattern multiplied by the
same vertical profile. In this channel the profile ``z(1-z)`` vanishes at
both walls. The [tau terms](tau_method.md) enforce the boundary conditions
on the diffusing scalar `b`.

```julia
using Tarang, Random

Nx, Nz, Lx, dt = 16, 12, 2π, 0.01
coords = CartesianCoordinates("x", "z")
dist = Distributor(coords; dtype=Float64)
xb = RealFourier(coords["x"]; size=Nx, bounds=(0.0, Lx))
zb = ChebyshevT(coords["z"]; size=Nz, bounds=(0.0, 1.0))
b = ScalarField(Domain(dist, (xb, zb)), "b")
tau1 = ScalarField(dist, "tau1", (xb,), Float64)
tau2 = ScalarField(dist, "tau2", (xb,), Float64)
_, ez = unit_vector_fields(coords, dist)
lift_basis = derivative_basis(zb, 1)
tau_lift(A) = lift(A, lift_basis, -1)
grad_b = grad(b) + ez * tau_lift(tau1)

problem = InitialValueProblem([b, tau1, tau2])
add_parameters!(problem; grad_b, tau_lift)
add_equation!(problem, "∂t(b) - div(grad_b) + tau_lift(tau2) = 0")
add_bc!(problem, "b(z=0) = 0")
add_bc!(problem, "b(z=1) = 0")

forcing = SeparableStochasticForcing(
    fourier_size=(Nx,), domain_size=(Lx,),
    chebyshev_basis=zb, chebyshev_profile=z -> z * (1 - z),
    energy_injection_rate=0.05, injection_metric=:direct,
    k_forcing=4.0, dk_forcing=1.0, dt=dt,
    rng=MersenneTwister(42),
)
add_stochastic_forcing!(problem, :b, forcing)
solver = InitialValueSolver(problem, RK222(); dt)
step!(solver)
@assert size(get_cached_forcing(forcing)) == (Nx, Nz)
@assert 0 < maximum(abs, grid_data!(b)) < Inf
```

Only the Fourier axes go into `fourier_size` and `domain_size`. For two
periodic directions use `(Nx, Ny)` and `(Lx, Ly)`. The final size comes from
`chebyshev_basis`. Supply a function of physical position or a vector of
`Nz` Chebyshev **coefficients**. Tarang normalizes the profile to unit mean
square using quadrature, so set the strength with `energy_injection_rate`.

This constructor supports only `:direct`. A bounded direction requires a
model-specific inversion to convert vorticity into kinetic energy. The
Fourier weight alone cannot do that.

## Supported timesteppers

Start with `RK222()`. Other choices include `RK443()`, `ETD_RK222()`,
`CNAB1()`, and `SBDF1()` when they suit your equation and device. Schemes
that reuse old stochastic terms change the noise statistics. Tarang rejects
them before drawing a source. See the
[compatibility list](../api/stochastic_forcing.md#Automatic-registration-and-timestepper-compatibility).

The random source scales as ``1/\sqrt{\Delta t}``. Its contribution to the
field over a step scales as ``\sqrt{\Delta t}``, so the variance of the
increment is proportional to elapsed time. Drawing fresh phases at every
stage would change that variance.

For adaptive steps, pass the new duration to `step!(solver, dt_new)` or
use `run!` with a [CFL controller](timesteppers.md#With-CFL). Tarang updates the
registered forcing automatically. Only a custom integration loop needs
[`set_dt!` and manual generation](../api/stochastic_forcing.md#Worked-Example).

## Registration and reproducibility

- For a vector or tensor, register the component name, such as `:u_x`.
  Registering again on the same component replaces its previous source.
- Pass a seeded generator such as `MersenneTwister(42)` to repeat a run.
  Each forcing has a private random stream. Use different seeds for
  independent sources.
- Match the field's precision and use `architecture=q.dist.architecture` for
  [GPU runs](gpu_computing.md). Keep `enforce_hermitian=true` for real fields.
- Under [MPI](parallelism.md), register on every rank in the field's
  communicator with the global grid size. Pass the field itself to the
  diagnostics so Tarang can reduce the work across ranks.

## Checkpoint and restart

Recreate the same problem and forcing configuration, register the source,
build the solver, then call `load_state!`. Solver checkpoints preserve the
random generator, draw, time step, and draw time. The initial seed may differ.
Use the same Julia major and minor version and call `store_prevsol!` again
before measuring the next step. See [Checkpoint and restart](../api/io.md#Checkpoint-and-restart)
for details.

## Troubleshooting

| Symptom | What to check |
|:--|:--|
| Registration reports a grid mismatch | Compare `forcing.field_size` with `get_scaled_shape(q)`. A half spectrum or a local MPI slab can be smaller. |
| The source acts at the wrong scale | Check the physical lengths in `domain_size` and convert mode numbers with `2π / L`. |
| The cached draw looks unchanged | Compare copies taken after different steps. `get_cached_forcing` returns a buffer that Tarang reuses. |
| Measured work is always zero | Save the forced field before each step and measure immediately afterward, before resetting the cache. |
| Energy keeps growing | A source alone adds energy on average. Check the chosen metric and whether drag or dissipation removes enough energy. |

## Further reading

- [Stochastic forcing API](../api/stochastic_forcing.md)
- [GeophysicalFlows.jl stochastic forcing](https://fourierflows.github.io/GeophysicalFlowsDocumentation/stable/stochastic_forcing/)
- [GeophysicalFlows.jl forced 2D Navier–Stokes example](https://fourierflows.github.io/GeophysicalFlowsDocumentation/stable/literated/twodnavierstokes_stochasticforcing/)

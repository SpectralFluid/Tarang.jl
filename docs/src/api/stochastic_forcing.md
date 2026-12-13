# Stochastic Forcing API

For a runnable solver and a guide to choosing the injection rate, start with
[Stochastic Forcing](../pages/stochastic_forcing.md). The [worked example](#Worked-Example)
below shows how to generate a draw and measure its work without a solver.

## Types

All forcing objects subtype `Forcing`. The two random sources subtype
`StochasticForcingType`. A prescribed function of position and time uses
`DeterministicForcingType`.

| Source | Domain | Time dependence |
|:--|:--|:--|
| `StochasticForcing` | One to three Fourier axes | One random draw per step |
| `SeparableStochasticForcing` | Fourier axes followed by one `ChebyshevT` axis | One horizontal draw per step and a fixed profile |
| `DeterministicForcing` | A field with a grid-to-coefficient transform | A function evaluated at each distinct stage time |

### StochasticForcing

```@docs
StochasticForcing
```

The constructor takes keyword arguments. Only `field_size` is required.

| Keyword | Default | Meaning |
|:--|:--|:--|
| `field_size` | Required | Tuple of global physical grid sizes, such as `(64, 64)` or `(64,)` |
| `domain_size` | `nothing` | Tuple of physical lengths, defaulting to `2π` on each Fourier axis |
| `energy_injection_rate` | `1.0` | Nonnegative target rate ``\varepsilon`` |
| `forcing_rate` | `nothing` | Alias for `energy_injection_rate` that takes precedence when supplied |
| `injection_metric` | `:direct` | Quadratic quantity used for normalization and work |
| `k_forcing` | `4.0` | Center or cutoff wavenumber in radians per unit length |
| `dk_forcing` | `1.0` | Width in the same units as `k_forcing` |
| `spectrum_type` | `:ring` | Spatial distribution of power |
| `dt` | `0.01` | Initial time step, positive when drawing |
| `rng` | `Random.MersenneTwister()` | Generator used to seed a private stream |
| `enforce_hermitian` | `true` | Pair conjugate modes to produce a real physical source |
| `architecture` | `CPU()` | Match the target field's `dist.architecture` |
| `dtype` | Device default | Real precision of the spectrum, `Float64` by default on CPU and `Float32` on Metal |

If both rate keywords disagree and `energy_injection_rate` differs from
its default, Tarang warns and uses `forcing_rate`. Prefer a single rate
keyword. The properties `forcing_rate` and `spectrum` alias
`energy_injection_rate` and `forcing_spectrum`. The properties
`is_stochastic` and `is_gpu` report the source type and device.

### Spectrum and normalization

Let ``k=|\boldsymbol{k}|``, ``k_f`` be `k_forcing`, and ``\delta_f`` be
`dk_forcing`. Define ``G(k)=\exp[-(k-k_f)^2/(4\delta_f^2)]``. The constructor
first builds the following **amplitudes** on the full Fourier grid.

| `spectrum_type` | Unnormalized amplitude at nonzero ``k`` |
|:--|:--|
| `:ring` or `:isotropic` | ``G(k)`` |
| `:band` or `:bandlimited` | 1 for ``k_f-\delta_f < k < k_f+\delta_f``, zero elsewhere |
| `:lowk` | 1 for ``k < k_f``, zero elsewhere |
| `:kolmogorov` | ``\sqrt{k/k_f}\,G(k)`` for ``k < k_f+\delta_f``, zero elsewhere |

The width must be positive except for `:lowk`, which ignores it.
`:kolmogorov` also requires `k_forcing > 0`. Tarang sets the zero mode to
zero. A positive rate with no representable nonzero modes raises `ArgumentError`.

See the [computed spectra](../pages/stochastic_forcing.md#Compare-the-four-spectra)
for the power per Fourier mode and the corresponding two-dimensional maps.

The stored amplitude is ``\sqrt{\hat Q_k}``. With Tarang's unnormalized
Fourier coefficients and ``M`` physical grid points, its normalization is

```math
\varepsilon = \frac{1}{2M^2}\sum_{\boldsymbol{k}\ne 0} w_k\,\hat Q_k,
\qquad
w_k =
\begin{cases}
1 & \text{direct},\\
k^{-2} & \text{vorticity kinetic energy}.
\end{cases}
```

`:direct` measures half the spatial mean square of the forced variable.
`:vorticity_kinetic` measures kinetic-energy input when the forced variable
is 2D vorticity and ``\zeta=\Delta\psi``. Both use the same weights in the
[work calculation](#Work-Calculation).

For a real field, keep `enforce_hermitian=true`. Each conjugate pair
satisfies ``\hat F_{-k}=\hat F_k^*``. Self-conjugate modes use
`sqrt(2) * real(z)` to preserve their expected power. Set
`enforce_hermitian=false` for independent phases on a complex field.

### SeparableStochasticForcing

```@docs
SeparableStochasticForcing
```

Use the same keywords as `StochasticForcing` with these changes.

| Keyword | Meaning |
|:--|:--|
| `fourier_size` | Replaces `field_size`. Supply only the periodic sizes, such as `(Nx,)` or `(Nx, Ny)`. |
| `domain_size` | Optional lengths of the Fourier directions only. |
| `chebyshev_basis` | The target field's final `ChebyshevT` basis. |
| `chebyshev_profile` | A function of physical position or a vector of Chebyshev coefficients of length `chebyshev_basis.meta.size`. |
| `injection_metric` | Only `:direct` is supported. |

A function is sampled on the physical Chebyshev grid and transformed once.
Both inputs must have finite values and nonzero quadrature mean square.
Tarang rescales the profile to unit mean square. With ``p_n`` the resulting
Chebyshev coefficients and ``\hat\xi`` the random Fourier draw, the source is

```math
\hat F(k_1,\ldots,k_d,n,t)=\hat\xi(k_1,\ldots,k_d,t)\,p_n.
```

For this normalization, `M = prod(fourier_size)`. The spectrum has
shape `fourier_size` and the cached draw has shape `(fourier_size..., Nz)`.
Only the Fourier axes can use real-FFT half spectra. See the
[channel example](../pages/stochastic_forcing.md#Fourier–Chebyshev-domains).

### DeterministicForcing

```@docs
DeterministicForcing
```

`DeterministicForcing(forcing_function, field_size; parameters, architecture, dtype)`
takes a function of `(grid..., t, parameters)` that returns an array of
exactly `field_size`. Use broadcasting over the coordinate arrays. The
constructor copies the optional symbol-keyed parameters into a
`Dict{Symbol, Any}`. The default architecture is `CPU()` and the precision
follows the device default.

Register with `add_stochastic_forcing!(problem, :q, forcing)`. Match the
target architecture and the **local** physical grid on each rank. For a
scaled field use `size(grid_data!(q))`. The solver transforms the result to
coefficient space and can reuse it at repeated evaluations of the same
stage time within a step.

At restart, changing or removing a deterministic source causes multistep
methods to rebuild their history from the loaded fields. Pass numerical
settings through `parameters` so the restart check can compare them.

## Forcing Generation

### Automatic registration and timestepper compatibility

```@docs
add_stochastic_forcing!
has_stochastic_forcing
get_stochastic_forcing
```

`has_stochastic_forcing` and `get_stochastic_forcing` also see registered
deterministic sources. The lookup index counts each scalar component of a
vector or tensor separately, in solver state order.

Each stochastic constructor draws one seed from `rng` for a private `MersenneTwister`.
Registration starts a fresh stream and discards any earlier preview.
Under MPI, rank 0 broadcasts the seed on the target field's communicator
**at registration**. All participating ranks must register in the same
order. To preview the first step, call `generate_forcing!` after registration
with the solver's start time and the same step size.

For registered stochastic sources, the solver keeps one draw across stages, updates
`dt` automatically, and restores the previous draw and random generator if
the stage calculation throws. Use a supported one-step scheme such as
`RK222`, `RK443`, or `ETD_RK222`. First-order `CNAB1` and `SBDF1` are
also compatible with white noise.

Tarang rejects `CNAB2`, `MCNAB2`, `CNLF2`, `SBDF2`, `SBDF3`, `SBDF4`,
`DiagonalIMEX_SBDF2`, `ETD_CNAB2`, and `ETD_SBDF2` before drawing a source.
These schemes mix values from multiple time levels, changing the temporal
correlation or variance. This restriction applies to stochastic sources.

### `generate_forcing!`

```@docs
generate_forcing!
```

For either stochastic type, a call at substep 1 creates a draw unless
`t == forcing.last_update_time`. Later substeps return the same buffer.
Call substep 1 first and use `copy` to retain an earlier draw. Cache times
use `Float64` even for a `Float32` spectrum. The time step must be positive.

### `apply_forcing!`

```@docs
apply_forcing!
```

Use this in a custom integrator. Each call **adds** to the right-hand side,
so start each stage with its own deterministic terms. For a registered
source the solver does this already.

The field method accepts both stochastic types. The complex array method
accepts `StochasticForcing` and selects the matching full or real-FFT
half spectrum. A distributed `PencilArray` supplies the local mode ranges.
For distributed GPU buffers, pass the field itself to preserve those offsets.
Without registration, use matching seeds and draw sequences on every rank.

## Configuration

### `set_dt!`

```@docs
set_dt!
```

### `reset_forcing!`

```@docs
reset_forcing!
```

Both functions support Fourier and separable stochastic sources.
For reproducible continuation, use a [solver checkpoint](io.md#Checkpoint-and-restart).
A version 1 `Float32` checkpoint retains its cached draw and generator
state. New draws use the corrected spectrum normalization.

## Work Calculation

These functions take a `StochasticForcing` and either the **forced scalar
field** or its complex Fourier coefficients in matching precision. Use the
field for distributed GPU data. Under MPI, a field or `PencilArray` lets
Tarang reduce the local contributions across the correct communicator.
Every participating rank receives the global result.

For the current source ``\hat F`` and a field with coefficients ``\hat q``,
the weighted power is

```math
P(q) = \frac{1}{M^2}\,\operatorname{Re}\sum_k m_k w_k\,
       \hat q_k\,\hat F_k^* .
```

The weight ``w_k`` comes from the [injection metric](#Spectrum-and-normalization).
A full spectrum has ``m_k=1``. In a real-FFT half spectrum, modes with an
omitted partner have ``m_k=2``. The zero frequency and the Nyquist endpoint
of an even-length axis have ``m_k=1``.

### `store_prevsol!`

```@docs
store_prevsol!
```

### `work_stratonovich`

```@docs
work_stratonovich
```

### `work_ito`

```@docs
work_ito
```

## Diagnostics

| Function | Fourier | Fourier–Chebyshev |
|:--|:--|:--|
| `mean_energy_injection_rate`, `energy_injection_rate` | Target rate | Target rate |
| `get_forcing_spectrum` | Full amplitude spectrum | Fourier amplitude spectrum |
| `get_cached_forcing` | Full draw | Draw including the vertical profile |
| `store_prevsol!`, `work_stratonovich`, `work_ito`, `instantaneous_power` | Supported | Unavailable |
| `forcing_enstrophy_injection_rate` | 2D vorticity | Unavailable |

### `mean_energy_injection_rate`

```@docs
mean_energy_injection_rate
```

`energy_injection_rate(forcing)` returns the same target. To measure the
realized rate, divide accumulated work by elapsed simulation time.

### `instantaneous_power`

```@docs
instantaneous_power
```

### `forcing_enstrophy_injection_rate`

```@docs
forcing_enstrophy_injection_rate
```

The function warns and returns zero outside two dimensions.

### `get_forcing_spectrum`

```@docs
get_forcing_spectrum
```

### `get_cached_forcing`

```@docs
get_cached_forcing
```

The spectrum and draw accessors return the underlying arrays on the chosen
device. Copy them before modifying them. For `StochasticForcing`,
`get_forcing_real(forcing)` returns the real part of the **Fourier
coefficients**. To inspect a source in physical space, apply it to an empty
field and call `grid_data!` on that field.

### Inspecting a source

| Property | What it holds |
|:--|:--|
| `wavenumbers` | One CPU vector per Fourier axis, in FFT order |
| `forcing_spectrum` | Real amplitudes on the chosen device, without time-step scaling |
| `random_phases` | The phase buffer used to generate a draw |
| `cached_forcing` | Complex coefficients of the current source |
| `last_update_time` | A `Float64` time stamp, initially `-Inf` |
| `prevsol` | The saved pre-step coefficients for Fourier work, initially `nothing` |
| `rng` | The private random generator used for the next draw |

## Spectrum Building Utilities

### `build_wavenumbers`

```@docs
build_wavenumbers
```

The spacing on a periodic axis of length ``L`` is ``2\pi/L``. For example,
`build_wavenumbers((8,), (2π,), Float64)[1]` returns
`[0.0, 1.0, 2.0, 3.0, 4.0, -3.0, -2.0, -1.0]`.

### `compute_forcing_spectrum`

```@docs
compute_forcing_spectrum
```

The constructor obtains the wavenumbers from `domain_size`. When calling
this utility directly, supply those wavenumbers in FFT order. It returns
a real CPU array of amplitudes, before transfer to the target device.

## Worked Example

A custom integrator can advance a vorticity field with only a stochastic
source. This example stores a full array of complex Fourier coefficients.
Each step uses the same draw for the update and both work calculations.

```julia
using Tarang, Random

forcing = StochasticForcing(
    field_size=(32, 32), domain_size=(2π, 2π),
    energy_injection_rate=0.1, injection_metric=:vorticity_kinetic,
    spectrum_type=:ring, k_forcing=6.0, dk_forcing=1.0,
    rng=MersenneTwister(7),
)

function compare_work!(forcing, time_steps)
    ζ = zeros(ComplexF64, forcing.field_size)
    ζ_old = similar(ζ)
    t = midpoint_work = ito_work = 0.0
    for dt in time_steps
        set_dt!(forcing, dt)
        copyto!(ζ_old, ζ)
        store_prevsol!(forcing, ζ)
        F = generate_forcing!(forcing, t, 1)
        @assert generate_forcing!(forcing, t, 2) === F
        ζ .+= dt .* F
        midpoint_work += work_stratonovich(forcing, ζ)
        ito_work += work_ito(forcing, ζ_old)
        t += dt
    end
    return (midpoint=midpoint_work / t, ito=ito_work / t)
end

rates = compare_work!(forcing, repeat([0.001, 0.0005], 100))
@show rates
@show mean_energy_injection_rate(forcing)
@show forcing_enstrophy_injection_rate(forcing)
```

Both estimates use the same pre-step vorticity. The midpoint diagnostic
keeps its own copy through `store_prevsol!`. The Itô diagnostic reads
`ζ_old` directly. A single random trajectory can give a different rate
from the kinetic-energy target of 0.1. The enstrophy rate is a separate
quantity determined by the spectrum.

## Index

```@index
Pages = ["stochastic_forcing.md"]
```

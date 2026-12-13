# Generalized Quasi-Linear (GQL) Approximation

A jet can steer smaller eddies, and the eddies can push back on the jet.
The generalized quasi-linear (GQL) approximation keeps both effects while
simplifying how eddies interact with one another. You choose a cutoff `Λ`
that separates long and short waves **along the jet**.

Tarang gives you two operations for building a GQL model.

1. **Split the field** into low and high Fourier modes. Adding the two
   parts recovers the original field exactly.
2. **Project the nonlinear products** when you evaluate the right-hand
   side of your equation. This step determines which interactions survive.
   It is the only step that changes the dynamics.

## Which modes belong to each group?

Take `x` along the jet (the *zonal* direction). Tarang uses the first array
dimension for `x`. On a periodic domain of length ``L_x``, Fourier mode
``m`` has zonal wavenumber ``k_x = 2\pi m/L_x``. Its wave repeats
``|m|`` times along `x`.

- **Low (L)** modes satisfy ``|k_x| \leq \Lambda``. Tarang calls these `large`.
- **High (H)** modes satisfy ``|k_x| > \Lambda``. Tarang calls these `small`.

Every value of ``k_y`` and, in 3D, ``k_z`` is allowed in each group.
The low modes therefore form a vertical strip in the Fourier plane.
A blue circle marks a low mode and an orange square marks a high mode.

![Fourier modes on a 13 by 13 grid. The low group grows from the central column at cutoff zero to five columns at cutoff two and all columns at cutoff six.](../assets/figures/gql/cutoff.svg)

Each panel shows the same ``13 \times 13`` grid on a
``2\pi \times 2\pi`` domain. Only the cutoff changes.

- **Quasi-linear (QL), `Λ = 0`.** The low field is the average along `x`.
  It can still vary with `y`. Eddies can drive this mean flow.
- **GQL, `Λ = 2`.** Modes with ``k_x = 0, \pm1, \pm2`` join the low group.
  The flow that steers the eddies can now vary along `x`.
- **Fully nonlinear, `Λ = 6` on this grid.** Every mode is low, so all
  resolved quadratic interactions survive the GQL projection.

## Split a field into two waves

Consider two waves with the same total wavenumber ``\sqrt{29}``. Follow a
horizontal line across each panel. The first wave repeats twice along `x`,
so it lies **on** the cutoff `Λ = 2` and belongs to L. The second repeats
five times and belongs to H. All three panels use the same color scale.

![The original field is the sum of two plane waves. The low component has wavevector (2, 5) and the high component has wavevector (5, 2).](../assets/figures/gql/split.svg)

```julia
using Tarang, FFTW

N = 64
x = 2π .* (0:N-1) ./ N
a = [cos(2xi + 5yj) for xi in x, yj in x]
b = [0.5cos(5xi + 2yj) for xi in x, yj in x]
f = a + b

gql = GQLDecomposition(size(f), (2π, 2π); Λ=2)
f_hat = rfft(f)
lo, hi = decompose!(gql, f_hat)
fL, fH = irfft(lo, N), irfft(hi, N)

@assert fL ≈ a && fH ≈ b
@assert fL + fH ≈ f
@assert count_large_modes(gql) == 192
@assert count_small_modes(gql) == 1920
```

The cutoff diagram shows positive and negative wavenumbers. For a real
field, `rfft` stores only the nonnegative first-axis wavenumbers. Here the
spectrum has size `(33, 64)`. Each of the three low values of ``k_x``
(0, 1, 2) has 64 possible values of ``k_y``. That gives
``3 \times 64 = 192`` stored low coefficients.

!!! note "Reusing a decomposition"
    `decompose!` leaves `f_hat` intact and returns two work arrays. The next
    `decompose!` on the same `gql` overwrites both. Use `copy(lo)` and
    `copy(hi)` if you need them after splitting another field.

Pass the **physical** size to `GQLDecomposition`. Use `(Lx,)` for a 1D
domain and `(Lx, Ly)` for 2D or 3D. For a `Float32` field or a device
array, pass `array_like=f` to match the work arrays to the input. The
default real type is `Float64`.

## Which interactions survive?

Multiplying two Fourier waves adds their **signed** wavenumbers. For
example, ``4+(-3)=1`` and ``4+3=7``. Even when both inputs are high, their
product can feed a low mode. To decide whether to keep a contribution,
check **both the input pair and the output**.

- Two inputs from the **same group** feed only L. This includes the
  feedback of high modes on the low flow.
- Inputs from **different groups** feed only H. This describes how the
  low flow and the high modes interact to change the high field.

![Signed zonal wavenumber sums at cutoff two. Low plus low and high plus high keep low outputs only. A mixed pair keeps high outputs only. Outlined results are discarded.](../assets/figures/gql/interactions.svg)

Each number is a signed ``k_x`` at `Λ = 2`. Filled results survive.
Outlined results are omitted for that input pair. Other pairs can still
feed the same output mode.

The bottom row shows what GQL adds to QL. At `Λ = 0`, the mean has
``k_x=0``, so interacting with it leaves an eddy's zonal wavenumber
unchanged. At `Λ = 2`, a long wave with ``k_x=2`` can couple two eddies
with ``k_x=3`` and ``k_x=5`` through ``3+2=5``.

Try the middle row with two real cosines. Their product is
``\tfrac12\cos(x) + \tfrac12\cos(7x)``. The high–high interaction keeps
only the first term.

```julia
using Tarang, FFTW

N = 32
x = 2π .* (0:N-1) ./ N
gql = GQLDecomposition((N,), (2π,); Λ=2)
product_hat = rfft(cos.(4 .* x) .* cos.(3 .* x))
project_large!(gql, product_hat)
@assert irfft(product_hat, N) ≈ 0.5 .* cos.(x)
```

`project_large!` zeros the high coefficients in its argument.
`project_small!` zeros the low ones. Both modify and return the input array.

### From products to equations

Write the full equation as ``\partial_t f = D f + B(f,f)``, where ``D``
is linear and ``B`` is bilinear, such as advection. Let ``P_L`` and
``P_H`` denote the two projections. If ``D`` preserves the two groups,
[Marston, Chini and Tobias (2016)](https://doi.org/10.1103/PhysRevLett.116.214501)
give the following GQL equations.

```math
\begin{aligned}
\partial_t f_L &= D f_L + P_L\big[B(f_L,f_L) + B(f_H,f_H)\big], \\
\partial_t f_H &= D f_H + P_H\big[B(f_L,f_H) + B(f_H,f_L)\big].
\end{aligned}
```

For a given low field, the second equation is **linear in the high field**.
That is the sense in which the dynamics are quasi-linear. The first
equation still allows the high field to change the low field. If a linear
term couples the groups, apply each projection to the full linear tendency
``Df``. Split any external forcing with the same projections.

## Evolve vorticity on a β-plane

This example advances a periodic flow for 100 steps. At each stage of
the time step, solve ``\nabla^2\psi = \zeta`` for the streamfunction ``\psi``
from the vorticity ``\zeta``. The velocity is
``(u,v)=(-\partial_y\psi,\partial_x\psi)``. The full equation is

```math
\partial_t\zeta =
-\underbrace{(u\,\partial_x\zeta + v\,\partial_y\zeta)}_{\text{advection}}
- \beta v + \nu\nabla^2\zeta .
```

Only advection is quadratic. In `rhs`, split vorticity once and compute
the velocity and gradients of each part. Project the two sums of products
**after** transforming them back to Fourier space. The planetary vorticity
gradient ``\beta`` and viscosity ``\nu`` act on the whole spectrum.

```julia
using Tarang, FFTW

function simulate(Λ; N=48, β=5.0, ν=1e-3, dt=0.005, nsteps=100)
    x = 2π .* (0:N-1) ./ N
    kx = reshape(collect(rfftfreq(N, N)), :, 1)
    ky = reshape(collect(fftfreq(N, N)), 1, :)
    ksq = kx.^2 .+ ky.^2
    invksq = map(s -> iszero(s) ? 0.0 : inv(s), ksq)

    # Dealias quadratic products and enforce zero mean vorticity.
    keep = (abs.(kx) .< N/3) .& (abs.(ky) .< N/3)
    keep[1, 1] = false
    ζ = [cos(2xi + 3yj) + 0.6cos(xi - yj) +
         0.5cos(5xi - 2yj) + 0.4sin(4xi + yj) for xi in x, yj in x]
    z = keep .* rfft(ζ)
    gql = GQLDecomposition(size(ζ), (2π, 2π); Λ)

    function fields(q)
        ψ = -invksq .* q
        return (u  = irfft(-im .* ky .* ψ, N),
                v  = irfft( im .* kx .* ψ, N),
                zx = irfft( im .* kx .* q, N),
                zy = irfft( im .* ky .* q, N))
    end
    advect(a, b) = a.u .* b.zx .+ a.v .* b.zy

    function rhs(q)
        lo, hi = decompose!(gql, q)
        L, H = fields(lo), fields(hi)
        low  = project_large!(gql, rfft(advect(L, L) + advect(H, H)))
        high = project_small!(gql, rfft(advect(L, H) + advect(H, L)))
        return @. keep * (-low - high + im * β * kx * invksq * q - ν * ksq * q)
    end

    enstrophy(q) = sum(abs2, irfft(q, N)) / (2 * N^2)
    initial = enstrophy(z)
    for _ in 1:nsteps
        k1 = rhs(z)
        k2 = rhs(z + (dt/2) * k1)
        k3 = rhs(z + (dt/2) * k2)
        k4 = rhs(z + dt * k3)
        z += (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
    end
    return initial, enstrophy(z)
end

Z0, Z1 = simulate(2)
@show Z0 Z1
@assert 0 < Z1 < Z0
```

Enstrophy is half the spatial mean of ``\zeta^2``. With the settings above
it falls from **0.4425** to about **0.436578** by ``t=0.5`` because of
viscosity. Try `simulate(2; ν=0)`. The two values should then agree to
within ``10^{-9}``.

The `keep` mask applies the two-thirds rule to the initial state and every
tendency. It prevents unresolved products from appearing at the wrong
wavenumbers on a finite grid (*aliasing*). You still need this step when
using GQL.

### Choose a cutoff

On a domain of length ``L_x``, set ``\Lambda = 2\pi m/L_x`` to include
up to ``m`` cycles along `x` in L. For example, `Λ = 2` includes two
cycles when `Lx = 2π` and four when `Lx = 4π`.

Compare `simulate(0)`, `simulate(2)` and `simulate(Inf)` with the same
grid and time step. The last run keeps every interaction allowed by
`keep`. For a jet study, compare the time-averaged jet profile or eddy
flux across several cutoffs. Similar total enstrophy alone can hide
different flow patterns. A smaller cutoff still uses full-sized FFTs
in this example.

Use `get_cutoff(gql)` to read the current cutoff. Changing it with
`set_cutoff!(gql, Λ_new)` rebuilds the mask. Call `decompose!` again to
refresh the two fields.

## Measure the wave flux

Use `GQLWaveMeanSystem` to analyze fields from a simulation. Its spatial
cutoff `Λ` selects the high modes. Its temporal cutoff `α` controls how
quickly a second-order Butterworth filter responds to changes in a profile.
A smaller positive `α` smooths the profile over a longer time.

For a simple check, take ``u=2+\cos x+\cos(4x)`` and ``w=\cos(4x)``.
At `Λ = 2` the high parts are both ``\cos(4x)``, so the average of
``u_H w_H`` along `x` is ``1/2``. At `Λ = 4` this wave moves into L and
the flux vanishes. The mean of the full `u` stays at 2 in both cases.

```julia
using Tarang, FFTW

function wave_profiles(Λ)
    Nx, Ny = 16, 8
    x = 2π .* (0:Nx-1) ./ Nx
    u = [2 + cos(xi) + cos(4xi) for xi in x, j in 1:Ny]
    w = [cos(4xi) for xi in x, j in 1:Ny]
    physical = Dict(:u => u, :w => w)
    spectra = Dict(:u => rfft(u), :w => rfft(w))

    sys = GQLWaveMeanSystem(size(u), (2π, 2π); Λ, α=2.0)
    add_field!(sys, :u)
    add_field!(sys, :w)
    add_flux!(sys, :uw)

    # Repeat a steady sample while the filters settle from zero.
    for _ in 1:200
        update!(sys, spectra, physical, 0.1)
    end
    @assert get_large(sys, :u) + get_small(sys, :u) ≈ spectra[:u]
    @assert get_mean(sys, :u) ≈ fill(2.0, Ny)
    return get_flux(sys, :uw)
end

@assert wave_profiles(2) ≈ fill(0.5, 8)
@assert maximum(abs, wave_profiles(4)) < 1e-12
```

In a simulation, supply matching fields and their all-axis `rfft` spectra
at each sample, along with the elapsed time `dt`. The physical-only call
`update!(sys, physical, dt)` skips the spectral split. Use the four-argument
call above for GQL fluxes.

| Quantity | What the call returns |
|:--|:--|
| `get_large(sys, :u)` and `get_small(sys, :u)` | Cached low and high spectra from the latest split |
| `get_mean(sys, :u)` | Time-filtered horizontal average of the full physical field |
| `get_flux(sys, :uw)` | Time-filtered horizontal average of the product of the two high fields in physical space |

The horizontal average runs over dimension 1 in 2D and dimensions 1 and 2
in 3D by default. Use `horizontal_dims` to choose the averaging axes,
leaving one axis for the profile. Changing `Λ` with `set_cutoff!(sys, Λ)`
preserves the filter history. The example starts a fresh system for each
cutoff so the two measurements are independent.

## Figures and further reading

Download the [cutoff diagram](../assets/figures/gql/cutoff.png),
[field split](../assets/figures/gql/split.png) or
[interaction diagram](../assets/figures/gql/interactions.png) as a PNG.
To regenerate the figures from the repository root, run

```bash
julia --project=docs/figures -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs/figures docs/figures/gql.jl
```

- [Marston, Chini and Tobias (2016)](https://arxiv.org/pdf/1601.06720#page=2) give the projection rules in equations 2–4 and illustrate the interactions in figure 1.
- [Tobias and Marston (2017)](https://doi.org/10.1017/jfm.2016.727) apply GQL to rotating Couette flow.
- [Tobias, Oishi and Marston (2018)](https://doi.org/10.1098/rspa.2018.0422) examine convection in a rotating annulus.
- See [Temporal Filters](temporal_filters.md) for time averaging and the [quasi-geostrophic turbulence tutorial](../tutorials/qg_turbulence.md) for a forced flow.

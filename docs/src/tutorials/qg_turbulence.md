# Decaying and forced QG turbulence

How does forcing change a flow that starts from random noise? These two
barotropic quasi-geostrophic (QG) simulations start with identical Gaussian
white noise in potential vorticity on a periodic square of side ``2\pi``.
Eighth-order hyperviscosity removes small-scale vorticity in both runs. Each
animation pairs the vorticity map with the kinetic energy measured up to that
time. Both use a fixed vorticity scale from −20 to +20 and the same linear
energy axis. Triangles on the color bar mark saturation. About 51% of the
initial grid values reach either endpoint color. The energy curves use the full field.
Both simulations use single-precision fields on an Apple M5 GPU through Metal.jl.

## Decaying turbulence

![Potential vorticity and mean kinetic energy through time in decaying turbulence.](../assets/figures/qg/decaying.mp4)

Hyperviscosity damps the finest fluctuations first. The surviving vorticity
organizes into larger patches. Mean kinetic energy falls from 0.2400 to
0.1844 by ``t=8``, a loss of 23.2%. Potential enstrophy falls from 456.24 to
5.465. The domain-mean PV stays within ``5.2\times10^{-7}`` of zero in all 81
saved frames.
[Final frame and full energy history (PNG)](../assets/figures/qg/decaying.png)

## Forced turbulence

![Potential vorticity and mean kinetic energy through time with random forcing in a band of Fourier modes.](../assets/figures/qg/forced.mp4)

The second run adds a seeded, white-in-time source of potential vorticity.
It acts on a band of Fourier modes centered at wavenumber 8 with Gaussian
width 1. The target mean kinetic-energy input rate is 0.05. The lowest sampled
energy is 0.2129 at ``t=0.1``, as hyperviscosity damps the grid-scale noise.
By ``t=8`` the forced run reaches 0.5648, about 135% above its starting value.
[Final frame and full energy history (PNG)](../assets/figures/qg/forced.png)

## What the energy curve measures

On an ``f``-plane, the Coriolis parameter is constant. Here the potential
vorticity anomaly ``q`` is the relative vorticity. In nondimensional units
the evolution and streamfunction inversion are

```math
\partial_t q + \boldsymbol{u}\cdot\nabla q = -\nu_8(-\Delta)^4 q + F,
\qquad q = \Delta\psi,
\qquad \boldsymbol{u}=(-\partial_y\psi,\partial_x\psi).
```

The brackets below denote a spatial average over the periodic square.
Integration by parts gives the same kinetic energy per unit mass from
velocity or from the streamfunction and potential vorticity,

```math
E(t) = \tfrac12\langle |\boldsymbol{u}|^2\rangle
     = -\tfrac12\langle \psi q\rangle.
```

The examples use the right-hand expression. In the decaying case, ``F=0``,
the spatial mean of PV is conserved, and the continuum energy and potential
enstrophy budgets are

```math
\frac{dE}{dt}=-\nu_8\langle |\nabla\Delta q|^2\rangle,\qquad
Z=\tfrac12\langle q^2\rangle,\qquad
\frac{dZ}{dt}=-\nu_8\langle |\Delta^2 q|^2\rangle.
```

The forced case uses Tarang’s `:vorticity_kinetic` injection metric, which
weights each forced Fourier mode by ``1/|\boldsymbol{k}|^2``.
[Stochastic forcing conventions](../api/stochastic_forcing.md)

## Simulation setup

Both runs use a 256 × 256 Fourier grid on ``[0,2\pi)^2``, 3/2 dealiasing and
RK222 with a fixed step of 0.0025. The implicit term `nu8*Δ⁴(q)` on the
left-hand side gives a decay rate ``\nu_8(k_x^2+k_y^2)^4`` for each Fourier
amplitude. With ``\nu_8=10^{-14}``, the rates at ``|k|=8`` and ``|k|=64``
are approximately ``1.68\times 10^{-7}`` and 2.81 per unit time, respectively.

Boffetta et al. used four powers of the Laplacian on a periodic square of side
``2\pi`` and reported this coefficient for their ``256^2`` decaying run
(§III, Table I). Nadiga and Bouchet used eighth-order damping in a
stochastically forced flow on the same domain, with a forcing band at
``15\le k\le16`` and additional large-scale drag. The examples here use
the same coefficient for both flows, apply forcing at ``k_f=8`` only in the
forced run, and omit drag. [Boffetta et al. (1997)](https://doi.org/10.1063/1.869227) ·
[Nadiga and Bouchet (2011), §VI](https://doi.org/10.1063/1.3632084)

To initialize the flow, we draw an independent standard normal
sample at each grid point, subtract the spatial mean, and rescale the
entire field to give an initial mean kinetic energy of 0.24. Reusing the
seed gives both simulations the same starting field. Each 1440 × 900 animation
follows the solution from ``t=0`` to ``t=8`` using 81 snapshots spaced
0.1 time units apart. To keep the late-time vortices visible, the renderer
takes the 98th percentile of ``|q|`` across all grid points and frames in
each run, then rounds the larger of the two values up to two significant
digits to set the shared color limits.

## Reproduce the animations

On a Mac with a Metal-capable GPU, run the following from the repository
root. The first command installs Metal.jl and points a named Julia
environment at this checkout.

```bash
julia --project=@qg-metal -e 'using Pkg; Pkg.develop(path="."); Pkg.add("Metal")'
mkdir -p output/qg
julia --project=@qg-metal examples/ivp/decaying_qg_metal.jl output/qg/qg_decaying.jls
julia --project=@qg-metal examples/ivp/forced_qg_metal.jl output/qg/qg_forced.jls
```

The two files hold the fields, energy histories, forcing flag, derivative order
and coefficient. Run the renderer
with the figure environment to create both videos and their final frames in
`docs/src/assets/figures/qg/`.

```bash
julia --project=docs/figures -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs/figures docs/figures/qg_turbulence.jl output/qg
```

```@setup qg_downloads
using Tarang
root = pkgdir(Tarang)
sources = ("examples/ivp/decaying_qg_metal.jl", "examples/ivp/forced_qg_metal.jl",
           "examples/ivp/common/barotropic_qg_metal.jl", "docs/figures/qg_turbulence.jl")
for source in sources
    target = joinpath("qg_sources", source)
    mkpath(dirname(target))
    cp(joinpath(root, source), target; force=true)
end
```

[Decaying example](qg_sources/examples/ivp/decaying_qg_metal.jl) ·
[Forced example](qg_sources/examples/ivp/forced_qg_metal.jl) ·
[Shared QG model](qg_sources/examples/ivp/common/barotropic_qg_metal.jl) ·
[Animation script](qg_sources/docs/figures/qg_turbulence.jl)

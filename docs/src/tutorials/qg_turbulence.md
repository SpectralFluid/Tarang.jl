# Decaying and forced QG turbulence

How does forcing change a flow that starts from random noise? These two
barotropic quasi-geostrophic (QG) simulations start with identical Gaussian
white noise in potential vorticity on a periodic square. Each animation pairs
the vorticity map with the kinetic energy measured up to that time. Both use
a fixed linear vorticity scale from −13 to +13 and the same linear energy
axis, so colors and energies can be compared across runs and times. The
triangles on the color bar mark saturation. Values below −13 or above +13
take the corresponding endpoint color. About 67% of the grid points in the
initial noise field reach those colors. The energy curves use the full field.
Both simulations use single-precision fields on an Apple M5 GPU through Metal.jl.

## Decaying turbulence

![Potential vorticity and mean kinetic energy through time in decaying turbulence.](../assets/figures/qg/decaying.mp4)

Viscosity smooths the finest fluctuations first. The surviving vorticity
organizes into larger patches. Mean kinetic energy falls from 0.2400 to
0.1021 by ``t=8``, a loss of about 57%. The domain-mean PV stays within
``2.4\times10^{-7}`` of zero in all 81 saved frames.
[Final frame and full energy history (PNG)](../assets/figures/qg/decaying.png)

## Forced turbulence

![Potential vorticity and mean kinetic energy through time with random forcing in a band of Fourier modes.](../assets/figures/qg/forced.mp4)

The second run adds a seeded, white-in-time source of potential vorticity.
It acts on a band of Fourier modes centered at wavenumber 8 with Gaussian
width 1. The target mean kinetic-energy input rate is 0.05. The energy
initially falls as viscosity damps the grid-scale noise, then recovers
as the forcing supplies energy. By ``t=8`` the mean kinetic energy is
0.3614, about 51% above its starting value.
[Final frame and full energy history (PNG)](../assets/figures/qg/forced.png)

## What the energy curve measures

On an ``f``-plane, the Coriolis parameter is constant. Here the potential
vorticity anomaly ``q`` is the relative vorticity. In nondimensional units
the evolution and streamfunction inversion are

```math
\partial_t q + \boldsymbol{u}\cdot\nabla q = \nu\Delta q + F,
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

The examples use the right-hand expression. For the decaying case, ``F=0``
and the continuum energy budget gives ``dE/dt=-\nu\langle q^2\rangle``.
On this periodic domain, the advection and diffusion terms each integrate
to zero, so the spatial mean of PV is conserved. A moving fluid parcel obeys
``Dq/Dt=\nu\Delta q`` and conserves its PV in the inviscid limit. Viscosity
reduces the potential enstrophy ``\tfrac12\langle q^2\rangle``, which falls
from 456.24 to 0.768 in the decaying simulation.
The forced case uses Tarang’s `:vorticity_kinetic` injection metric, which
weights each forced Fourier mode by ``1/|\boldsymbol{k}|^2``.
[Stochastic forcing conventions](../api/stochastic_forcing.md)

## Simulation setup

Both runs use a 256 × 256 Fourier grid on ``[0,2\pi)^2``, 3/2 dealiasing,
viscosity ``\nu=0.0015``, and the RK222 timestepper with a fixed step of
0.0025. To initialize the flow, we draw an independent standard normal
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

The two files hold the simulation data used for the figures. Run the renderer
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

# Decaying and forced QG turbulence

Compare decaying and forced barotropic quasi-geostrophic (QG) flow on a periodic square.

## Simulation setup

Both runs start from the same zero-mean Gaussian potential vorticity, scaled
to mean kinetic energy 0.24. They use a 256 × 256 Fourier grid on
``[0,2\pi)^2``, 3/2 dealiasing, and eighth-order hyperviscosity
(``\nu_8=10^{-14}``). On Apple Metal, `RK222` advances the `Float32` fields
to ``t=8`` with a fixed step of 0.0025.

The decaying run has no forcing. The forced run adds white-in-time forcing
centered at wavenumber 8 with Gaussian width 1 and a target mean kinetic-energy
input rate of 0.05.

## Decaying turbulence

![Potential vorticity and mean kinetic energy in decaying QG flow.](../assets/figures/qg/decaying.mp4)

## Forced turbulence

![Potential vorticity and mean kinetic energy in forced QG flow.](../assets/figures/qg/forced.mp4)

## Governing equations

In this barotropic ``f``-plane model, the potential vorticity anomaly ``q``
equals the relative vorticity. Its evolution and streamfunction inversion satisfy

```math
\partial_t q + \boldsymbol{u}\cdot\nabla q = -\nu_8(-\Delta)^4 q + F,
\qquad q = \Delta\psi,
\qquad \boldsymbol{u}=(-\partial_y\psi,\partial_x\psi).
```

Angle brackets denote a spatial average. Integration by parts on the periodic
domain gives two equivalent expressions for mean kinetic energy.

```math
E(t) = \tfrac12\langle |\boldsymbol{u}|^2\rangle
     = -\tfrac12\langle \psi q\rangle.
```

With ``F=0``, the spatial mean of ``q`` is conserved. The energy and potential
enstrophy budgets are

```math
\frac{dE}{dt}=-\nu_8\langle |\nabla\Delta q|^2\rangle,\qquad
Z=\tfrac12\langle q^2\rangle,\qquad
\frac{dZ}{dt}=-\nu_8\langle |\Delta^2 q|^2\rangle.
```

The forced case uses Tarang’s `:vorticity_kinetic` injection metric, which
weights each forced Fourier mode by ``1/|\boldsymbol{k}|^2``.
[Stochastic forcing conventions](../api/stochastic_forcing.md)

## Reproduce the animations

From the repository root on a Metal-capable Mac, create the environment and
run both simulations.

```bash
julia --project=@qg-metal -e 'using Pkg; Pkg.develop(path="."); Pkg.add("Metal")'
mkdir -p output/qg
julia --project=@qg-metal examples/ivp/decaying_qg_metal.jl output/qg/qg_decaying.jls
julia --project=@qg-metal examples/ivp/forced_qg_metal.jl output/qg/qg_forced.jls
```

Render the saved fields and energy histories with CairoMakie.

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

## References

- The hyperviscosity coefficient follows the 256 × 256 decaying run in [Boffetta et al. (1997), Table I](https://doi.org/10.1063/1.869227).
- For forced flow with large-scale drag, see [Nadiga and Bouchet (2011), §VI](https://doi.org/10.1063/1.3632084).

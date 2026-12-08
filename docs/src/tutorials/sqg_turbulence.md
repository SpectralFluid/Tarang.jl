# Decaying SQG turbulence

## Simulation setup

This surface quasi-geostrophic (SQG) simulation uses the initial buoyancy from
Case III, Eq. (38), of Teitelbaum and Mininni's free-decay study.
[Teitelbaum & Mininni (2012), full text](https://arxiv.org/pdf/1110.1763#page=10)

```math
\theta(x,y,0)=\cos(2x)\cos y+\sin x\sin y+\cos(2x)\sin(3y).
```

The published Case III used a ``1024^2`` grid and viscosity ``\nu=9\times10^{-5}``.
This example uses the ``256^2`` grid and ``\nu=5\times10^{-4}`` from a separate
run in Fig. 10(b). Tarang advances the unforced flow on ``[0,2\pi)^2`` to ``t=16``
with 3/2 Fourier dealiasing and `RK222` time steps of ``0.0025``.

```math
\begin{aligned}
\partial_t\theta+\boldsymbol u\cdot\nabla\theta &= \nu\Delta\theta,\\
\boldsymbol u &= (-\partial_y\psi,\partial_x\psi),\\
\widehat\psi_{\boldsymbol k} &= \widehat\theta_{\boldsymbol k}/|\boldsymbol k|
\quad(\boldsymbol k\ne0).
\end{aligned}
```

## Animation

![Surface buoyancy and the magnitude of its horizontal gradient during freely decaying SQG turbulence.](../assets/figures/sqg/decaying.mp4)

## Run the example

From the repository root, run the CPU simulation and render its snapshots.

```bash
julia --project=. examples/ivp/decaying_sqg.jl output/sqg.jls
julia --project=docs/figures -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs/figures docs/figures/sqg_turbulence.jl output/sqg.jls output/sqg.mp4
```

```@setup sqg_downloads
using Tarang
for path in ("examples/ivp/decaying_sqg.jl", "docs/figures/sqg_turbulence.jl")
    destination = joinpath("sqg_sources", path)
    mkpath(dirname(destination))
    cp(joinpath(pkgdir(Tarang), path), destination; force=true)
end
```

[Simulation script](sqg_sources/examples/ivp/decaying_sqg.jl) ·
[Animation script](sqg_sources/docs/figures/sqg_turbulence.jl)

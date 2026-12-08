# Lane–Emden Equation

Find the radius of a spherically symmetric polytrope by solving a
[nonlinear boundary value problem](../problems/nonlinear_boundary_value.md).

## Radial formulation

For polytropic index ``n=3``, the normalized Lane–Emden equation is

```math
\theta''(\xi)+\frac{2}{\xi}\theta'(\xi)+\theta(\xi)^3=0,
\qquad \theta(0)=1,\quad \theta'(0)=0.
```

Its first zero ``R`` is unknown. Set ``r=\xi/R`` and
``f(r)=R\theta(Rr)`` to obtain a problem on a fixed unit interval:

```math
rf''+2f'=-rf^3,\qquad f'(0)=0,\quad f(1)=0.
```

For this index, ``R=f(0)``. The benchmark radius is
``R\approx6.896848619376960375454528``. See
[Boyd (2011), *Chebyshev Spectral Methods and the Lane-Emden Problem*](https://doi.org/10.4208/NMTMA.2011.42S.2)
for the spectral formulation and reference calculations.

Multiplying the radial equation by ``r`` removes division at the origin.
Two Chebyshev tau unknowns enforce the endpoint conditions. At the center,
check the limiting equation ``3f''(0)+f(0)^3=0``.

## Solution and refinement

Start Newton iteration from ``f_0(r)=5(1-r^2)^2``. Checking the recovered
radius distinguishes the nonzero branch from the trivial solution ``f=0``.

![The initial guess and converged Lane–Emden profile, alongside the error in the recovered radius under Chebyshev refinement.](../assets/figures/bvp/lane_emden.svg)

[PNG](../assets/figures/bvp/lane_emden.png) ·
[SVG](../assets/figures/bvp/lane_emden.svg) ·
[Profiles (CSV)](../assets/figures/bvp/lane_emden_profiles.csv) ·
[Refinement data (CSV)](../assets/figures/bvp/lane_emden_refinement.csv) ·
[Julia script](../assets/figures/bvp/lane_emden.jl)

## Run the example

From the repository root:

```bash
julia --project examples/bvp/lane_emden.jl
```

Use the shared [CairoMakie commands](lbvp_2d_poisson.md#Reproduce-the-figures)
to reproduce the figure and refinement study.

## Complete script

```@eval
using Markdown, Tarang
source = read(joinpath(dirname(pathof(Tarang)), "..", "examples", "bvp", "lane_emden.jl"), String)
Markdown.MD([Markdown.Code("julia", source)])
```

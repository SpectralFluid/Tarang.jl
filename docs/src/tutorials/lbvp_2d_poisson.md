# 2D Poisson Equation

Solve Poisson's equation on a periodic strip with filtered random forcing
and mixed wall conditions. [Linear BVP setup](../problems/linear_boundary_value.md)

## Formulation

On ``0\le x<2\pi``, ``0\le y\le\pi``, solve

```math
\partial_x^2 u+\partial_y^2u=f(x,y),\qquad
u(x,0)=0.025\sin(8x),\qquad \partial_yu(x,\pi)=0.
```

The discretization has 256 Fourier grid points and 128 Chebyshev coefficients.
Two tau fields retain the Fourier basis and jointly enforce the two wall
conditions. Tarang evaluates the spatial Dirichlet expression on the wall.

The forcing uses seed 40, with Fourier bandwidth corresponding to 64 grid points
and Chebyshev degrees 0 through 31. Tarang's `low_pass_filter!` filters Fourier
axes, so the script truncates the Chebyshev coefficients explicitly.

## Computed solution

![Filtered random forcing and the computed Poisson solution on a periodic strip with mixed wall conditions.](../assets/figures/bvp/poisson.svg)

[PNG](../assets/figures/bvp/poisson.png) ·
[SVG](../assets/figures/bvp/poisson.svg) ·
[Fields and residuals (CSV)](../assets/figures/bvp/poisson_fields.csv) ·
[Julia script](../assets/figures/bvp/poisson.jl)

## Run the example

From the repository root:

```bash
julia --project examples/bvp/poisson.jl
```

### Reproduce the figures

Use the CairoMakie environment to regenerate the figures and data for both BVPs.

```bash
julia --project=docs/figures -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs/figures docs/figures/boundary_value.jl
```

## Complete script

```@eval
using Markdown, Tarang
source = read(joinpath(dirname(pathof(Tarang)), "..", "examples", "bvp", "poisson.jl"), String)
Markdown.MD([Markdown.Code("julia", source)])
```

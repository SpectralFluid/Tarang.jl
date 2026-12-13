# Large Eddy Simulation (LES) Models

Tarang provides two subgrid-scale (SGS) closures for large eddy simulation.
Both compute an eddy viscosity from the resolved velocity gradient.
`AMDModel` also computes an eddy diffusivity for a transported scalar such
as temperature.

| Model | Filter width | When to use it |
|:--|:--|:--|
| `SmagorinskyModel` | Geometric mean of the directional widths | A simple strain-based closure on a nearly isotropic grid |
| `AMDModel` | A separate width for each derivative direction | Grids with different spacings along each axis, or a separate scalar closure |

The models work on **grid-space arrays**. You evaluate the gradients, update
the model, and include the stress or scalar flux in your equations. Creating
a model leaves an `InitialValueProblem` unchanged. The examples below
evaluate a single snapshot. Run each in one Julia process, or see the
[MPI example](../api/les_models.md#Usage-under-MPI) for distributed data.

## Compare the closures on a known flow

For the planar strain field ``(u,v)=(-x,y)``, the velocity gradient is diagonal
with entries ``-1`` and ``1``. Pass the derivatives of `u` first, then those
of `v`. Each array holds one derivative at every grid point.

```julia
using Tarang

dims = (8, 16)
widths = (0.2, 0.1)
u_x, u_y = fill(-1.0, dims), zeros(dims)
v_x, v_y = zeros(dims), ones(dims)
G = (u_x, u_y, v_x, v_y)

smag = SmagorinskyModel(filter_width=widths, field_size=dims)
amd = AMDModel(filter_width=widths, field_size=dims)
compute_eddy_viscosity!(smag, G...)
compute_eddy_viscosity!(amd, G...)

@assert mean_eddy_viscosity(smag) ≈ 0.001156
@assert mean_eddy_viscosity(amd) ≈ 0.00125

# Change only the filter widths. The velocity gradient stays the same.
set_filter_width!(amd, (0.1, 0.1))
compute_eddy_viscosity!(amd, G...)
@assert all(iszero, get_eddy_viscosity(amd))
```

The strain magnitude stays at ``2``. The AMD viscosity falls to zero
because the two directional contributions cancel with equal widths.
This cancellation holds for [incompressible 2D flows](#2D-Flows).

## What is Large Eddy Simulation?

A spatial filter separates the velocity ``u_i`` into a resolved part
``\bar u_i`` and a residual ``u'_i=u_i-\bar u_i``. The filter width
sets the scale of this separation. LES models the influence of the residual
on the resolved flow.

### Filtering the Navier-Stokes Equations

Assume constant density ``\rho`` and kinematic viscosity ``\nu``, and a
filter that commutes with differentiation. The filtered incompressible
momentum equation is

```math
\partial_t \bar u_i + \bar u_j \partial_j \bar u_i =
-\frac{1}{\rho}\partial_i \bar p
+ \nu \nabla^2 \bar u_i - \partial_j \tau_{ij},
\qquad \partial_i \bar u_i = 0 .
```

Repeated indices are summed and ``\partial_j=\partial/\partial x_j``.
Filtering the product of velocities introduces the SGS stress per unit mass,

```math
\tau_{ij} = \overline{u_i u_j} - \bar u_i \bar u_j .
```

## The Closure Problem

Both closures use the symmetric part of the resolved velocity gradient,

```math
G_{ij} = \partial_j \bar u_i, \qquad
\bar S_{ij} = \tfrac12 (G_{ij}+G_{ji}), \qquad
|\bar S| = \sqrt{2\bar S_{ij}\bar S_{ij}} .
```

In ``d`` dimensions, the eddy viscosity hypothesis models the deviatoric
part of the stress as

```math
\tau_{ij}^{\mathrm{dev}} = \tau_{ij} - \frac{\tau_{kk}}{d}\delta_{ij}
\approx -2\nu_e \bar S_{ij}.
```

Absorb the isotropic part into the pressure
``\bar p^*=\bar p+\rho\tau_{kk}/d``. The closed momentum equation becomes

```math
\partial_t \bar u_i + \bar u_j \partial_j \bar u_i =
-\frac{1}{\rho}\partial_i \bar p^*
+ \partial_j \left[2(\nu + \nu_e)\bar S_{ij}\right].
```

`compute_sgs_stress` returns only the modeled deviatoric stress.
Its contribution to the momentum right-hand side is **minus** its
divergence, ``-\partial_j\tau_{ij}^{\mathrm{dev}}``. If molecular viscosity is already
in the equation, add only this SGS contribution.

!!! note "Spatially varying viscosity"
    Keep the full symmetric stress inside the divergence. For an
    incompressible velocity and constant molecular viscosity, the expansion is

    ```math
    \partial_j[2(\nu+\nu_e)\bar S_{ij}]
      = (\nu+\nu_e)\nabla^2\bar u_i + 2(\partial_j\nu_e)\bar S_{ij}.
    ```

    Multiplying the Laplacian by the local viscosity drops the second
    term. Taking the divergence of ``(\nu+\nu_e)\nabla\bar u_i`` also
    misses the contribution from the transposed gradient.

## Energy Cascade and Dissipation

### SGS Dissipation

The modeled kinetic energy transfer per unit mass from resolved to
unresolved scales is

```math
\varepsilon_{\mathrm{sgs}} = -\tau_{ij}^{\mathrm{dev}}\bar S_{ij}
= 2\nu_e \bar S_{ij}\bar S_{ij} = \nu_e |\bar S|^2 .
```

`sgs_dissipation(model, S_mag)` uses this last expression. The definition
of `S_mag` already includes the factor of two. A positive value removes
resolved kinetic energy. A negative value represents backscatter, which
both closures exclude with their default settings.

## Smagorinsky Model

The Smagorinsky closure takes the mixing length to be ``C_s\Delta``.
For ``d=2`` or ``3``, its eddy viscosity is

```math
\nu_e = (C_s \Delta)^2 |\bar S|, \qquad
\Delta = \left(\prod_{k=1}^{d}\Delta_k\right)^{1/d}.
```

For example, in 3D the strain magnitude satisfies

```math
|\bar S|^2 = 2(G_{11}^2+G_{22}^2+G_{33}^2)
+ (G_{12}+G_{21})^2 + (G_{13}+G_{31})^2 + (G_{23}+G_{32})^2 .
```

### Choosing the Smagorinsky Constant

Tarang defaults to `C_s=0.17`. Doubling `C_s` at fixed widths and strain
quadruples the viscosity. Check the resolved energy and dissipation against
a reference or a finer run when choosing the coefficient. Even a laminar
shear produces viscosity in this model, and the implementation includes
no wall damping. Near solid walls, assess the wall resolution and the
need for a separate wall treatment.

For scalar transport with a prescribed turbulent Prandtl number
``\mathrm{Pr}_t``, you can form ``\kappa_e=\nu_e/\mathrm{Pr}_t`` yourself.
Only AMD provides `compute_eddy_diffusivity!`.

## Anisotropic Minimum Dissipation (AMD) Model

AMD uses each directional filter width separately. For the velocity
gradient ``G_{ik}=\partial_k\bar u_i``, the viscosity predictor is

```math
\nu_e^* = -C\,
\frac{\displaystyle\sum_{k=1}^d \Delta_k^2
      \sum_{i,j=1}^d G_{ik}G_{jk}\bar S_{ij}}
     {\displaystyle\sum_{m,n=1}^d G_{mn}^2}.
```

The width ``\Delta_k`` weights derivatives along direction ``k``. For
example, ``\Delta_x^2`` multiplies products of the ``x`` derivatives of
**all** velocity components. The denominator includes the full velocity
gradient, including its antisymmetric part.

### [Scalar Transport (Buoyancy)](@id les-scalar-transport)

For a scalar ``\bar\theta`` with gradient ``b_i=\partial_i\bar\theta``,
the diffusivity predictor is

```math
\kappa_e^* = -C\,
\frac{\displaystyle\sum_{k=1}^d \Delta_k^2 b_k
      \sum_{i=1}^d G_{ik} b_i}
     {\displaystyle\sum_{n=1}^d b_n^2}.
```

Pass the full velocity gradient to `compute_eddy_diffusivity!`, followed
by the scalar derivatives in coordinate order. The modeled scalar flux is
``q_i=-\kappa_e b_i``. Its contribution to the scalar equation is
``-\partial_i q_i=\nabla\cdot(\kappa_e\nabla\bar\theta)``. The viscosity
calculation uses velocity gradients alone, even when the scalar is buoyancy.

### Numerical Evaluation

By default, `clip_negative=true` gives ``\nu_e=\max(0,\nu_e^*)`` and
``\kappa_e=\max(0,\kappa_e^*)``. With `clip_negative=false` the model
returns the signed predictors. Negative coefficients can amplify
small-scale fluctuations.

The CPU and GPU kernels normalize the velocity and scalar gradients
independently before forming the contractions. They restore the velocity
scale afterward, while the scalar scale cancels. For finite inputs, a zero
velocity gradient gives zero for both coefficients and a zero scalar
gradient gives zero diffusivity. Nonfinite inputs propagate as `NaN` in
the affected calculation.

### Choosing the AMD Constant

Tarang uses `C=1/12` by default for spectral calculations. The coefficient
depends on the discretization and the convention for filter width.
[Rozema et al. (2015), Eq. 23](https://pure.rug.nl/ws/files/49402985/1.4928700.pdf)
report ``0.300`` and ``0.212`` for their second- and fourth-order central
differences, respectively.

## 2D Flows

For a divergence-free 2D velocity field, write ``G_{11}=-G_{22}=a``,
``G_{12}=b`` and ``G_{21}=c``. Substitution into the AMD viscosity
numerator gives

```math
\sum_{k=1}^2 \Delta_k^2 \sum_{i,j=1}^2 G_{ik}G_{jk}\bar S_{ij}
= (\Delta_x^2-\Delta_y^2)\,a(a^2+bc).
```

**Equal filter widths give zero AMD viscosity** up to roundoff, even for
a strongly strained flow. The scalar contraction is different, so the
diffusivity can remain nonzero. Both closures accept 2D inputs, but a
purely dissipative closure cannot represent an inverse energy transfer
from unresolved to resolved scales.

## Smagorinsky on a Taylor–Green vortex

This 3D periodic velocity field has a maximum strain magnitude of ``2``.
Use that value to check the viscosity, then compute the SGS dissipation
from the cached strain magnitude.

```julia
using Tarang

N = 16
domain = PeriodicDomain(N, N, N)
u = VectorField(domain, "u")
set!(u, ((x, y, z) ->  sin(x) * cos(y) * cos(z),
         (x, y, z) -> -cos(x) * sin(y) * cos(z),
         (x, y, z) -> 0.0))

# Iterating over the tensor gives the three derivatives of u, then v, then w.
G = evaluate(grad(u))
grads = Tuple(get_grid_data(g) for g in G.components)
sgs = SmagorinskyModel(filter_width=Tuple(grid_spacing(domain)),
                       field_size=size(first(grads)))

νₑ = compute_eddy_viscosity!(sgs, grads...)
ε = sgs_dissipation(sgs, sgs.strain_magnitude)
@assert maximum(νₑ) ≈ 2 * (0.17 * 2π / N)^2
@assert mean_sgs_dissipation(sgs, sgs.strain_magnitude) ≈ sum(ε) / length(ε)
@show mean_eddy_viscosity(sgs) maximum(νₑ)
```

The mean viscosity is approximately `0.003457` and the maximum is
`0.008913`. These are values at the initial time. See the
[3D turbulence tutorial](../tutorials/ivp_3d_turbulence.md) for time
integration of the underlying flow.

## AMD on a Rayleigh–Bénard convection roll

Use a periodic horizontal coordinate and walls at ``z=0,1``. The
streamfunction ``\psi=\sin(kx)z^2(1-z)^2`` gives a divergence-free
velocity ``(u,w)=(\partial_z\psi,-\partial_x\psi)`` that vanishes at
both walls. A perturbation of the conductive temperature profile preserves
the two wall temperatures.

This example uses constant, nominal filter widths ``L_x/N_x`` and
``L_z/N_z``. The Chebyshev grid is nonuniform. `grid_spacing(domain)`
reports the minimum vertical spacing, which is useful for a timestep
estimate. Using it as the filter width would apply the smallest spacing
throughout the channel. Tarang accepts one width per axis, so check how
this choice affects the result.

```julia
using Tarang

Nx, Nz = 32, 16
Lx, Lz = 4.0, 1.0
k = 2π / Lx
domain = ChannelDomain(Nx, Nz; Lx, Lz)
u = ScalarField(domain, "u")
w = ScalarField(domain, "w")
T = ScalarField(domain, "T")

set!(u, (x, z) -> 2 * sin(k*x) * z * (1-z) * (1-2z))
set!(w, (x, z) -> -k * cos(k*x) * z^2 * (1-z)^2)
set!(T, (x, z) -> 1 - z - 0.1 * cos(k*x) * z * (1-z))

derivatives(f) = Tuple(get_grid_data(g) for g in evaluate(grad(f)).components)
u_x, u_z = derivatives(u)
w_x, w_z = derivatives(w)
T_x, T_z = derivatives(T)
@assert maximum(abs, u_x .+ w_z) < 1e-10

sgs = AMDModel(filter_width=(Lx / Nx, Lz / Nz), field_size=size(u_x))
G = (u_x, u_z, w_x, w_z)
νₑ = compute_eddy_viscosity!(sgs, G...)
κₑ = compute_eddy_diffusivity!(sgs, G..., T_x, T_z)
@assert minimum(νₑ) >= 0 && maximum(νₑ) > 0
@assert minimum(κₑ) >= 0 && maximum(κₑ) > 0

# AMD requires the strain magnitude from this same velocity snapshot.
S11, S12, S22 = u_x, (u_z .+ w_x) ./ 2, w_z
S_mag = @. sqrt(2 * (S11^2 + 2 * S12^2 + S22^2))
ε = sgs_dissipation(sgs, S_mag)
τ11, τ12, τ22 = compute_sgs_stress(sgs, S11, S12, S22)
@assert ε ≈ .-(τ11 .* S11 .+ 2 .* τ12 .* S12 .+ τ22 .* S22)
@show maximum(νₑ) maximum(κₑ) mean_sgs_dissipation(sgs, S_mag)
```

The final check counts both off-diagonal entries of the symmetric stress.
See the [Rayleigh–Bénard tutorial](../tutorials/ivp_2d_rbc.md) for the
equations, boundary conditions and time integration.

## Diagnostics and Analysis

### SGS Energy Dissipation

Use the strain magnitude from the same snapshot as the viscosity.
Smagorinsky stores it in `model.strain_magnitude`. For AMD, form it from
the symmetric gradient as in the convection example. The stress contraction
``-\tau_{ij}^{\mathrm{dev}}\bar S_{ij}`` provides an independent check on the sign and
normalization of `sgs_dissipation`.

`mean_eddy_viscosity` and `mean_sgs_dissipation` give each grid point
equal weight. On a Chebyshev grid, points cluster near the walls.
For a physical volume average, integrate the diagnostic field with
quadrature weights and divide by the volume.

### Monitoring Model Behavior

The ratio ``\langle\nu_e\rangle/\nu`` compares modeled and molecular
viscosities. It cannot establish that the grid resolves a given flow.
Similarly, the fraction of zero AMD values can reflect clipping or
geometric cancellation. It cannot identify laminar regions by itself.

Check quantities relevant to the problem across grid and timestep
refinements. For decaying turbulence, compare energy decay, the spectrum
near the cutoff, and SGS dissipation. For convection, compare the heat
flux and mean temperature profile.

## Using the closures in a solver

1. Allocate a model for the local grid. Pass the physical filter widths
   in coordinate order and match `dtype` to the gradient arrays.
2. Whenever the right-hand side needs a new closure, evaluate the
   gradients at that state and update the coefficients. For multiple
   scalars, use or copy each diffusivity before computing the next one.
3. Include the negative divergence of the modeled stress in momentum and
   the negative divergence of each modeled flux in its scalar equation.
4. Account for [explicit diffusion](solvers.md#Diffusive-Limit-for-Explicit-Diffusion)
   in the timestep. For example, `add_diffusivity!(cfl, get_eddy_viscosity(model))`
   registers the eddy viscosity array by reference. If the same equation
   also treats molecular diffusion explicitly, account for the total
   explicit coefficient. The CFL controller sees updates made in place.
   Registration only affects timestep selection.

## [Choosing an Architecture (CPU / GPU)](@id les-architecture)

Both models default to `architecture=CPU()`. Load the package for your
device before constructing a GPU model. `GPU()` tries available backends
in the order CUDA, AMDGPU, Metal. To select one explicitly, use the
corresponding `architecture` argument below.

| Device | Package | Architecture | Buffer type | Default `dtype` |
|:--|:--|:--|:--|:--|
| CPU | `Tarang` | `CPU()` | `Array` | `Float64` |
| NVIDIA | `CUDA` | `GPU(backend=:cuda)` | `CuArray` | `Float64` |
| AMD ROCm | `AMDGPU` | `GPU(backend=:amdgpu)` | `ROCArray` | `Float64` |
| Apple silicon | `Metal` | `GPU(backend=:metal)` | `MtlArray` | `Float32` |

This example runs on Apple silicon with Metal.jl installed. For NVIDIA
or AMD, replace the backend package and selector using the table above.

```julia
using Tarang, Metal
arch = GPU(backend=:metal)
dims = (16, 16)
model = SmagorinskyModel(filter_width=(0.1, 0.1), field_size=dims,
                         architecture=arch, dtype=Float32)
a = ones(arch, Float32, dims...)
z = zeros(arch, Float32, dims...)
νₑ = compute_eddy_viscosity!(model, z, a, z, z)
@assert maximum(νₑ) ≈ (0.17f0 * 0.1f0)^2
```

GPU models upload CPU gradients on each call. Keep gradients and
diagnostic inputs on the same device as the model to avoid transfers.
CPU models reject GPU gradients. See the [GPU API](../api/gpu.md)
for device selection and precision restrictions.

## Troubleshooting

| Symptom | What to check |
|:--|:--|
| AMD viscosity is zero everywhere | Inspect the gradients, the 2D equal-width cancellation and the sign of the predictor before clipping. |
| Dissipation differs by a factor of two | Check the definition of strain magnitude and count each off-diagonal stress component twice in the contraction. |
| A gradient call fails under MPI | Pass the underlying local arrays and match `field_size` to their shape. |
| A call fails with `MethodError` | Check the number and element type of the gradient arrays against the model dimension and `dtype`. |
| The flow becomes unstable | Check the stress sign, advection and explicit diffusion limits, dealiasing and any negative coefficients. |

## API Reference

See [LES Models API](../api/les_models.md) for model parameters, gradient
ordering, MPI reductions, and how to reuse model storage.

## References

- Smagorinsky, J. (1963). General circulation experiments with the primitive
  equations. I. The basic experiment. *Monthly Weather Review*, **91**, 99–164.
- Rozema, W., Bae, H. J., Moin, P., & Verstappen, R. (2015).
  [Minimum-dissipation models for large-eddy simulation](https://doi.org/10.1063/1.4928700).
  *Physics of Fluids*, **27**, 085107. [Open PDF](https://pure.rug.nl/ws/files/49402985/1.4928700.pdf)
- Abkar, M., Bae, H. J., & Moin, P. (2016).
  [Minimum-dissipation scalar transport model for large-eddy simulation of turbulent flows](https://doi.org/10.1103/PhysRevFluids.1.041701).
  *Physical Review Fluids*, **1**, 041701(R).
- Pope, S. B. (2000). *Turbulent Flows*, Chapter 13. Cambridge University Press.
- Sagaut, P. (2006). *Large Eddy Simulation for Incompressible Flows*. Springer.

## See Also

- [Solvers](solvers.md)
- [Operators](operators.md)
- [Stochastic Forcing](stochastic_forcing.md)
- [AMD in dedaLES](https://dedales.readthedocs.io/en/latest/closures/anisotropic_minimum_dissipation.html)

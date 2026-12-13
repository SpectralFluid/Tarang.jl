# LES Models API

For the closure equations and examples with velocity and temperature,
see [LES Models](../pages/les_models.md). The models consume arrays of
resolved derivatives on the physical grid. Your code applies the resulting
stress or scalar flux to the equations.

## Usage

This example computes the viscosity, stress and dissipation of a periodic
2D velocity field in one process. `grad(u)` is lazy. `evaluate(grad(u))`
returns a tensor whose entry `components[i, j]` is the derivative of
velocity component `j` along axis `i`. Julia iterates over the first
index fastest, giving the component order the closures expect.

```julia
using Tarang

domain = PeriodicDomain(16, 16)
u = VectorField(domain, "u")
set!(u, ((x, y) -> sin(x) * cos(y), (x, y) -> -cos(x) * sin(y)))

G = evaluate(grad(u))
u_x, u_y, v_x, v_y = (get_grid_data(g) for g in G.components)
model = SmagorinskyModel(filter_width=Tuple(grid_spacing(domain)),
                         field_size=size(u_x))
νₑ = compute_eddy_viscosity!(model, u_x, u_y, v_x, v_y)
@assert νₑ === get_eddy_viscosity(model)

S11, S12, S22 = u_x, (u_y .+ v_x) ./ 2, v_y
τ11, τ12, τ22 = compute_sgs_stress(model, S11, S12, S22)
ε = sgs_dissipation(model, model.strain_magnitude)
@assert ε ≈ .-(τ11 .* S11 .+ 2 .* τ12 .* S12 .+ τ22 .* S22)

@assert round(mean_eddy_viscosity(model), digits=5) == 0.00352
@assert round(max_eddy_viscosity(model), digits=5) == 0.00891
@assert round(mean_sgs_dissipation(model, model.strain_magnitude), digits=5) == 0.00643
```

## Usage under MPI

Use the same physical filter widths on each rank. Size the model to
the **local** gradient arrays. `get_local_data(get_grid_data(g))` returns
the underlying storage for a `PencilArray` and leaves a plain array
unchanged. The closures reject a `PencilArray` passed directly because its
storage order can differ from its logical order.

For example, run the following with [two MPI ranks](../getting_started/running_with_mpi.md).
The default decomposition gives each rank a `16 × 8` slab. The global
statistics match the single-process example.

```julia
using Tarang, MPI

domain = PeriodicDomain(16, 16)
u = VectorField(domain, "u")
set!(u, ((x, y) -> sin(x) * cos(y), (x, y) -> -cos(x) * sin(y)))

G = evaluate(grad(u))
grads = Tuple(get_local_data(get_grid_data(g)) for g in G.components)
model = SmagorinskyModel(filter_width=Tuple(grid_spacing(domain)),
                         field_size=size(first(grads)))
compute_eddy_viscosity!(model, grads...)

# Every rank participates in the reductions before rank zero prints.
ν_mean = mean_eddy_viscosity(model)
ν_max = max_eddy_viscosity(model)
ε_mean = mean_sgs_dissipation(model, model.strain_magnitude)
@assert round.((ν_mean, ν_max, ε_mean), digits=5) == (0.00352, 0.00891, 0.00643)
if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    @show ν_mean ν_max ε_mean
    @show mean_eddy_viscosity(model; global_reduce=false)
end
```

The three statistics use `MPI.COMM_WORLD` by default. Calling one on
only a subset of ranks can hang the job. Use `global_reduce=false`
for a rank-local result. The array accessors always return local storage.

## Types

```@docs
SGSModel
EddyViscosityModel
```

The two concrete models take keyword arguments. They share the first
four keywords in the table.

| Keyword | Default | Meaning |
|:--|:--|:--|
| `filter_width` | Required | Tuple of finite positive physical widths in coordinate order, one per axis |
| `field_size` | Required | Tuple of positive local grid dimensions, matching the gradient arrays |
| `architecture` | `CPU()` | Where the two model buffers are allocated |
| `dtype` | Device default | Element type of the buffers and all input gradients, `Float32` on Metal and `Float64` by default elsewhere |
| `C_s` | `0.17` | Finite, nonnegative Smagorinsky constant |
| `C` | `1/12` | Finite, nonnegative AMD constant for both viscosity and diffusivity |
| `clip_negative` | `true` | AMD only. Clip negative predictions of either coefficient to zero. |

The compute methods support 2D and 3D. For `Float32` gradients on CPU,
CUDA or AMDGPU, set `dtype=Float32` explicitly. The storage type follows
the [architecture](../pages/les_models.md#les-architecture).
GPU models can copy host gradients to the device. For stress and dissipation,
supply the strain arrays on the same device as the viscosity.

### SmagorinskyModel

```@docs
SmagorinskyModel
```

`model.effective_delta` stores the geometric mean of the widths,
``(\prod_{k=1}^{N}\Delta_k)^{1/N}``, where `N` is the number of axes.

### AMDModel

```@docs
AMDModel
```

`model.filter_width_sq` stores the squared directional widths. The model
has one diffusivity buffer. When you need several scalar diffusivities
at once, copy the result of each call before computing the next one.

## Eddy Viscosity Computation

### `compute_eddy_viscosity!`

```@docs
compute_eddy_viscosity!
```

```text
compute_eddy_viscosity!(model, u_x, u_y, v_x, v_y)
compute_eddy_viscosity!(model, u_x, u_y, u_z,
                              v_x, v_y, v_z,
                              w_x, w_y, w_z)
```

Each gradient must have the same shape, storage order and element type as
the output buffer. For an ``(x,z)`` domain use `(u_x, u_z, w_x, w_z)`.
The model reads the gradient arrays and overwrites its own buffers.

### `compute_eddy_diffusivity!`

```@docs
compute_eddy_diffusivity!
```

```text
compute_eddy_diffusivity!(model, u_x, u_y, v_x, v_y, b_x, b_y)
compute_eddy_diffusivity!(model, u_x, u_y, u_z,
                                v_x, v_y, v_z,
                                w_x, w_y, w_z,
                                b_x, b_y, b_z)
```

The last two or three arguments are derivatives of the scalar `b`.
See the [scalar closure](../pages/les_models.md#les-scalar-transport)
for the contraction over velocity components and derivative directions.

## Subgrid Stress

### `compute_sgs_stress`

```@docs
compute_sgs_stress
```

```text
compute_sgs_stress(model, S11, S12, S22)
compute_sgs_stress(model, S11, S12, S13, S22, S23, S33)
```

Update the viscosity first. Supply the upper triangle of
``\bar S_{ij}=(\partial_j \bar u_i+\partial_i \bar u_j)/2``.
The stress excludes the isotropic pressure correction and molecular viscosity.

## Accessors

Viscosity and diffusivity accessors return the model's live arrays.
Use `copy` to keep a snapshot across updates or a call to `reset!`.

### `get_eddy_viscosity`

```@docs
get_eddy_viscosity
```

### `get_eddy_diffusivity`

```@docs
get_eddy_diffusivity
```

A `SmagorinskyModel` has no scalar diffusivity buffer. Passing one to
`get_eddy_diffusivity` raises `ArgumentError`.

### `get_filter_width`

```@docs
get_filter_width
```

## Statistics

### `mean_eddy_viscosity`

```@docs
mean_eddy_viscosity
```

### `max_eddy_viscosity`

```@docs
max_eddy_viscosity
```

## Dissipation Rate

### `sgs_dissipation`

```@docs
sgs_dissipation
```

### `mean_sgs_dissipation`

```@docs
mean_sgs_dissipation
```

## Configuration

All three operations return the model. After changing the constant or
filter widths, call the compute methods again to update the coefficients.

### `set_constant!`

```@docs
set_constant!
```

The new constant must be finite and nonnegative.

### `set_filter_width!`

```@docs
set_filter_width!
```

Supply a tuple with one finite positive entry per axis. The setter updates
`effective_delta` for Smagorinsky and `filter_width_sq` for AMD.

### `reset!`

```@docs
reset!(::EddyViscosityModel)
```

## Index

```@index
Pages = ["les_models.md"]
```

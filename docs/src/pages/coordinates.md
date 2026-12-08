# Coordinates

Name the spatial axes before constructing bases and a distributor.

## Cartesian Coordinates

`CartesianCoordinates` defines the axes of a rectangular domain. The basis
on each axis determines its grid spacing.

```julia
using Tarang

# 1D
coords = CartesianCoordinates("x")

# 2D
coords = CartesianCoordinates("x", "z")

# 3D
coords = CartesianCoordinates("x", "y", "z")
```

### Accessing Coordinates

```julia
coords = CartesianCoordinates("x", "z")

# Get a specific coordinate, by name or by position
x = coords["x"]
z = coords[2]

# Number of dimensions
ndim = coords.dim          # 2

# The coordinate names, in axis order
coords.names               # ["x", "z"]

# Iterate over all coordinates
for coord in get_coords(coords)
    println(coord.name)
end
```

Iterate over `get_coords(coords)` and use `coords.dim` for the dimension count.

### Coordinate Properties

```julia
coord = coords["x"]

coord.name         # String: "x"
coord.coordsys     # The parent CartesianCoordinates object, {x,z}
coord.dim          # Int: 1 — a Coordinate is always one-dimensional
coord.curvilinear  # Bool: false for Cartesian
```

## Distributor

The Distributor manages MPI process distribution across the domain.

```julia
# Create distributor — the mesh is chosen for you
dist = Distributor(coords; dtype=Float64, device=CPU())
```

### Parameters

- `coords`: Coordinate system
- `mesh`: Tuple specifying the MPI process grid. Optional; omit it and Tarang picks a
  valid mesh for the number of ranks it is launched with.
- `dtype`: Data type (Float64, Float32)
- `device`: `CPU()` or `GPU()`

### MPI Process Mesh

The product of the mesh dimensions must equal the number of MPI ranks.

CPU PencilFFTs needs at least one whole axis on each rank. A 2D domain
uses a 1D slab mesh. A 3D domain accepts a 1D slab or a 2D pencil mesh.

```julia
coords_2d = CartesianCoordinates("x", "y")
coords_3d = CartesianCoordinates("x", "y", "z")

# 2D domain on 4 processes: a 1D mesh
dist = Distributor(coords_2d; mesh=(4,))

# 3D domain on 8 processes: a 2D mesh
dist = Distributor(coords_3d; mesh=(2, 4))

# Serial (single process)
dist = Distributor(coords_2d; mesh=(1,))
```

On four ranks, building a 2D spectral domain with `mesh=(2, 2)` raises
an `ArgumentError` because the mesh leaves no local axis for the FFT.

Omitting `mesh` selects a valid layout for the communicator.

### Distributor Properties

```julia
dist.coordsys   # Coordinate system, {x,z}
dist.coords     # Tuple of Coordinate objects, (x, z)
dist.dim        # Total number of dimensions
dist.comm       # MPI communicator
dist.rank       # This process's rank
dist.size       # Total number of processes
dist.mesh       # Process mesh tuple — (1,) in serial
dist.dtype      # Float64
```

## Domain Decomposition

### Local vs Global Indices

The default CPU grid layout distributes trailing axes. A 2D slab keeps the
first axis local and splits the second.

```julia
# 2D domain, 32×32 grid, 4 processes (mesh (4,))
Tarang.local_indices(dist, 1, 32)   # 1:32 on every rank — axis 1 is not decomposed
Tarang.local_indices(dist, 2, 32)   # rank 0: 1:8, rank 1: 9:16, … rank 3: 25:32
```

`local_indices` is internal. In user code, get the local extent from the field itself:

```julia
using PencilArrays

u  = ScalarField(domain, "u")
gd = get_grid_data(u)               # a PencilArray when nprocs > 1

PencilArrays.range_local(gd)        # rank 0 of 4: (1:32, 1:8)
local_shape(domain, :g)             # (32, 8)
global_shape(domain, :g)            # (32, 32)
```

### Pencil Decomposition

Tarang uses pencil (slab) decomposition for efficient parallel FFTs. A 3D 16³ domain on 4
processes gets the auto mesh `(2, 2)`, which splits the two trailing axes and leaves the
first whole, so each rank holds a 16×8×8 pencil:

```
3D domain distributed across 4 processes (2×2 mesh):

    Process 0     Process 1
    ┌─────────┐  ┌─────────┐
    │ ▓▓▓▓▓▓▓ │  │ ░░░░░░░ │
    │ ▓▓▓▓▓▓▓ │  │ ░░░░░░░ │
    │ ▓▓▓▓▓▓▓ │  │ ░░░░░░░ │
    └─────────┘  └─────────┘
    Process 2     Process 3
    ┌─────────┐  ┌─────────┐
    │ ▒▒▒▒▒▒▒ │  │ ████████ │
    │ ▒▒▒▒▒▒▒ │  │ ████████ │
    │ ▒▒▒▒▒▒▒ │  │ ████████ │
    └─────────┘  └─────────┘
```

## Coordinate-Aware Operations

### Derivatives

Coordinate names determine derivative operators. A coordinate named `"x"` gives you `∂x`,
one named `"z"` gives you `∂z`, and so on:

```julia
using Tarang

coords = CartesianCoordinates("x", "y")
dist   = Distributor(coords; dtype=Float64, device=CPU())
xbasis = RealFourier(coords["x"]; size=16, bounds=(0.0, 2pi), dealias=3/2)
ybasis = RealFourier(coords["y"]; size=16, bounds=(0.0, 2pi), dealias=3/2)
domain = Domain(dist, (xbasis, ybasis))

u = ScalarField(domain, "u")
T = ScalarField(domain, "T")

problem = InitialValueProblem([u, T])
add_parameters!(problem, nu=0.01)
add_equation!(problem, "∂t(u) - nu*lap(u) = ∂x(T)")   # ∂x — named after coords["x"]
add_equation!(problem, "∂t(T) - nu*lap(T) = 0")

x, y = local_grids(dist, xbasis, ybasis)
ensure_layout!(T, :g)
get_grid_data(T) .= sin.(x) .* cos.(y')
ensure_layout!(T, :c)

solver = InitialValueSolver(problem, RK222(); dt=1e-3)
run!(solver; stop_iteration=5, progress=false)
```

### Grid Access

Pass the bases and distributor to `local_grids` to get this rank's coordinates.

```julia
# All local grid vectors at once, in axis order
x, y = local_grids(dist, xbasis, ybasis)      # ((16,), (16,)) in serial

# One axis at a time
x = local_grid(xbasis, dist, 1)

# Spectral wavenumbers for a Fourier basis
k = wavenumbers(xbasis)                       # physical k = 2πn/L
```

Broadcast against these to set a field, orienting each vector along its own axis:

```julia
# 2D
ensure_layout!(u, :g)
get_grid_data(u) .= sin.(x) .* cos.(y')
ensure_layout!(u, :c)

# 3D
x, y, z = local_grids(dist, xbasis, ybasis, zbasis)
get_grid_data(v) .= sin.(x) .* cos.(y') .* sin.(reshape(z, 1, 1, :))
```

Each rank writes its own slab. The equivalent function form is
`set!(v, (x, y, z) -> sin(x) * cos(y) * sin(z))`.

## Best Practices

### Choosing Mesh Dimensions

A 2D FFT requires a slab mesh. A 3D domain accepts a slab or a pencil. The
default mesh uses the available ranks.

| Domain | Processes | Valid mesh | Notes |
|--------|-----------|------------|-------|
| 2D     | 4         | `(4,)`     | The only shape. `(2, 2)` is an error. |
| 3D     | 4         | `(2, 2)`   | The auto choice; `(1, 4)` and `(4, 1)` also work. |
| 3D     | 8         | `(2, 4)`   | Split the two trailing axes. |

### Memory Considerations

A rank holds its local grid block and transform workspace. Match the mesh to
the distributed axis lengths to balance work.

## See Also

- [Bases](bases.md): Spectral bases for each coordinate
- [Domains](domains.md): Combining coordinates and bases
- [Parallelism](parallelism.md): MPI details

# Tarang.jl Documentation

The manual is built from [`docs/src/index.md`](src/index.md) with Documenter.jl.
Use the [development manual](https://spectralfluid.github.io/Tarang.jl/dev/) for `main`
and the [stable manual](https://spectralfluid.github.io/Tarang.jl/stable/) for tagged releases.
Julia 1.10 or later is required.

## Start here

- [Installation](src/getting_started/installation.md)
- [First steps](src/getting_started/first_steps.md)
- [Problem types and solvers](src/pages/problems.md)
- [Example gallery](src/examples/gallery.md) and [example scripts](src/examples/index.md)
- [Boundary conditions](src/tutorials/boundary_conditions.md)
- [Time-stepper support by backend](src/pages/timesteppers.md#where-each-scheme-runs)
- [CPU threads and MPI](src/pages/parallelism.md)
- [GPU computing](src/pages/gpu_computing.md)

The public problem names are `InitialValueProblem`, `LinearBoundaryValueProblem`,
`NonlinearBoundaryValueProblem`, and `EigenvalueProblem`. The abbreviated aliases
have been removed. The guides cover spatial and moving boundary values,
registered parameters, stress-free component conditions, and the supported
CPU/GPU solver paths.

## Build the website locally

From the repository root:

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Open `docs/build/index.html` after the build. See the
[documentation guide](README.md) for the source layout, checks, and
deployment of pull request previews, development builds, and releases.

## Contributing

See [Contributing to Tarang.jl](../CONTRIBUTING.md) for bug reports and pull
requests. The [architecture guide](development/architecture.md) maps the
codebase, and the [testing guide](development/testing.md) lists test commands.

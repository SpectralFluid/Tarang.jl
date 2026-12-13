# Tarang.jl Documentation

This directory contains the source for Tarang.jl documentation, built using [Documenter.jl](https://github.com/JuliaDocs/Documenter.jl).

## Documentation structure

[`make.jl`](make.jl) defines the website navigation, build settings, and
deployment. Only the manual under [`src/`](src/) is published.

| Location under `docs/` | What belongs here |
|:---|:---|
| [`src/index.md`](src/index.md) | Home page and quick start |
| [`src/getting_started/`](src/getting_started/) | Installation, first steps, and MPI setup |
| [`src/problems/`](src/problems/) | Initial value, linear and nonlinear boundary value, and eigenvalue workflows |
| [`src/tutorials/`](src/tutorials/) | Worked PDE tutorials, boundary conditions, analysis, and output |
| [`src/pages/`](src/pages/) | User guides, including configuration, fields, solvers, and parallelism |
| [`src/api/`](src/api/) | API reference, including GPU backends, forcing, models, and I/O |
| [`src/examples/`](src/examples/) | [Script index](src/examples/index.md), gallery, and focused examples |
| [`src/notebooks/`](src/notebooks/) | Markdown walkthroughs of channel flow, convection, and the Taylor–Green vortex |
| [`src/assets/`](src/assets/) | Styles, plots, movies, and downloadable data and code |
| [`development/`](development/) | Repository guides to [architecture](development/architecture.md) and [testing](development/testing.md) |
| [`figures/`](figures/) | Separate Julia project and scripts for generating tutorial assets |

The [runnable examples](../examples/) live at the repository root. The
files in `docs/src/examples/` explain how to use them. Keep the script
index in sync when renaming or adding examples.

## Building documentation locally

Use Julia 1.10 or later. From the repository root, install the package and
documentation dependencies and build the manual.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The docs project points to the parent checkout. Check the package path in
the build log, especially after moving a checkout. Run the
last command again after editing the manual. Pre-rendered QG and SQG movies
ship with the sources, so the build needs no GPU.

For a fresh environment, [`build_docs.sh`](build_docs.sh) removes the local
`docs/Manifest.toml` and generated `docs/build/` before resolving dependencies.

Open `docs/build/index.html` or serve the preview from the repository root.

```bash
python3 -m http.server 8000 --directory docs/build
```

## Automatic deployment

The [Documentation workflow](../.github/workflows/Documentation.yml) builds
the checkout with Documenter, publishes to the `gh-pages` branch using
`GITHUB_TOKEN`, and requests a GitHub Pages build.

| Source | Published manual |
|---|---|
| Push to `main` | [Development docs](https://spectralfluid.github.io/Tarang.jl/dev/) |
| Release tag | Versioned docs and the [stable manual](https://spectralfluid.github.io/Tarang.jl/stable/) for the latest stable release |
| Same-repository pull request | Preview at `https://spectralfluid.github.io/Tarang.jl/previews/PR<number>/` |

## Updating the manual

1. Edit a page in `docs/src/` or add a Markdown file in the relevant directory.
   Register each new page once in the `pages` list in [`make.jl`](make.jl).
2. Link the page from a related guide. Use relative links to Markdown files
   and `@ref` for headings or docstrings that Documenter can resolve.
3. Check the API and examples against the local implementation. The
   [public API registry](../src/public_api.jl) loads supported names from
   [`src/api/public/`](../src/api/public/).
4. Run the checks below and inspect the HTML before opening a pull request.

### Examples and references

Give runnable snippets their own imports, setup, and a result the reader can
check. Mark continuations in the surrounding text. For example, a page in
`docs/src/pages/` can demonstrate a field resize and link to the basis API.

````markdown
```julia
using Tarang

u = ScalarField(PeriodicDomain(16), "u")
set!(u, sin)
set_scales!(u, 1.5)
@assert size(grid_data!(u)) == (24,)
```

See [Real Fourier bases](../api/bases.md#RealFourier) for the grid convention.
````

Use an `@docs` block to include an existing docstring in the reference. Link
other pages to the canonical entry. See [the bases API](src/api/bases.md)
for an example.

### Writing guidelines

Start with the calculation the reader wants to perform. Give a small working
example before discussing performance or backend restrictions. In API pages,
include the call signature, arguments, return value, and any changes to the
input fields. Link to related functions and the guide that uses them.

Use double backticks for inline mathematics and a `math` block for a displayed
equation. Put restrictions next to the code they affect.

````markdown
For diffusivity ``\kappa > 0`` the heat equation is

```math
\partial_t T = \kappa \nabla^2 T .
```

!!! note "Distributed fields"
    Choose the grid resolution before constructing a distributed field.
````

### Checks

```bash
julia --project=. test/test_webdocs_code.jl
julia --project=docs docs/make.jl
```

[`test/test_webdocs_code.jl`](../test/test_webdocs_code.jl) checks navigation,
repository paths, architecture loaders, selected API names, and code fences.
The [testing guide](development/testing.md) describes optional CPU and MPI
example runs. Documenter runs doctests and checks internal cross-references.
Missing docstrings in the manual produce warnings. Broken references and
invalid `@docs` entries fail the build.

For pull requests and issue reporting, see [Contributing](../CONTRIBUTING.md).

## Resources

- [Documenter.jl Documentation](https://juliadocs.github.io/Documenter.jl/)
- [Julia Documentation](https://docs.julialang.org/)
- [Markdown Guide](https://www.markdownguide.org/)

## Questions?

- **GitHub Issues**: Report documentation bugs
- **GitHub Discussions**: Ask questions about docs
- **Pull Requests**: Suggest improvements

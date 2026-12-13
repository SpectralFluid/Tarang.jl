# Contributing to Tarang.jl

Report bugs in [Issues](https://github.com/SpectralFluid/Tarang.jl/issues)
or ask questions in [Discussions](https://github.com/SpectralFluid/Tarang.jl/discussions).
For a bug report, include a small example, the Julia and Tarang.jl versions,
the backend you used, and the expected and actual results.

## Pull requests

Submit pull requests against `main`. Use four-space indentation, 92-character
lines, `snake_case` for functions, and `CamelCase` for types.

Use the [architecture guide](docs/development/architecture.md) to find the
source files for a feature. The [testing guide](docs/development/testing.md)
lists the CPU, GPU, and MPI test commands. Describe the checks you ran in
your pull request.

## Updating the web documentation

Edit the manual under `docs/src/` and add each new page to the navigation in
`docs/make.jl`. Use `docs/src/problems/` for solver workflows, `docs/src/pages/`
for guides, and `docs/src/api/` for reference pages. Link runnable examples
from the [script index](docs/src/examples/index.md). Keep contributor guides
in `docs/development/` so they stay outside the published manual.

From the repository root, check the source references and examples, then build
against this checkout. The build log should point to this copy of `src/Tarang.jl`.

```bash
julia --project=. test/test_webdocs_code.jl
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Open `docs/build/index.html` to preview the result. The
[documentation guide](docs/README.md) covers writing conventions, checks,
pull request previews, and deployment.

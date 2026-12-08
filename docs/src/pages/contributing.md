# Contributing

Submit pull requests against `main`. Use four-space indentation, 92-character
lines, `snake_case` for functions, and `CamelCase` for types.

[Architecture](architecture.md) maps code to its owners. [Testing](testing.md)
lists the CPU, GPU, and MPI test commands.

## Updating the web documentation

Edit the manual under `docs/src/` and add new pages to `docs/make.jl`.

Build against this checkout from the repository root:

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Open `docs/build/index.html` to preview the result. The Documentation workflow
publishes same-repository pull request previews, `main` to the
[development manual](https://spectralfluid.github.io/Tarang.jl/dev/), and
release tags to the [stable manual](https://spectralfluid.github.io/Tarang.jl/stable/).

Report bugs in [Issues](https://github.com/SpectralFluid/Tarang.jl/issues)
or ask questions in [Discussions](https://github.com/SpectralFluid/Tarang.jl/discussions).

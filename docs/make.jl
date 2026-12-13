using Documenter
using Tarang

# Set up documentation generation
println("Building Tarang.jl documentation...")
println("  Tarang.jl loaded from: $(pathof(Tarang))")

DocMeta.setdocmeta!(Tarang, :DocTestSetup, :(using Tarang); recursive=true)

#####
##### Documentation configuration
#####

# HTML format configuration
format = Documenter.HTML(
    prettyurls = get(ENV, "CI", "false") == "true",
    canonical = "https://spectralfluid.github.io/Tarang.jl/stable",
    assets = [
        "assets/custom.css",
    ],
    mathengine = MathJax3(),
    collapselevel = 1,
    sidebar_sitename = true,
    edit_link = "main",
    repolink = "https://github.com/SpectralFluid/Tarang.jl",
    size_threshold = 200 * 1024^2,  # 200 MiB
    size_threshold_warn = 10 * 1024^2   # 10 MiB warning
)

# Documentation pages structure
pages = Any[
    "Home" => "index.md",
    "Getting Started" => Any[
        "Installation" => "getting_started/installation.md",
        "First Steps" => "getting_started/first_steps.md",
        "Running with MPI" => "getting_started/running_with_mpi.md",
        "Configuration" => "pages/configuration.md",
    ],
    "Solving PDEs" => Any[
        "Choosing a Problem" => "pages/problems.md",
        "Initial Value Problems" => Any[
            "Setup & Time Evolution" => "problems/initial_value.md",
            "2D Rayleigh-Benard" => "tutorials/ivp_2d_rbc.md",
            "3D Turbulence" => "tutorials/ivp_3d_turbulence.md",
            "Decaying & Forced QG Turbulence" => "tutorials/qg_turbulence.md",
            "Decaying SQG Turbulence" => "tutorials/sqg_turbulence.md",
            "Surface Dynamics" => "tutorials/surface_dynamics.md",
            "Rotating Shallow Water" => "tutorials/rotating_shallow_water.md",
        ],
        "Linear Boundary Value Problems" => Any[
            "Setup & Linear Solve" => "problems/linear_boundary_value.md",
            "2D Poisson" => "tutorials/lbvp_2d_poisson.md",
        ],
        "Nonlinear Boundary Value Problems" => Any[
            "Setup & Newton Iteration" => "problems/nonlinear_boundary_value.md",
            "Lane–Emden" => "tutorials/nlbvp_lane_emden.md",
        ],
        "Eigenvalue Problems" => Any[
            "Setup & Spectrum" => "problems/eigenvalue.md",
            "Stability Analysis" => "tutorials/eigenvalue_problems.md",
        ],
    ],
    "Examples & Output" => Any[
        "Analysis & Output" => "tutorials/analysis_and_output.md",
        "Examples Gallery" => "examples/gallery.md",
        "Example Scripts" => "examples/index.md",
        "Worked Examples" => Any[
            "Fluid Dynamics" => "examples/fluid_dynamics.md",
            "Heat Transfer" => "examples/heat_transfer.md",
            "Eigenvalue Analysis" => "examples/eigenvalue_analysis.md",
        ],
        "GPU Examples" => Any[
            "Portable Kernels" => "examples/kernel_operation.md",
            "Transform Dispatch" => "examples/gpu_fft_heuristics.md",
            "CUDA Preconditioning" => "examples/gpu_solvers_preconditioning.md",
        ],
        "Notebooks" => Any[
            "Channel Flow" => "notebooks/channel_flow.md",
            "Rayleigh–Bénard Convection" => "notebooks/rayleigh_benard.md",
            "Taylor–Green Vortex" => "notebooks/taylor_green.md",
        ],
    ],
    "User Guide" => Any[
        "Coordinates" => "pages/coordinates.md",
        "Bases" => "pages/bases.md",
        "Domains" => "pages/domains.md",
        "Fields" => "pages/fields.md",
        "Operators" => "pages/operators.md",
        "Custom Operators" => "pages/custom_operators.md",
        "Solvers" => "pages/solvers.md",
        "Time Steppers" => "pages/timesteppers.md",
        "Analysis" => "pages/analysis.md",
        "Temporal Filters" => "pages/temporal_filters.md",
        "GPU Computing" => "pages/gpu_computing.md",
        "Parallelism" => "pages/parallelism.md",
        "Performance Optimization" => "pages/optimization.md",
        "Stochastic Forcing" => "pages/stochastic_forcing.md",
        "LES Models" => "pages/les_models.md",
        "GQL Approximation" => "pages/gql_approximation.md",
        "Tau Method" => "pages/tau_method.md",
        "Boundary Conditions" => "tutorials/boundary_conditions.md",
    ],
    "API Reference" => Any[
        "Coordinates" => "api/coordinates.md",
        "Bases" => "api/bases.md",
        "Domains" => "api/domains.md",
        "Fields" => "api/fields.md",
        "Operators" => "api/operators.md",
        "Problems" => "api/problems.md",
        "Solvers" => "api/solvers.md",
        "Time Steppers" => "api/timesteppers.md",
        "GPU" => "api/gpu.md",
        "Stochastic Forcing" => "api/stochastic_forcing.md",
        "LES Models" => "api/les_models.md",
        "Analysis" => "api/analysis.md",
        "I/O" => "api/io.md",
    ],
]

#####
##### Build documentation
#####

println("Generating documentation with Documenter.jl...")

makedocs(;
    modules = [Tarang],
    authors = "Subhajit Kar",
    repo = "https://github.com/SpectralFluid/Tarang.jl/blob/{commit}{path}#{line}",
    sitename = "Tarang.jl",
    format = format,
    pages = pages,
    clean = true,
    doctest = true,
    linkcheck = false,
    # A `@docs` block naming a function that no longer exists, or a dead cross-reference, is a
    # DOC BUG — the docs have drifted from the code. `:docs_block` and `:cross_references` were
    # in `warnonly`, so the build stayed green through exactly that kind of rot; they are now
    # errors.
    #
    # `:missing_docs` stays a warning (not an error) on purpose: `checkdocs = :exports` reports
    # every exported symbol whose docstring is not reproduced somewhere in the manual, and the
    # API pages are currently hand-written prose rather than `@docs` blocks — so that list is
    # ~1000 entries long and failing on it would only teach people to re-add `warnonly`. The
    # warning is the honest signal; shrinking it is the follow-up work.
    checkdocs = :exports,
    warnonly = [:missing_docs],
    draft = false
)

#####
##### Deploy documentation
#####

if get(ENV, "CI", "false") == "true"
    println("Deploying documentation...")

    # TagBot creates release tags with GITHUB_TOKEN, which does not start a tag
    # `push` run, so TagBot.yml sends a `tagbot-release` repository_dispatch and
    # Documentation.yml checks that tag out. For this event GitHub sets GITHUB_REF
    # to the default branch, and Documenter only deploys push-like events, so
    # describe the run as the tag push it stands in for.
    deploy_config = if get(ENV, "GITHUB_EVENT_NAME", "") == "repository_dispatch"
        Documenter.GitHubActions(ENV["GITHUB_REPOSITORY"], "push",
                                 "refs/tags/" * ENV["TARANG_DOCS_TAG"])
    else
        Documenter.GitHubActions()
    end

    deploydocs(;
        repo = "github.com/SpectralFluid/Tarang.jl.git",
        devbranch = "main",
        target = "build",
        deps = nothing,
        make = nothing,
        versions = ["stable" => "v^", "v#.#", "dev" => "dev"],
        forcepush = false,
        deploy_config = deploy_config,
        push_preview = true
    )
else
    println("Skipping deployment (not running in CI)")
    println("Documentation built successfully!")
    println("Open docs/build/index.html to view locally")
end

println("Documentation build complete!")

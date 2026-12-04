# julia --project test/run_mpi_ci.jl [nprocs] [--list]
include("file_lists.jl")

const RANK_ARGS = filter(!=("--list"), ARGS)
length(RANK_ARGS) <= 1 || error("Usage: run_mpi_ci.jl [nprocs] [--list]")
const NPROCS = parse(Int, isempty(RANK_ARGS) ? get(ENV, "TARANG_MPI_NPROCS", "4") : only(RANK_ARGS))
const FILESET = get(ENV, "TARANG_MPI_FILESET", "mpi")
const FILES = mpi_test_files(NPROCS; fileset=FILESET)

if "--list" in ARGS
    foreach(println, FILES)
else
    using MPI
    include("ci_runner.jl")
    const PROJECT_DIR = dirname(Base.active_project())
    const MPI_JULIA = `$(MPI.mpiexec()) -n $NPROCS $(Base.julia_cmd()) --project=$PROJECT_DIR`
    const RUNNER = joinpath(@__DIR__, "ci_runner.jl")

    # Coverage belongs to the Julia processes on the ranks, where Tarang runs.
    const COVERAGE_FLAGS = get(ENV, "TARANG_MPI_COVERAGE", "false") == "true" ?
        ["--code-coverage=user"] : String[]
    run_ci_files(FILES, "MPI summary ($FILESET @ $NPROCS ranks)") do path
        `$MPI_JULIA $COVERAGE_FLAGS $RUNNER $path $NPROCS`
    end
end

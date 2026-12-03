# Single-GPU CI and opt-in Pkg.test() entry point.
using Tarang, CUDA

include("file_lists.jl")
include("ci_runner.jl")
require_ci_cuda()

const GPU_PROJECT = dirname(Base.active_project())
const GPU_RUNNER = joinpath(@__DIR__, "ci_runner.jl")
run_ci_files(GPU_TEST_FILES, "GPU summary") do path
    `$(Base.julia_cmd()) --project=$GPU_PROJECT $GPU_RUNNER --cuda $path`
end

using Test
using Tarang

include("file_lists.jl")
include("ci_runner.jl")
require_test_checkout(Tarang)

const RUN_GPU_TESTS = get(ENV, "TARANG_RUN_GPU_TESTS", "false") == "true"
const SERIAL_TEST_FILES = serial_test_files(;
    optional=get(ENV, "TARANG_RUN_OPTIONAL_TESTS", "false") == "true",
    only_optional=get(ENV, "TARANG_ONLY_OPTIONAL_TESTS", "false") == "true",
    gpu=RUN_GPU_TESTS)

@testset "Tarang" begin
    for file in SERIAL_TEST_FILES
        @testset "$file" begin
            include(file)
        end
    end

    if RUN_GPU_TESTS
        @testset "CUDA" begin
            project = dirname(Base.active_project())
            driver = joinpath(@__DIR__, "run_gpu_ci.jl")
            run(`$(Base.julia_cmd()) --project=$project $driver`)
        end
    end
end

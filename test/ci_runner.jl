using Test

function require_test_checkout(tarang)
    checkout = dirname(@__DIR__)
    loaded = pkgdir(tarang)
    samefile(checkout, loaded) || error("CI expected Tarang at $checkout, loaded $loaded")
end

function require_ci_cuda()
    require_test_checkout(Tarang)
    CUDA.functional() || error("Single-GPU tests require a functional CUDA device")
    Base.get_extension(Tarang, :TarangCUDAExt) === nothing && error("TarangCUDAExt did not load")
end

# Run all selected files even if one process fails. Keep the GPU summary format
# consumed by scripts/gpu_ci_report.sh.
function run_ci_files(command, files, label)
    isempty(files) && error("No test files selected for $label")
    failed = String[]
    for (index, file) in enumerate(files)
        println("\n>>> [$index/$(length(files))] $file")
        flush(stdout)
        try
            run(command(joinpath(@__DIR__, file)))
        catch err
            err isa InterruptException && rethrow()
            push!(failed, file)
            @error "Test process failed" file exception=err
        end
    end
    println("$label: $(length(files) - length(failed)) passed, $(length(failed)) failed")
    isempty(failed) || error("Failed tests: " * join(failed, ", "))
end

# A process that exits early never completed its selected CI case. Individual
# scripts can still be run directly with their standalone skip behavior.
if abspath(PROGRAM_FILE) == @__FILE__
    const CI_MPI_CASE = length(ARGS) == 2 && first(ARGS) != "--cuda"
    if first(ARGS) == "--cuda"
        using Tarang, CUDA
        require_ci_cuda()
    elseif CI_MPI_CASE
        using MPI
        MPI.Init()
        import Tarang
        require_test_checkout(Tarang)
        let expected = parse(Int, ARGS[2]), actual = MPI.Comm_size(MPI.COMM_WORLD)
            actual == expected || error("Expected $expected MPI ranks, got $actual")
        end
        if get(ENV, "TARANG_MPI_FILESET", "mpi") == "distributed_gpu"
            using Tarang, CUDA, NCCL
            CUDA.functional() || error("Distributed GPU tests require functional CUDA on every rank")
            Base.get_extension(Tarang, :TarangCUDAExt) === nothing && error("TarangCUDAExt did not load")
        end
    end
    let file = CI_MPI_CASE ? first(ARGS) : last(ARGS), finished = Ref(false)
        atexit() do code
            if iszero(code) && !finished[]
                println(stderr, basename(file), " exited before its assertions completed")
                exit(1)
            end
        end
        if CI_MPI_CASE
            # MPI cases also use @assert and some assign checks to specific ranks.
            include(file)
        else
            results = @testset "$(basename(file))" begin
                include(file)
            end
            counts = Test.get_test_counts(results)
            # Julia 1.10 returns a tuple. Julia 1.11 introduced TestCounts.
            passes = counts isa Tuple ? counts[1] + counts[5] : counts.passes + counts.cumulative_passes
            passes > 0 || error("$(basename(file)) ran no passing assertions")
        end
        finished[] = true
    end
end

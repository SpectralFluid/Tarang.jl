using Test
isdefined(@__MODULE__, :require_test_checkout) || include("ci_runner.jl")

@testset "Test file inventory" begin
    @test_throws "CI expected Tarang" require_test_checkout(Test)
    all_test_files = Set(filter(name -> startswith(name, "test_") && endswith(name, ".jl"),
                                readdir(@__DIR__)))

    groups = (TEST_FILES, OPTIONAL_TEST_FILES, GPU_TEST_FILES, MPI_TEST_FILES,
              DISTRIBUTED_GPU_TEST_FILES)
    for files in groups
        @test allunique(files)
    end
    known_test_files = Set(vcat(groups...))

    @test isempty(setdiff(all_test_files, known_test_files))
    @test isempty(setdiff(known_test_files, all_test_files))

    @test serial_test_files() == TEST_FILES
    @test serial_test_files(; only_optional=true) == OPTIONAL_TEST_FILES
    @test serial_test_files(; optional=true) == vcat(TEST_FILES, OPTIONAL_TEST_FILES)
    with_gpu = vcat(serial_test_files(; optional=true, gpu=true), GPU_TEST_FILES)
    @test allunique(with_gpu)
    @test Set(with_gpu) == union(Set(TEST_FILES), OPTIONAL_TEST_FILES, GPU_TEST_FILES)

    @testset "MPI selection covers the CI rank matrix" begin
        one, two, four = mpi_test_files.((1, 2, 4))
        @test union(Set(one), two, four) == Set(MPI_TEST_FILES)
        @test "test_transpose_geometry_reuse.jl" ∉ one  # already in the serial suite
        @test "test_transpose_geometry_reuse.jl" in two
        @test "test_mpi_implicit_advection.jl" in one  # has a single-rank parser test
        @test "test_mpi_dealiasing_product.jl" ∉ one
        @test "test_mpi_dealiasing_product.jl" in two
        @test "test_mpi_distributor_remainder_np2.jl" in setdiff(two, four)
        @test "test_mpi_distributor_match_np4.jl" in setdiff(four, two)
        @test "test_stochastic_forcing_subcomm.jl" ∉ mpi_test_files(3)
        @test "test_stochastic_forcing_subcomm.jl" in mpi_test_files(6)
        @test_throws ArgumentError mpi_test_files(0)
        @test_throws ArgumentError mpi_test_files(2; fileset="unknown")

        driver = joinpath(@__DIR__, "run_mpi_ci.jl")
        @test readlines(`$(Base.julia_cmd()) $driver 1 --list`) == one
        if Sys.isunix()
            wrapper = joinpath(@__DIR__, "run_mpi_tests.sh")
            julia = joinpath(Sys.BINDIR, Base.julia_exename())
            cmd = addenv(`bash $wrapper 2 --gpu --list`, "JULIA" => julia)
            @test readlines(cmd) == vcat(two, DISTRIBUTED_GPU_TEST_FILES)
        end
    end

    @testset "Isolated test files must complete assertions" begin
        runner = joinpath(@__DIR__, "ci_runner.jl")
        mktempdir() do dir
            file = joinpath(dir, "case.jl")
            for (body, expected) in (("@testset \"nested\" begin; @test 1 + 1 == 2; end", true),
                                     ("@test false", false), ("@test_skip true", false),
                                     ("exit(0)", false))
                write(file, "using Test\n" * body)
                cmd = `$(Base.julia_cmd()) --startup-file=no $runner $file`
                @test success(pipeline(cmd; stdout=devnull, stderr=devnull)) == expected
            end
        end
    end

    # A registered file that exists on disk but is not tracked by git passes
    # locally and fails on every clean clone. It has happened three times.
    tracked = try
        Set(basename.(filter(!isempty, split(read(
            setenv(`git ls-files -- test/`; dir=joinpath(@__DIR__, "..")),
            String), '\n'))))
    catch err
        @info "git unavailable; skipping tracked-file check" exception = err
        nothing
    end
    if tracked !== nothing
        untracked = sort!(collect(setdiff(known_test_files, tracked)))
        isempty(untracked) || @error "registered test files not tracked by git" untracked
        @test isempty(untracked)
    end
end

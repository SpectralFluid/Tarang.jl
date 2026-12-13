"""
Extension-load smoke test for TarangCUDAExt.

CUDA.jl loads fine on machines WITHOUT an NVIDIA GPU (`CUDA.functional()` is
simply false), so this test runs everywhere and catches the whole class of
load-fatal extension bugs without hardware:
  - same-signature method overwriting between ext and src (precompile error)
  - unqualified definitions of imported functions (load error)
  - include-order UndefVarErrors inside the extension
  - broken hook registration in TarangCUDAExt.__init__

A GPU audit found the extension had NEVER loaded successfully — every GPU test
was gated on `CUDA.functional()` and silently skipped, so nothing caught it.
"""

using Test
using Tarang

const _CUDA_LOADED = try
    @eval using CUDA
    true
catch err
    @info "CUDA.jl unavailable; skipping extension-load smoke test" err
    false
end

@testset "TarangCUDAExt extension loads" begin
    if !_CUDA_LOADED
        @test_skip "CUDA.jl not installable/loadable in this environment"
    else
        ext = Base.get_extension(Tarang, :TarangCUDAExt)
        @test ext !== nothing

        # Dispatch wiring: the ext adds a CuDevice _gpu_device method, a
        # Val{:cuda} _cuda_functional method, and the two transform backends.
        # The backends are dispatched (::GPU beats Tarang's
        # ::AbstractArchitecture fallback), so "is the backend wired?" is a
        # method-table question, not a `Ref` that may still hold `nothing`.
        @test which(Tarang._gpu_device, Tuple{Val{:cuda},Int}).module === ext
        for f in (Tarang._gpu_forward_transform_backend!, Tarang._gpu_backward_transform_backend!)
            m = which(f, Tuple{Tarang.GPU{CUDA.CuDevice}, Tarang.ScalarField})
            @test m.module === ext          # the ext's method wins, not the error fallback
        end

        # GPU solver activation (was dead in every load order before the fix)
        @test Tarang.CUDA_AVAILABLE[]
        @test Tarang._gpu_cusolver_module() === CUDA.CUSOLVER
        @test Tarang._gpu_cusparse_module() === CUDA.CUSPARSE
        @test !isdefined(Tarang, :_CUDA_MOD)
        for name in ("cuda_lu", "cuda_dense", "cuda_cg", "cuda_gmres", "cuda_sparse")
            @test haskey(Tarang.MatSolvers.SOLVER_REGISTRY, name)
        end

        # CG and GMRES call axpy! in Tarang's module. An import of BLAS.axpy!
        # sent CuVectors to host BLAS even when CUDA.jl was loaded.
        for T in (Float32, ComplexF64)
            V = CUDA.CuVector{T}
            @test which(Tarang.axpy!, Tuple{T,V,V}).module === CUDA.CUBLAS
        end

        # has_cuda() now reflects CUDA.functional() rather than a stale false
        @test Tarang.has_cuda() == CUDA.functional()
        real_grid = CUDA.CuMatrix{Float32}
        @test which(Tarang.gpu_resample_grid_data!,
                    Tuple{real_grid,real_grid,NTuple{2,Int},NTuple{2,Int}}).module === ext
        @test which(Tarang._padded_plan_spectrum,
                    Tuple{CUDA.CUFFT.CuFFTPlan,Tarang.GPU{CUDA.CuDevice},Type{Float32},NTuple{2,Int}}).module === ext

        # A seeded fill_random!(...; reproducible=false) reaches CUDA.jl's native
        # generator — `CUDA.default_rng()`, the one randn!/rand! on a CuArray draw
        # from — through the extension's hook, not the src fallback that throws.
        m = which(Tarang._seed_device_rng!, Tuple{Tarang.GPU{CUDA.CuDevice}, Int})
        @test m.module === ext
        @test hasmethod(CUDA.default_rng, Tuple{})
    end
end

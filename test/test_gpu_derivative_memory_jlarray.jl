using Test, Tarang
using Random: MersenneTwister
import GPUArrays, JLArrays

GPUArrays.allowscalar(false)

@testset "3D derivative workspace on JLArray" begin
    rng = MersenneTwister(37)
    for T in (Float64, ComplexF64), axis in 1:3
        host = rand(rng, T, 7, 9, 11)
        n = size(host, axis)
        matrix = rand(rng, T, n, n)
        input = JLArrays.JLArray(host)
        D = JLArrays.JLArray(matrix)
        expected = mapslices(v -> matrix * v, host; dims=axis)

        Tarang._apply_1d_matrix!(input, D, axis, nothing)
        @test Array(input) ≈ expected
        workspace = Tarang._diff_matmul_workspace(input, axis)
        @test workspace[1] isa JLArrays.JLArray
        @test workspace[2] isa JLArrays.JLArray

        copyto!(input, host)
        Tarang._apply_1d_matrix!(input, D, axis, nothing)
        @test Tarang._diff_matmul_workspace(input, axis) === workspace
        @test Array(input) ≈ expected
    end
end

@testset "JLArray field copies own both buffers" begin
    @eval Tarang.array_type(::Tarang.GPU{<:JLArrays.JLBackend}) = JLArrays.JLArray
    @eval Tarang.array_type(::Tarang.GPU{<:JLArrays.JLBackend}, ::Type{T}) where T = JLArrays.JLArray{T}

    coords = CartesianCoordinates("x")
    dist = Distributor(coords; device=Tarang.GPU(JLArrays.JLBackend()))
    try
        xb = RealFourier(coords["x"]; size=9)
        for bases in ((), (xb,)), layout in (:g, :c), clone in (copy, deepcopy)
            field = ScalarField(dist, "copy", bases, Float64)
            field.current_layout = layout
            fill!(get_grid_data(field), 2.0)
            fill!(get_coeff_data(field), 3.0 + im)
            data = layout === :g ? get_grid_data : get_coeff_data
            original = Array(data(field))

            copied = clone(field)
            @test get_grid_data(copied) isa JLArrays.JLArray
            @test get_coeff_data(copied) isa JLArrays.JLArray
            @test get_grid_data(copied) !== get_grid_data(field)
            @test get_coeff_data(copied) !== get_coeff_data(field)
            @test copied.current_layout === layout
            @test Array(data(copied)) == original
            fill!(data(copied), 9)
            @test Array(data(field)) == original
        end
    finally
        close(dist)
    end
end

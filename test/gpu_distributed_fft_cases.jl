# Compare full per-rank spectra and inverse transforms against a host reference
# while reusing the same distributed plan across element types.
function check_distributed_fft_precision(arch, comm, types; device_id=nothing)
    config = DistributedGPUConfig(comm, (6, 8); cuda_aware_mpi=true, device_id)
    plan = DistributedGPUFFT(config)
    owned = Tarang.get_local_range(8, config.size, config.rank)
    for T in types
        source = [complex(T(i + j) + T(2.0^-30), T(i - j)) for i in 1:6, j in 1:8]
        data = on_architecture(arch, source[:, owned])
        transformed, restored = similar(data), similar(data)
        distributed_fft_forward!(transformed, data, plan)
        tolerance = 20 * eps(T)
        spectrum = Tarang.FFTW.fft(source)[:, owned]
        @test Array(transformed) ≈ spectrum rtol=tolerance atol=tolerance
        @test Array(data) == source[:, owned]
        saved_spectrum = Array(transformed)
        distributed_fft_backward!(restored, transformed, plan)
        @test Array(restored) ≈ source[:, owned] rtol=tolerance atol=tolerance
        @test Array(transformed) == saved_spectrum
        transpose_work = plan.transpose_work
        distributed_fft_forward!(restored, restored, plan)
        if config.size > 1
            @test eltype(transpose_work) === Complex{T}
            @test plan.transpose_work === transpose_work
        end
        @test Array(restored) ≈ spectrum rtol=tolerance atol=tolerance

        real_data = on_architecture(arch, real.(source[:, owned]))
        distributed_fft_forward!(transformed, real_data, plan)
        @test Array(transformed) ≈ Tarang.FFTW.fft(real.(source))[:, owned] rtol=tolerance atol=tolerance
    end
end

function check_gpu_halo_buffers(arch, comm)
    dist = Distributor(CartesianCoordinates("x","y"); comm, device=arch, dtype=Float32)
    try
        buffers = Tarang.get_communication_buffers(dist, (2,3), 1)
        for buffer in buffers
            @test Tarang.architecture(buffer) == arch
            @test size(buffer) == (dist.size == 1 ? (0,) : (2,3))
        end
        if dist.size > 1
            fill!(buffers.send_left, dist.rank)
            fill!(buffers.send_right, dist.rank)
            Tarang.neighbor_exchange!(buffers..., 1, dist)
            left, right = Tarang.get_neighbor_ranks(dist, 1)
            @test all(==(left), Array(buffers.recv_left))
            @test all(==(right), Array(buffers.recv_right))
        end
    finally
        close(dist)
    end
end

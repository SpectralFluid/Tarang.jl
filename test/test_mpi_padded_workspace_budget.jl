using Test, MPI, Tarang
using Tarang: PencilArrays

MPI.Initialized() || MPI.Init()
const COMM = MPI.COMM_WORLD
const NP = MPI.Comm_size(COMM)

@noinline function _padded_scratch_refs(dist)
    ws = only(values(dist.padded_product_workspaces))
    return WeakRef(ws), WeakRef(parent(first(ws.buffers))), WeakRef(ws.real_batch.a)
end

@testset "Padded-product workspace budget (np=$NP)" begin
    coords = CartesianCoordinates("x", "y", "z")
    dist = Distributor(coords; dtype=Float64, device=CPU())
    ns = (16, 16, 8)
    bs = Tuple(RealFourier(coords[c]; size=n, bounds=(0.0, 2pi), dealias=1.5)
               for (c, n) in zip(("x", "y", "z"), ns))
    u = ScalarField(dist, "u", bs, Float64)
    v = ScalarField(dist, "v", bs, Float64)
    ug, vg = grid_data!(u), grid_data!(v)
    @test (ug isa PencilArrays.PencilArray) == (NP > 1)
    ax = ug isa PencilArrays.PencilArray ? PencilArrays.pencil(ug).axes_local : axes(ug)
    x = reshape(2pi .* (collect(ax[1]) .- 1) ./ ns[1], :, 1, 1)
    y = reshape(2pi .* (collect(ax[2]) .- 1) ./ ns[2], 1, :, 1)
    z = reshape(2pi .* (collect(ax[3]) .- 1) ./ ns[3], 1, 1, :)
    ev = Tarang._get_evaluator(dist)
    out = ScalarField(dist, "out", bs, Float64)
    buffers = nothing
    for rep in 1:4
        # Exercise independent operand magnitudes in the packed MPI transform.
        su, sv = ((1.0, 1.0), (1e-100, 1e100), (1e100, 1e-100), (0.0, 1e100))[rep]
        parent(ug) .= su .* (rep .* sin.(3 .* x) .+ cos.(y) .+ 0 .* z)
        parent(vg) .= sv .* (cos.(2 .* x) .+ sin.(z) .+ 0 .* y)
        before_u, before_v = copy(parent(ug)), copy(parent(vg))
        product = Tarang.evaluate_transform_multiply(u, v, ev; result_layout=:g)
        # The fifth x harmonic is resolved; filtering it away would fail this.
        @test parent(grid_data!(product)) ≈ before_u .* before_v atol=1e-11
        @test parent(ug) == before_u
        @test parent(vg) == before_v
        if NP == 1
            # One-rank MPI uses the serial workspace, so no distributed scratch
            # or transpose counters should be created. Keep numerical checks above.
            @test isempty(dist.padded_product_workspaces)
        else
            # The solver can overwrite an output previously in coefficient space.
            coeff_data!(out)
            @test Tarang._dealiased_lazy_product!(out, u, v) === out
            @test out.current_layout === :g
            @test parent(grid_data!(out)) ≈ before_u .* before_v atol=1e-11
            @test isempty(ev.nl_result_pool)
            ws = only(values(dist.padded_product_workspaces))
            retained = MPI.Allreduce(Tarang._padded_dist_scratch_bytes(ws), MPI.SUM, COMM)
            # Two partly expanded pencils plus the real FFT batch, counted
            # with each rank's actual local allocation on uneven meshes.
            @test retained <= 8 * prod(ns) * sizeof(ComplexF64)
            @test length(ws.buffers) == 2
            @test ws.real_batch !== nothing
            first_pen = first(values(ws.pencils))
            @test all(p -> p.send_buf === first_pen.send_buf && p.recv_buf === first_pen.recv_buf,
                      values(ws.pencils))
            if buffers !== nothing
                @test length(buffers) == length(ws.buffers)
                @test all(a === b for (a, b) in zip(buffers, ws.buffers))
            end
            buffers = copy(ws.buffers)
            @test hasproperty(ws, :transpose_count)
            if hasproperty(ws, :transpose_count)
                # Both real operands share the two padding transposes. Two more
                # transposes return the truncated product to its original layout.
                @test ws.transpose_count == (iszero(su) ? 0 : 4)
                @test ws.transpose_elements <= 12 * prod(ns)
                @test all(isnothing, ws.leases)
            end
        end
    end
    close(dist)
    @test isempty(dist.padded_product_workspaces)
    @test dist.nonlinear_evaluator === nothing
    close(dist)
end

@testset "Padded scratch reuse across precisions and complex operands" begin
    for T in (Float32, ComplexF32, ComplexF64)
        coords = CartesianCoordinates("x", "y", "z")
        dist = Distributor(coords; dtype=T, device=CPU())
        basis = T <: Complex ? ComplexFourier : RealFourier
        bs = Tuple(basis(coords[c]; size=12, bounds=(0.0, 2pi), dealias=1.5)
                   for c in ("x", "y", "z"))
        u, v = ScalarField(dist, "u", bs, T), ScalarField(dist, "v", bs, T)
        ug, vg = grid_data!(u), grid_data!(v)
        ax = ug isa PencilArrays.PencilArray ? PencilArrays.pencil(ug).axes_local : axes(ug)
        x = reshape(2pi .* (collect(ax[1]) .- 1) ./ 12, :, 1, 1)
        y = reshape(2pi .* (collect(ax[2]) .- 1) ./ 12, 1, :, 1)
        z = reshape(2pi .* (collect(ax[3]) .- 1) ./ 12, 1, 1, :)
        ev = Tarang.NonlinearEvaluator(dist; dealiasing_factor=1.5)
        for rep in 1:3
            phase = T <: Complex ? T(im) : T(1)
            parent(ug) .= rep .* sin.(x) .+ phase .* cos.(y) .+ 0 .* z
            parent(vg) .= cos.(2 .* x) .+ phase .* sin.(z) .+ 0 .* y
            a, b = copy(parent(ug)), copy(parent(vg))
            result = Tarang.evaluate_transform_multiply(u, v, ev; result_layout=:c)
            @test parent(grid_data!(result)) ≈ a .* b rtol=3e-6 atol=3e-6
            @test parent(ug) == a
            @test parent(vg) == b
        end
        if NP > 1
            ws = only(values(dist.padded_product_workspaces))
            @test length(ws.buffers) <= (T <: Real ? 2 : 3)
            @test all(isnothing, ws.leases)
        end
        close(dist)
        @test isempty(dist.padded_product_workspaces)
    end
end

@testset "Final Fourier axis and independent distributor lifetimes" begin
    coords = CartesianCoordinates("x", "y")
    for (nx, ny) in ((13, 10), (10, 11))
        # The highest input mode squares to a mean plus a mode above cutoff.
        # For even ny this exercises both splitting and merging the Nyquist bin.
        bs = (RealFourier(coords["x"]; size=nx, bounds=(0.0, 2pi), dealias=1.5),
              RealFourier(coords["y"]; size=ny, bounds=(0.0, 2pi), dealias=1.5))
        d1, d2 = Distributor(coords), Distributor(coords)
        function high_mode(d)
            field = ScalarField(d, "u", bs, Float64)
            g = grid_data!(field)
            ax = g isa PencilArrays.PencilArray ? PencilArrays.pencil(g).axes_local : axes(g)
            y = reshape(2pi .* (collect(ax[2]) .- 1) ./ ny, 1, :)
            parent(g) .= cos.((ny ÷ 2) .* y)
            return field
        end
        u, v = high_mode(d1), high_mode(d2)
        saved = u * u
        @test all(x -> isapprox(x, 0.5; atol=1e-11), parent(grid_data!(saved)))
        @test all(x -> isapprox(x, 0.5; atol=1e-11), parent(grid_data!(v * v)))
        refs = NP > 1 ? _padded_scratch_refs(d2) : ()
        close(d2)
        @test isempty(d2.padded_product_workspaces)
        if NP > 1
            # Keep d2 itself live so a global cache or a stale owner on d2
            # cannot hide behind collection of the distributor.
            GC.gc(true)
            @test all(r -> r.value === nothing, refs)
            @test !isopen(d2)
        end
        @test length(d1.padded_product_workspaces) == (NP > 1 ? 1 : 0)
        one_field = ScalarField(d1, "one", bs, Float64)
        fill!(parent(grid_data!(one_field)), 1.0)
        @test parent(grid_data!(u * one_field)) ≈ parent(grid_data!(u)) atol=1e-11
        if NP > 1
            ev = Tarang._get_evaluator(d1)
            @test isempty(ev.nl_result_pool)
            for _ in 1:5
                # A vector cross product needs two simultaneous borrowed results.
                first_term = Tarang.evaluate_transform_multiply(u, u, ev; own=false)
                second_term = Tarang.evaluate_transform_multiply(u, one_field, ev; own=false)
                @test first_term !== second_term
                @test parent(grid_data!(first_term)) ≈ parent(grid_data!(saved)) atol=1e-11
                @test parent(grid_data!(second_term)) ≈ parent(grid_data!(u)) atol=1e-11
            end
            @test length(ev.nl_result_pool) == 2
        end
        @test all(x -> isapprox(x, 0.5; atol=1e-11), parent(grid_data!(saved)))
        close(d1)
        @test isempty(d1.padded_product_workspaces)
    end
end

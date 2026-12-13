using Test
using MPI
using Tarang

if !MPI.Initialized()
    MPI.Init()
end

const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nprocs = MPI.Comm_size(comm)

if nprocs < 2
    rank == 0 && @warn "MPI spectra consistency test requires >= 2 processes"
    MPI.Finalize()
    exit(0)
end

# 2D RealFourier x RealFourier VectorField, decomposed across ranks (mesh=(nprocs,)).
N = 16
coords = CartesianCoordinates("x", "y")
dist = Distributor(coords; mesh=(nprocs,), dtype=Float64)
xb = RealFourier(coords["x"]; size=N, bounds=(0.0, 2π))
yb = RealFourier(coords["y"]; size=N, bounds=(0.0, 2π))
u = VectorField(dist, "u", (xb, yb), Float64)

# Fill each rank's LOCAL grid slab. A constant field puts energy in the DC bin;
# the exact content is irrelevant to the bug under test (a crash + a per-rank
# num_bins mismatch), only that the distributed spectrum path actually runs.
ensure_layout!(u.components[1], :g)
fill!(Tarang.get_grid_data(u.components[1]), 1.0)
ensure_layout!(u.components[2], :g)
fill!(Tarang.get_grid_data(u.components[2]), 0.0)

# PRE-FIX: this throws on every rank — UndefVarError(`axes_local`) inside
# _get_pencil_array_offsets (bug A), and even with A patched the per-rank
# num_bins mismatch crashes the internal MPI.Allreduce (bug B).
es = Tarang.energy_spectrum(u)
# Scalar path (power_spectrum) shares the same two bugs.
ps = Tarang.power_spectrum(u.components[1])

@testset "MPI spectra run + global consistency (np=$nprocs)" begin
    for (name, sp) in (("energy", es), ("power", ps))
        # (1) num_bins identical on every rank (was per-rank-local pre-fix).
        nb = length(sp.power)
        nb_all = MPI.Allgather(nb, comm)
        @test all(==(nb), nb_all)
        # (2) the returned spectrum is globally MPI.Allreduce'd, hence byte-identical
        #     on all ranks — verify by reducing it again with MAX and MIN.
        pmax = MPI.Allreduce(collect(sp.power), MPI.MAX, comm)
        pmin = MPI.Allreduce(collect(sp.power), MPI.MIN, comm)
        @test pmax == pmin
        @test sp.power == pmax
        # (3) energy was actually retained and binned.
        @test sum(sp.bin_counts) > 0
        @test sum(sp.power) > 0
    end
end

@testset "Distributed oblique mode and weighted shell sum" begin
    set!(u, ((x, y) -> cos(3x - 2y), (x, y) -> sin(3x - 2y)))
    @test total_kinetic_energy(u) ≈ 2π^2
    radial = energy_spectrum(u)
    expected = zeros(length(radial.power))
    for (k, power) in energy_spectrum(u; radial_average=false)
        bin = searchsortedlast(radial.bin_edges, hypot(k...))
        1 <= bin <= length(expected) && (expected[bin] += power)
    end
    MPI.Allreduce!(expected, MPI.SUM, comm)
    for i in eachindex(expected)
        radial.bin_counts[i] == 0 && continue
        expected[i] *= 2π * radial.k[i] / radial.bin_counts[i]
    end
    @test argmax(radial.power) == searchsortedlast(radial.bin_edges, sqrt(13))
    @test radial.power ≈ expected
end

@testset "Distributed boundary RK4 advects an oblique mode" begin
    model = boundary_advection_diffusion_setup(Lx=2π, Ly=2π, Nx=N, Ny=N, mesh=(nprocs, 1),
        boundaries=[BoundarySpec("a", :z, 0.0)], velocity_source=PrescribedVelocity())
    try
        f = model.fields["a"]
        set!(f, (x,y) -> sin(x - 2y))
        set!(model.velocities["a"][1], 0.5)
        set!(model.velocities["a"][2], -0.25)
        bad_step!(model, 0.01; timestepper=:RK4)
        reference = ScalarField(f.domain, "reference")
        amplitude = evalpoly(-0.01im, (1.0, 1.0, 0.5, 1/6, 1/24))
        set!(reference, (x,y) -> imag(amplitude * cis(x - 2y)))
        @test get_local_data(grid_data!(f)) ≈ get_local_data(grid_data!(reference)) atol=2e-13
    finally
        close(model.dist)
    end
end

@testset "Boundary RK retry after one rank's source fails" begin
    model = boundary_advection_diffusion_setup(; Lx=2π, Ly=2π, Nx=N, Ny=N, mesh=(nprocs, 1),
        boundaries=[BoundarySpec("a", :z, 0.0)], velocity_source=PrescribedVelocity())
    try
        f = model.fields["a"]
        set!(f, 0)
        fail = Ref(true)
        bad_add_source!(model, "a", (state, name) ->
            fail[] && rank == 0 && state.time > 0 ? error("source failed on rank zero") : 1)
        @test_throws ErrorException bad_step!(model, 0.1)
        @test (model.time, model.iteration) == (0.0, 0)
        @test all(iszero, get_local_data(grid_data!(f)))
        fail[] = false
        bad_step!(model, 0.1)
        @test (model.time, model.iteration) == (0.1, 1)
        @test all(x -> isapprox(x, 0.1), get_local_data(grid_data!(f)))
    finally
        close(model.dist)
    end
end

MPI.Finalize()

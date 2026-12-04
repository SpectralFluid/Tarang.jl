# Multi-rank guard for the GLOBAL (dims=nothing) output reduction tasks
# (add_mean_task! / add_variance_task! / add_rms_task! / add_extrema_task!).
#
# Their `postprocess` closures run on the field's LOCAL slab, so under MPI a
# whole-domain reduction must combine across ranks (Allreduce). Previously they
# reduced the local slab only — e.g. for a field whose value is the global x-index
# gi∈1..16 split over 2 ranks, rank 0 wrote mean 4.5 and rank 1 wrote 12.5 instead
# of the true global 8.5. This test pins the MPI-aware global helpers against the
# analytic whole-domain statistics; every rank must agree on the global value.
#
# Launch (np ∈ {1,2,4}) via run_mpi_ci.jl. Registered in MPI_TEST_FILES.
using Test
using MPI
MPI.Init()
using Tarang
using PencilArrays

const comm = MPI.COMM_WORLD
const nprocs = MPI.Comm_size(comm)
const rank = MPI.Comm_rank(comm)

# Fill a (possibly distributed) grid array from a function of GLOBAL indices.
function mpired_fill!(field, f, N)
    ensure_layout!(field, :g)
    data = get_grid_data(field)
    if isa(data, PencilArrays.PencilArray)
        gv = PencilArrays.global_view(data)
        for I in CartesianIndices(gv); gv[I] = f(I[1], I[2]); end
    else
        for gj in 1:N, gi in 1:N; data[gi, gj] = f(gi, gj); end
    end
    return field
end

@testset "MPI global output reductions (np=$nprocs)" begin
    N = 16
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords)
    xb = RealFourier(coords["x"]; size=N, bounds=(0.0, 2π))
    yb = RealFourier(coords["y"]; size=N, bounds=(0.0, 2π))
    u = ScalarField(dist, "u", (xb, yb), Float64)
    mpired_fill!(u, (gi, gj) -> Float64(gi), N)        # value = gi (1..N), same for all y

    # The handler passes the LOCAL CPU slab to a task's postprocess.
    local_slab = Array(get_grid_data(u))

    # Analytic GLOBAL statistics over the N×N grid of values gi∈1..N (each repeated N times).
    μ   = (N + 1) / 2
    rms = sqrt((N + 1) * (2N + 1) / 6)
    var = N^2 / 12                                     # sample variance SS/(N²-1) = N²/12

    @test isapprox(Tarang._global_mean_val(local_slab, u), μ;   rtol=1e-12)
    @test isapprox(Tarang._global_rms_val(local_slab, u),  rms; rtol=1e-12)
    @test isapprox(Tarang._global_var_val(local_slab, u),  var; rtol=1e-12)
    @test Tarang._global_extremum_val(local_slab, u, MPI.MIN) == 1.0
    @test Tarang._global_extremum_val(local_slab, u, MPI.MAX) == Float64(N)

    fill!(grid_data!(u), rank + 1)
    root = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    h = NetCDFFileHandler(joinpath(root, "named"), dist, Dict("u" => u))
    add_mean_task!(h, "u"; name="mean")
    add_mean_task!(h, "u + u"; name="twice")
    add_rms_task!(h, "u"; name="rms")
    add_variance_task!(h, "u"; name="variance")
    add_extrema_task!(h, "u"; name="range")
    @test Tarang.process!(h)
    value(name) = only(Tarang.group_ncread(current_file(h), "vars", name))
    @test value("mean") ≈ (nprocs + 1) / 2
    @test value("twice") ≈ nprocs + 1
    @test value("rms") ≈ sqrt((nprocs+1) * (2nprocs+1) / 6)
    @test value("variance") ≈ (nprocs^2-1) / 12 * N^2 / (N^2-1)
    @test (value("range_min"), value("range_max")) == (1, nprocs)
    close(h)
    if nprocs > 1
        local_values = rank == 0 ? Float64[] : [Float64(rank)]
        @test Tarang._global_extremum_val(local_values, u, MPI.MIN) == 1
        @test Tarang._global_extremum_val(local_values, u, MPI.MAX) == nprocs - 1
    end
end

@testset "MPI partial output reductions (profile / dims=) (np=$nprocs)" begin
    # PARTIAL reductions (mean/var/rms over specific dims, add_profile_task!) must reduce
    # the whole field, including when the requested axis is distributed.
    N = 16
    coords = CartesianCoordinates("x", "y")
    dist = Distributor(coords)
    xb = RealFourier(coords["x"]; size=N, bounds=(0.0, 2π))
    yb = RealFourier(coords["y"]; size=N, bounds=(0.0, 2π))
    u = ScalarField(dist, "u", (xb, yb), Float64)
    mpired_fill!(u, (gi, gj) -> Float64(gi), N)        # value = gi (1..N), same for all y

    root = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    h = NetCDFFileHandler(joinpath(root, "pencil"), dist, Dict("u" => u))
    add_task!(h, u; name="raw")
    add_mean_task!(h, u; dims=:x, name="mean_x")
    add_profile_task!(h, u; dim=:x, name="profile_x")
    add_variance_task!(h, u; dims=(:x, :y), name="variance_xy")
    @test Tarang.process!(h)
    file = Tarang.current_file(h)
    @test vec(Tarang.group_ncread(file, "vars", "mean_x")) ≈ fill((N+1)/2, N)
    @test vec(Tarang.group_ncread(file, "vars", "profile_x")) ≈ collect(1.0:N)
    dim = Tarang.group_variable_metadata(file, "vars", "profile_x").dim_names[2]
    @test Tarang.group_ncread(file, "grids", dim) ≈ (0:N-1) .* (2π/N)
    @test Tarang.group_ncread(file, "vars", "variance_xy") ≈ [N^2/12]
    close(h)
end

if nprocs > 1
    @testset "MPI profile collective allocates only profile-sized buffers" begin
        n = 512
        domain = PeriodicDomain(n, n)
        u = ScalarField(domain, "u")
        slab = fill(Float64(rank), size(grid_data!(u)))
        root = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
        h = NetCDFFileHandler(joinpath(root, "allocation"), domain.dist, Dict("u" => u))
        add_profile_task!(h, u; dim=:y)
        profile = only(h.tasks)["postprocess"]
        @test length(profile(slab)) == n
        # Exclude compilation and file I/O. Even one full-grid Float64 array
        # exceeds this bound for a reduction returning just 512 numbers.
        @test (@allocated profile(slab)) < n^2 * sizeof(Float64) ÷ 2
    end
end

@testset "Transposable storage snapshots and profile output (np=$nprocs)" begin
    coords = CartesianCoordinates("x", "y", "z")
    mesh = nprocs == 4 ? (2, 2) : (nprocs, 1)
    dist = Distributor(coords; comm, mesh, dtype=Float64, use_pencil_arrays=false)
    sizes = (7, 5, 3)
    bases = (RealFourier(coords["x"]; size=sizes[1]), ChebyshevT(coords["y"]; size=sizes[2]),
             ChebyshevT(coords["z"]; size=sizes[3]))
    raw = ScalarField(dist, "u", bases)
    # Exercise the device field storage with host arrays on MPI-only workers.
    u = ScalarField(raw, Tarang.TransposableFieldStorage(CPU(), get_grid_data(raw), get_coeff_data(raw)))
    v = VectorField(dist, coords, "v", bases)
    t = TensorField(dist, coords, "t", bases)
    global_values = [Float64(i + 10j + 100k) for i in 1:sizes[1], j in 1:sizes[2], k in 1:sizes[3]]
    ranges = ntuple(d -> Tarang.local_indices(dist, d, sizes[d]), 3)
    slab = global_values[ranges...]
    grid_data!(u) .= slab
    for i in 1:3
        grid_data!(v[i]) .= i .* slab
        for j in 1:3
            grid_data!(t.components[i,j]) .= (10i + j) .* slab
        end
    end
    p = InitialValueProblem([u])
    add_equation!(p, "dt(u)=0")
    solver = InitialValueSolver(p, RK111())
    root = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    dict = DictionaryHandler()
    for field in (u, v, t)
        add_task!(dict, field; name=field.name)
    end
    Tarang.process!(dict, solver, 0.0, 0.0, 0)
    @test dict.fields["u"] == global_values
    @test dict.fields["v"] == stack([i .* global_values for i in 1:3]; dims=1)
    @test dict.fields["t"][2,3,:,:,:] == 23 .* global_values

    simple = Tarang.FileHandler(joinpath(root, "snapshot.nc"))
    add_task!(simple, u; name="u")
    cbases = Tuple(ComplexFourier(coords[name]; size=n) for (name,n) in zip(("x","y","z"), sizes))
    complex_field = ScalarField(dist, "uc", cbases, ComplexF64)
    grid_data!(complex_field) .= complex.(slab, -slab)
    add_task!(simple, complex_field; name="uc")
    Tarang.write_handler!(simple, solver, 0.0, 0.0, 0)
    if rank == 0
        path = joinpath(root, "snapshot_0.nc")
        @test Tarang.ncread(path, "u") == global_values
        parts = Tarang.ncread(path, "uc")
        @test parts[1,:,:,:] == global_values
        @test parts[2,:,:,:] == -global_values
    end

    h = NetCDFFileHandler(joinpath(root, "analysis"), dist, Dict("v" => v))
    add_profile_task!(h, "v"; dim=:y, name="profile")
    add_mean_task!(h, u; dims=:x, name="mean")
    add_variance_task!(h, u; dims=:x, name="variance")
    add_rms_task!(h, u; dims=:x, name="rms")
    coeff = ScalarField(dist, "coeff", bases)
    coeff.current_layout = :c
    spectrum = ComplexF64[i + 10j + k*im for i in 1:4, j in 1:5, k in 1:3]
    coeff_ranges = Tarang.coefficient_local_ranges(coeff.domain, coeff.dtype)
    get_coeff_data(coeff) .= spectrum[coeff_ranges...]
    add_mean_task!(h, coeff; layout=:c, dims=:x, name="coeff_mean")
    @test Tarang.process!(h)
    read_task(name) = dropdims(Tarang.group_ncread(Tarang.current_file(h), "vars", name); dims=1)
    mean_x = dropdims(sum(global_values; dims=1); dims=1) ./ sizes[1]
    mean_xz = vec(sum(mean_x; dims=2)) ./ sizes[3]
    @test read_task("profile") ≈ stack([i .* mean_xz for i in 1:3]; dims=1)
    @test read_task("mean") ≈ mean_x
    @test read_task("variance") ≈ fill(14 / 3, sizes[2:end])
    @test read_task("rms") ≈ sqrt.(dropdims(sum(abs2, global_values; dims=1); dims=1) ./ sizes[1])
    coeff_result = read_task("coeff_mean")
    @test complex.(coeff_result[1,:,:], coeff_result[2,:,:]) ≈ dropdims(sum(spectrum; dims=1); dims=1) ./ 4
    close(h)
end

@testset "MPI output slices use global positions (np=$nprocs)" begin
    coords = CartesianCoordinates("lon", "y")
    dist = Distributor(coords)
    n = 9
    bases = ntuple(i -> RealFourier(coords[("lon", "y")[i]]; size=n, bounds=(0.0, 2π)), 2)
    u = ScalarField(dist, "u", bases, Float64)
    mpired_fill!(u, (i, j) -> Float64(100i + j), n)
    v = ScalarField(dist, "v", bases, Float64)
    mpired_fill!(v, (i,j) -> sinpi(2*(i-1)/n) * (j+2), n)
    root = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    h = Tarang.add_file_handler(joinpath(root, "slices"), dist, Dict("u" => u, "v" => v))
    Tarang.add_slice_task!(h, u; dim=:lon, idx=n, name="row")
    Tarang.add_slice_task!(h, u; dim=2, idx=n, name="column")
    Tarang.add_slice_task!(h, u; slices=(lon=0.5, y=n), name="point")
    Tarang.add_slice_task!(h, "u"; dim=:y, idx=n, name="named_column")
    Tarang.add_slice_task!(h, "d(v,lon)"; dim=:y, idx=n, name="derivative")
    @test Tarang.process!(h)
    file = Tarang.current_file(h)
    @test vec(Tarang.group_ncread(file, "vars", "row")) == 100n .+ (1:n)
    @test vec(Tarang.group_ncread(file, "vars", "column")) == 100 .* (1:n) .+ n
    @test only(Tarang.group_ncread(file, "vars", "point")) == 500 + n
    @test vec(Tarang.group_ncread(file, "vars", "named_column")) == 100 .* (1:n) .+ n
    @test vec(Tarang.group_ncread(file, "vars", "derivative")) ≈ (n+2) .* cospi.(2 .* (0:n-1) ./ n)
    close(h)
end

MPI.Finalize()

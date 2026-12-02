"""
    Field NetCDF I/O

`save_field` / `load_field!`, plus the slab-geometry and collective-exit helpers
they share with `solver_checkpoint.jl`.

WHY THIS IS NOT UNDER `core/`. It was, as the second half of
`field/field_layout/field_layout_arithmetic_io.jl` — a file whose own name
admitted it held two concerns. That put `core` code in front of the NetCDF slab
layer (`netcdf_slab_io.jl`, `netcdf_merge.jl`), both of which load AFTER the
whole core stack. The calls worked only because Julia resolves them at run time,
not at include time, so the inverted dependency was invisible: nothing fails, and
`core` simply cannot be lifted into a module without dragging the output layer
with it.

The fix is placement, not indirection. This code reads and writes NetCDF; it
belongs in the layer that owns NetCDF. `test/test_layering.jl` pins the direction
so the next such file is caught when it is written rather than years later.

Both directions go through the slab layer in `netcdf_slab_io.jl`, so a field
written under one decomposition can be read under another. Grid space is
real-valued, so the round trip is lossless.
"""


"""Global shape, local shape, and 0-based local start of `field`'s grid data.

Pencils describe the actual local ownership, including transposed layouts.
Other storage uses the field scales and distributor decomposition."""
function _field_slab_geometry(field::ScalarField, grid=get_grid_data(field))
    if grid isa PencilArrays.PencilArray
        ranges = PencilArrays.range_local(grid, PencilArrays.LogicalOrder())
        return (collect(Int, PencilArrays.size_global(grid, PencilArrays.LogicalOrder())),
                Int[length(r) for r in ranges], Int[first(r) - 1 for r in ranges])
    end
    domain_info = get_operator_domain(field)
    global_shape = collect(Int, get_global_shape(:g, domain_info, field.scales))
    local_shape = collect(Int, get_local_shape(:g, domain_info, field.scales, field.dist.rank))
    local_start = collect(Int, get_local_start(:g, domain_info, field.scales, field.dist.rank))
    return global_shape, local_shape, local_start
end

"""Resolve a common MPI slab path relative to rank zero's working directory."""
function _shared_slab_path(dist, path)
    dist.size == 1 && return path
    requested = normpath(path)
    absolute = abspath(requested)
    root = MPI.bcast((; requested, absolute), 0, dist.comm)
    agrees = requested == root.requested || absolute == root.absolute
    MPI.Allreduce(agrees, MPI.LAND, dist.comm) ||
        error("All ranks must request the same slab path as rank zero ('$(root.requested)')")
    return root.absolute
end

"""Stage a complete serial file or MPI slab directory and publish it as one generation.

Each rank writes its staged file through `f(staged_file, target)`. The shared
lock covers reading an existing generation for additive writes as well as
publishing its replacement. A failed rank write discards the staging directory.
"""
function _with_staged_slabs(f, dist, stem)
    serial = dist.size == 1
    stem = _shared_slab_path(dist, stem)
    generation = _collectively(dist, "create slab generation identifier") do
        dist.rank == 0 ? randstring(RandomDevice(), 32) : ""
    end
    serial || (generation = MPI.bcast(generation, 0, dist.comm))
    filename = serial ? basename(stem) * ".nc" : string(basename(stem), "_p", dist.rank, ".nc")
    target = serial ? stem * ".nc" : joinpath(stem, filename)
    journal = stem * ".tarang-publish"
    stage = joinpath(journal, "writing")
    staged_file = joinpath(stage, filename)
    _with_checkpoint_lock(dist, stem) do
        scratch = nothing
        try
            _collectively(dist, "create slab staging directory") do
                dist.rank == 0 && mkpath(stage)
                if _needs_netcdf_alias(staged_file)
                    scratch = mktempdir(_netcdf_temp_parent())
                end
            end
            _collectively(dist, "write staged slab") do
                payload = isnothing(scratch) ? staged_file : joinpath(scratch, "slab.nc")
                f(payload, target)
                ncputatt(payload, "global", Dict(_SLAB_GENERATION_ATTRIBUTE => generation))
                isnothing(scratch) || _link_or_copy_slab(payload, staged_file)
            end
            _collectively(dist, "publish staged slabs") do
                dist.rank == 0 && _publish_checkpoint_locked!(serial ? staged_file : stage, stem, dist.size)
            end
        finally
            _collectively(dist, "complete slab publication") do
                try
                    dist.rank == 0 && _recover_checkpoint_publication!(stem)
                finally
                    isnothing(scratch) || rm(scratch; recursive=true, force=true)
                end
            end
        end
    end
    return target
end

"""Copy a host slab into `field`'s grid storage.

NetCDF reads into host memory, so a device-resident field needs one explicit
upload. That `copyto!` is deliberate one-shot I/O staging, not a silent CPU
fallback — file I/O cannot read into device memory at all."""
function _store_local_grid_data!(field::ScalarField, host::Array)
    grid = get_grid_data(field)
    target = _logical_local_grid(grid)
    if field.dist.size == 1 && field.current_layout !== :g && size(target) != size(host)
        # An inactive serial grid may have been released, or still be at the
        # previous scale. The complete incoming slab supplies its new contents.
        grid = similar(grid, size(host))
        copyto!(grid, host)
        set_grid_data!(field, grid)
    else
        _check_slab_grid_shape(target, host)
        copyto!(target, host)
    end
    field.current_layout = :g
    return field
end

function _check_slab_grid_shape(target, host)
    size(target) == size(host) || error(
        "load_field!: the checkpoint slab is $(size(host)) but the field's local " *
        "storage is $(size(target)).")
    return nothing
end

function _read_field_slab(field::ScalarField, src::SlabSource, filename::AbstractString,
                          dataset_name::String)
    global_shape, local_shape, local_start = _field_slab_geometry(field)
    haskey(src.global_shape, dataset_name) || error(
        "load_field!: no variable '$dataset_name' with slab metadata in '$filename'. " *
        "Variables found: $(sort(collect(keys(src.entries)))).")
    src.global_shape[dataset_name] == global_shape || error(
        "load_field!: '$dataset_name' was written with global shape " *
        "$(src.global_shape[dataset_name]) but this field is $global_shape.")

    host = Array{eltype(get_grid_data(field))}(undef, local_shape...)
    return read_local_slab!(host, src, dataset_name, local_start)
end

# Files copied during an additive save retain their old slab metadata. When
# the rank count changes, copying a subset cannot preserve a second dataset.
function _check_field_repartition(stem, nranks, dataset)
    displaced = String[]
    if isdir(stem) && !islink(stem)
        ranks = Int[]
        for name in readdir(stem)
            rank = _rank_slab_file(stem, name, basename(stem) * "_p")
            if rank !== nothing
                push!(ranks, rank)
            elseif nranks == 1
                error("save_field: '$stem' contains non-slab data")
            end
        end
        if nranks == 1 || sort!(ranks) != 0:(nranks - 1)
            append!(displaced, (joinpath(stem, "$(basename(stem))_p$r.nc") for r in ranks))
        end
    end
    serial = stem * ".nc"
    nranks > 1 && isfile(serial) && push!(displaced, serial)
    for file in displaced
        others = [v.name for v in netcdf_file_info(file).vars if v.name != dataset]
        isempty(others) || error("save_field: changing rank count would discard dataset(s) " *
            "$(join(others, ", ")) in '$file'. Use a separate output path for '$dataset'.")
    end
end

"""Save `field` to NetCDF, one file per rank under MPI. Returns the path written.

A new dataset is appended to a staged copy of the current file. An existing
dataset may be replaced when it is the only variable in that file. The previous
generation stays available if preparing any rank's staged slab fails. Changing
the rank count requires a separate path when the old files contain other datasets.
"""
function save_field(field::ScalarField, filename::String, dataset_name::String="field")
    stem = chopsuffix(filename, ".nc")
    ensure_layout!(field, :g)
    return _with_staged_slabs(field.dist, stem) do staged, target
        field.dist.rank == 0 && _check_field_repartition(stem, field.dist.size, dataset_name)
        islink(target) && error("save_field: refusing to replace symbolic link: $target")
        if isfile(target)
            existing = [v.name for v in netcdf_file_info(target).vars]
            if dataset_name ∉ existing
                cp(target, staged)
            elseif length(existing) > 1
                others = filter(!=(dataset_name), existing)
                error("save_field: '$dataset_name' already exists in '$target' together " *
                      "with other variable(s) $(join(others, ", ")); replacing this file would discard them.")
            end
        end
        global_shape, local_shape, local_start = _field_slab_geometry(field)
        data = _logical_local_grid(get_grid_data(field))
        size(data) == Tuple(local_shape) || error(
            "save_field: grid storage $(size(data)) disagrees with local slab shape $local_shape")
        write_local_slab(staged, dataset_name, data, local_start, global_shape)
    end
end

"""Load `field` from NetCDF written at any rank count.

For time-series output, load the latest committed record. Legacy files without
commit metadata use their last stored record.
"""
function load_field!(field::ScalarField, filename::String, dataset_name::String="field")
    host = _read_checkpoint_generation(field.dist, filename) do filename
        _read_field_slab(field, open_slab_source(filename), filename, dataset_name)
    end
    return _collectively(field.dist, "load_field!") do
        _store_local_grid_data!(field, host)
    end
end

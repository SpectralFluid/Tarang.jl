# ============================================================================
# Solver checkpoint / restart.
#
# Writes every evolved field in `solver.state` plus the simulation clock, using
# the slab layer, so a checkpoint written on N ranks can be read on M.
#
# Writes `solver.state`, NOT the problem-variable handles: those are separate
# objects and writing to them does not restore the integrator.
# ============================================================================

"""Number of startup steps when a multistep checkpoint has no compatible history."""
const _MULTISTEP_RESEED_STEPS = Dict(
    "CNAB2"              => 1,   # AB2 explicit extrapolation needs F^{n-1}
    "MCNAB2"             => 1,   # theta-method + AB2 explicit: same F^{n-1}
    "CNLF2"              => 1,   # leapfrog: needs X^{n-1}
    "SBDF2"              => 1,
    "SBDF3"              => 2,
    "SBDF4"              => 3,
    "ETD_CNAB2"          => 1,   # AB2 coefficients under an exponential integrator
    "ETD_SBDF2"          => 1,   # BDF2 coefficients under an exponential integrator
    "DiagonalIMEX_SBDF2" => 1,   # its own docstring: "Multi-step method"
)

"""Schemes that can take their next step from the accepted solution and clock."""
const _ONE_STEP_SCHEMES = Set([
    "RK111", "RK222", "RK443", "RKSMR", "RKGFY",
    "ETD_RK222", "DiagonalIMEX_RK222", "DiagonalIMEX_RK443",
    "CNAB1", "SBDF1",
])

function _warn_multistep_restart(solver::InitialValueSolver, reason)
    scheme = string(nameof(typeof(solver.timestepper)))
    steps = get(_MULTISTEP_RESEED_STEPS, scheme, 0)
    steps == 0 && return nothing
    @warn "$scheme restart re-seeds its multistep history because $reason. The next $steps step(s) use startup formulas."
    return nothing
end

# The lock is separate from the recovery directory. OS ownership ends when the
# process exits, including a batch-job kill. Only rank zero participates in it.
@static if Sys.iswindows()
    function _acquire_checkpoint_lock(path; for_read=false)
        while true
            # OPEN_ALWAYS, exclusive sharing, FILE_FLAG_DELETE_ON_CLOSE.
            handle = ccall(:CreateFileW, stdcall, Ptr{Cvoid},
                (Cwstring, UInt32, UInt32, Ptr{Cvoid}, UInt32, UInt32, Ptr{Cvoid}),
                abspath(path), 0xc0010000, 0, C_NULL, 4, 0x04000080, C_NULL)
            handle != Ptr{Cvoid}(typemax(UInt)) && return handle
            code = Base.Libc.GetLastError()
            for_read && code in (5, 19) && return nothing # access denied or write-protected media
            code in (32, 33) || Base.windowserror("checkpoint lock", code)
            sleep(0.02)
        end
    end
    _release_checkpoint_lock(handle, path) = ccall(:CloseHandle, stdcall, Cint, (Ptr{Cvoid},), handle)
else
    function _acquire_checkpoint_lock(path; for_read=false)
        while true
            file = try
                Base.Filesystem.open(path, Base.JL_O_CREAT | Base.JL_O_RDWR, 0o666)
            catch err
                if for_read && err isa Base.IOError && err.code in (Base.UV_EACCES, Base.UV_EROFS, Base.UV_EPERM)
                    return nothing
                end
                rethrow()
            end
            acquired = false
            try
                # LOCK_EX | LOCK_NB. Yield between attempts so another Julia
                # task in this process can finish its own publication.
                if ccall(:flock, Cint, (Cint, Cint), fd(file), 6) == 0
                    # A waiter may have opened the inode a previous owner just
                    # unlinked. Only the current directory entry grants ownership.
                    acquired = Base.samefile(stat(file), stat(path))
                    acquired && return file
                else
                    err = Base.Libc.errno()
                    err in (Base.Libc.EAGAIN, Base.Libc.EINTR) || Base.systemerror("checkpoint flock", err)
                end
            finally
                acquired || close(file)
            end
            sleep(0.02)
        end
    end

    function _release_checkpoint_lock(file, path)
        try
            rm(path)
        finally
            close(file)
        end
    end
end

function _with_checkpoint_lock(f, dist, stem; for_read=false)
    path = stem * ".tarang-lock"
    lock = _collectively(dist, "acquire slab publication lock") do
        dist.rank == 0 || return nothing
        for_read || mkpath(dirname(abspath(stem)))
        _acquire_checkpoint_lock(path; for_read)
    end
    try
        _collectively(dist, "recover interrupted slab publication") do
            !for_read && dist.rank == 0 && _recover_checkpoint_publication!(stem)
        end
        return f()
    finally
        _collectively(dist, "release slab publication lock") do
            lock === nothing || _release_checkpoint_lock(lock, path)
        end
    end
end

# Restore the last complete generation if a previous publisher died between
# renames. Recovery only touches reserved entries in our journal.
function _recover_checkpoint_publication!(stem)
    journal = stem * ".tarang-publish"
    ispath(journal) || return
    isdir(journal) && !islink(journal) || error("Invalid checkpoint recovery directory '$journal'")
    all(name -> name in ("previous", "previous.nc", "next", "writing"), readdir(journal)) ||
        error("Unrecognized files in checkpoint recovery directory '$journal'")
    previous = joinpath(journal, "previous")
    previous_file = previous * ".nc"
    # The staged path disappears exactly when publication commits. Legacy
    # journals contain only the previous generation during a replacement.
    if ispath(joinpath(journal, "next")) || (!isdir(stem) && !isfile(stem * ".nc"))
        isdir(previous) && _rename_output_path(previous, stem)
        isfile(previous_file) && _rename_output_path(previous_file, stem * ".nc")
    end
    rm(journal; recursive=true)
end

function _publish_checkpoint_locked!(staged, stem, nranks)
    serial = string(stem, ".nc")
    journal = string(stem, ".tarang-publish")
    olddir = joinpath(journal, "previous")
    oldfile = joinpath(journal, "previous.nc")
    next = joinpath(journal, "next")
    _rename_output_path(staged, next)
    islink(stem) && error("save_state: refusing to replace symbolic link: $stem")
    if isdir(stem)
        prefix = string(basename(stem), "_p")
        for name in readdir(stem)
            if _rank_slab_file(stem, name, prefix) === nothing
                nranks > 1 || error("save_state: '$stem' contains non-checkpoint data")
                dst = joinpath(next, name)
                (ispath(dst) || islink(dst)) && error("save_state: existing entry '$name' conflicts with a staged slab")
                # Leave the published copy intact until the new generation
                # is visible. This also preserves unrelated data after a kill.
                cp(joinpath(stem, name), dst; follow_symlinks=false)
            end
        end
        _rename_output_path(stem, olddir)
    end
    if nranks > 1 && isfile(serial)
        _rename_output_path(serial, oldfile)
    end
    target = nranks == 1 ? serial : stem
    ispath(target) && !(nranks == 1 && isfile(target)) &&
        error("save_state: cannot replace '$target' with a checkpoint")
    _rename_output_path(next, target)
    return nothing
end

"""
    save_state(solver, path) -> String

Write `solver.state` and the simulation clock to NetCDF. Serial runs produce
`<path>.nc`; under MPI each rank writes `<path>/<name>_p<rank>.nc` with no gather.

Registered stochastic forcings also store their RNG, cached realization, and
cache clock. These host-only payloads support CPU/GPU and rank-count changes,
but require the same Julia major/minor version for RNG deserialization.
Previous-solution work-diagnostic scratch is not checkpointed.

Registered exponential and Butterworth filters store their mean, auxiliary
state where applicable, and previous time levels as grid slabs.

Zero-dimensional tau variables are skipped: they carry no spatial data and are
re-solved from the state on the next step.

Every rank writes into a temporary generation on the target filesystem. Rank
zero publishes the generation after all writes and clock attributes succeed.
"""
function save_state(solver::InitialValueSolver, path::AbstractString)
    lock(solver.checkpoint_workspace.lock) do
        _sync_ivp_geometry!(solver)
        _save_state_locked(solver, path)
    end
end

function _checkpoint_output_field!(ws, field)
    field.current_layout === :g && return field
    work = ws.field
    if work === nothing || typeof(work) !== typeof(field) ||
       work.transform_bundle !== field.transform_bundle || work.scales != field.scales ||
       work.fft_mode !== field.fft_mode || size(get_coeff_data(work)) != size(get_coeff_data(field))
        work = ws.field = copy(field)
    else
        copyto!(get_coeff_data(work), get_coeff_data(field))
        work.current_layout = :c
    end
    return work
end

_download_checkpoint!(ws, dest, src) = copyto!(dest, src)
_upload_checkpoint!(ws, dest, src) = copyto!(dest, src)

function _checkpoint_host_slab!(ws, data)
    data isa Array && return data
    key = (eltype(data), ndims(data))
    host = get(ws.host, key, nothing)
    if host === nothing || size(host) != size(data)
        host = ws.host[key] = Array{eltype(data)}(undef, size(data))
    end
    return _download_checkpoint!(ws, host, data)
end

function _save_state_locked(solver, path)
    isempty(solver.state) && error("save_state: solver.state is empty; nothing to write.")
    dist = solver.state[1].dist
    forcing_payload = _collectively(dist, "save_state stochastic forcing") do
        _stochastic_checkpoint_payload(solver)
    end
    geometry = _collectively(dist, "prepare timestepper history geometry") do
        _history_local_geometry(solver)
    end
    history_payload = _collectively(dist, "save_state timestepper history") do
        _timestepper_checkpoint_payload(solver, geometry)
    end
    stem = endswith(path, ".nc") ? chop(path; tail=3) : String(path)

    return _with_staged_slabs(dist, stem) do staged_file, _
        for field in solver.state
            isempty(field.bases) && continue
            # An inverse transform can be collective. Agree on each preparation
            # and disk write before any rank enters the next field's transform.
            work = _collectively(dist, "prepare checkpoint field") do
                _checkpoint_output_field!(solver.checkpoint_workspace, field)
            end
            _collectively(dist, "write checkpoint field") do
                ensure_layout!(work, :g)
                global_shape, local_shape, local_start = _field_slab_geometry(work)
                data = _logical_local_grid(get_grid_data(work))
                size(data) == Tuple(local_shape) || error("Checkpoint grid and slab dimensions differ for $(field.name)")
                host = _checkpoint_host_slab!(solver.checkpoint_workspace, data)
                write_local_slab(staged_file, field.name, host, local_start, global_shape)
            end
        end
        _write_timestepper_checkpoint!(staged_file, history_payload)
        _write_stochastic_checkpoint!(staged_file, forcing_payload)
        _write_filter_checkpoint!(staged_file, solver)
        ncputatt(staged_file, "global", Dict("sim_time" => Float64(solver.sim_time),
                 "iteration" => Int(solver.iteration), "dt" => Float64(solver.dt)))
    end
end

function _write_checkpoint!(solver::InitialValueSolver, writer::Checkpointer)
    path = writer.overwrite ? _checkpoint_series_stem(writer.path) * ".nc" :
                             _checkpoint_generation_path(writer.path, solver.iteration)
    return save_state(solver, path)
end

"""Clock attributes every checkpoint must carry."""
const _CHECKPOINT_CLOCK_ATTRS = ("sim_time", "iteration", "dt")

"""Validate completion and a common simulation clock in every checkpoint slab."""
function _checkpoint_clock(src::SlabSource, path::AbstractString)
    reference = nothing
    generation = nothing
    for file in src.files
        attrs = netcdf_file_info(file).gatts
        tag = get(attrs, _SLAB_GENERATION_ATTRIBUTE, nothing)
        if reference === nothing
            generation = tag
        elseif tag != generation
            error("load_state!: checkpoint '$path' contains slabs from different generations")
        end
        missing_attrs = filter(k -> !haskey(attrs, k), _CHECKPOINT_CLOCK_ATTRS)
        isempty(missing_attrs) || error(
            "load_state!: '$path' is missing the required clock attribute(s) " *
            "$(join(missing_attrs, ", ")) in '$file'. The checkpoint is incomplete " *
            "(save_state writes clock attributes last in every slab) or is " *
            "save_field output. No state has been restored.")
        clock = (sim_time=Float64(attrs["sim_time"]),
                 iteration=Int(attrs["iteration"]), dt=Float64(attrs["dt"]))
        if clock.iteration < 0 || !isfinite(clock.sim_time) ||
           !isfinite(clock.dt) || clock.dt <= 0
            error("load_state!: invalid clock in '$file': $clock. " *
                  "Expected a nonnegative iteration, finite simulation time, and positive finite dt.")
        end
        if reference === nothing
            reference = clock
        elseif clock != reference
            error("load_state!: inconsistent checkpoint clock attributes in '$path': " *
                  "'$file' has $clock, but '$(first(src.files))' has $reference. " *
                  "The slabs belong to different simulation states; no state has been restored.")
        end
    end
    return reference
end

function _stage_checkpoint_grid(ws, field::ScalarField, src::SlabSource, path::AbstractString)
    host = _read_field_slab(field, src, path, field.name)
    grid = get_grid_data(field)
    distributed = field.dist.size > 1
    if distributed || field.current_layout === :g
        _check_slab_grid_shape(_logical_local_grid(grid), host)
    end
    grid isa Array && return host::typeof(grid)

    # Preserve the PencilArray endpoint or device backend without changing the
    # field's active buffer. Serial fields may have released the inactive grid.
    staged = (distributed ? similar(grid) : similar(grid, size(host)))::typeof(grid)
    target = _logical_local_grid(staged)
    _upload_checkpoint!(ws, target, host)
    synchronize_device!(field.dist.architecture)
    return staged
end

"""
    load_state!(solver, path) -> solver

Restore `solver.state` and the simulation clock from a checkpoint written at any
rank count. New multistep checkpoints restore accepted time levels and step
sizes when the scheme, field configuration, execution path and decomposition
match. The comparison includes registered deterministic sources and numerical
callback captures. Set model constants through explicit parameters since
callbacks can also read globals that the solver cannot inspect. Checkpoints
without a matching source signature reseed from the loaded fields.

Registered stochastic forcing must match the saved configuration. A legacy
checkpoint without forcing state cannot reproduce a stochastic trajectory and
is rejected for a stochastically forced solver before any fields are restored.

Every slab must carry all three clock attributes with identical values. The
clock, forcing state, and every field slab are validated and staged on all ranks
before the live solver state changes.
"""
function load_state!(solver::InitialValueSolver, path::AbstractString)
    return _load_checkpoint_state!(solver, path, nothing)
end

# A publication tags all slabs with one new generation identifier. For older
# checkpoints, keep the first slab open so its inode cannot be recycled while
# we read. Tarang publishes the entire slab directory in one rename.
function _pin_checkpoint(path)
    file = nothing
    try
        paths = _slab_files(path)
        isempty(paths) && return nothing
        generation = _with_netcdf_read_path(first(paths)) do path
            NetCDF.open(path) do nc
                get(nc.gatts, _SLAB_GENERATION_ATTRIBUTE, nothing)
            end
        end
        generation === nothing || return (; file=nothing, identity=(length(paths), generation))
        file = open(first(paths), "r")
        info = stat(file)
        return (; file, identity=(length(paths), info.inode, info.size, info.mtime))
    catch err
        file === nothing || close(file)
        err isa Union{Base.IOError, SystemError, NetCDF.NetCDFError} || rethrow()
        return nothing  # the directory may be between publication renames
    end
end

function _try_read_checkpoint_generation(f, dist, path)
    pin = _collectively(dist, "pin checkpoint generation") do
        _pin_checkpoint(path)
    end
    try
        identity = pin === nothing ? nothing : pin.identity
        reference = dist.size == 1 ? identity : MPI.bcast(identity, 0, dist.comm)
        staged = nothing
        failure = nothing
        try
            staged = _collectively(dist, "load_state! staging") do
                f(path)
            end
        catch err
            failure = err
        end
        stable = _collectively(dist, "verify checkpoint generation") do
            current = _pin_checkpoint(path)
            if current === nothing
                return identity === nothing && reference === nothing && failure !== nothing
            end
            try
                return identity == reference == current.identity
            finally
                current.file === nothing || close(current.file)
            end
        end
        dist.size > 1 && (stable = MPI.Allreduce(stable, MPI.LAND, dist.comm))
        if stable
            failure === nothing || throw(failure)
            return Some(staged)
        end
    finally
        pin === nothing || pin.file === nothing || close(pin.file)
    end

    return nothing
end

function _read_checkpoint_generation(f, dist, path)
    # Relative paths always refer to the root rank's working directory.
    path = _shared_slab_path(dist, path)
    result = _try_read_checkpoint_generation(f, dist, path)
    result === nothing || return something(result)

    # An overlapping publisher invalidated the staged data. Take its lock if
    # possible. On read-only mounts, retry with the same generation checks.
    stem = chopsuffix(path, ".nc")
    return _with_checkpoint_lock(dist, stem; for_read=true) do
        for _ in 1:3
            result = _try_read_checkpoint_generation(f, dist, path)
            result === nothing || return something(result)
            sleep(0.02)
        end
        error("Cannot read one consistent checkpoint generation on all ranks at '$path'")
    end
end

function _load_checkpoint_state!(solver::InitialValueSolver, path::AbstractString, expected_iteration)
    lock(solver.checkpoint_workspace.lock) do
        _sync_ivp_geometry!(solver)
        _load_checkpoint_state_locked!(solver, path, expected_iteration)
    end
end

function _load_checkpoint_state_locked!(solver, path, expected_iteration)
    isempty(solver.state) && error("load_state!: solver.state is empty; nothing to restore.")
    dist = solver.state[1].dist
    # Fingerprinting a distributed parameter may transform a field. Complete
    # that phase before any rank can leave the disk-read path with an error.
    geometry = _collectively(dist, "prepare timestepper restart geometry") do
        _history_local_geometry(solver)
    end

    clock, forcing_state, filters, staged, unused, history, reseed_reason = _read_checkpoint_generation(dist, path) do path
        src = open_slab_source(path)
        clock = _checkpoint_clock(src, path)
        if expected_iteration !== nothing && clock.iteration != expected_iteration
            error("restart!: checkpoint '$path' contains iteration $(clock.iteration), " *
                  "but the selected generation is iteration $expected_iteration.")
        end
        forcing_state = _prepare_stochastic_restart(solver, src)
        filters = _prepare_filter_restart(solver, src)
        staged = [(field, _stage_checkpoint_grid(solver.checkpoint_workspace, field, src, path))
                  for field in solver.state if !isempty(field.bases)]
        restored = Set(field.name for (field, _) in staged)
        union!(restored, filters.variables)
        unused = sort([v for v in keys(src.entries) if !(v in restored)])
        history, reason = _prepare_timestepper_restart(solver, src, clock, geometry)
        return (clock, forcing_state, filters, staged, unused, history, reason)
    end

    if dist.size > 1 && haskey(_MULTISTEP_RESEED_STEPS, string(nameof(typeof(solver.timestepper))))
        # A reordered communicator may preserve ownership on only some ranks.
        # All ranks must either restore their full history or enter startup.
        if MPI.Allreduce(!isnothing(reseed_reason), MPI.LOR, dist.comm)
            history = nothing
            isnothing(reseed_reason) && (reseed_reason = "another rank has incompatible timestepper history")
        end
    end
    _collectively(dist, "load_state! forcing and temporal filters") do
        _restore_stochastic_restart!(forcing_state)
        _restore_filter_restart!(filters, solver)
    end
    # Install staged grids through the shared storage so problem variable handles
    # continue to alias solver state. This phase performs no file or device I/O.
    for (field, grid) in staged
        set_grid_data!(field, grid)
        field.current_layout = :g
    end
    solver.sim_time = clock.sim_time
    solver.iteration = clock.iteration
    solver.dt = clock.dt

    # The public setter may have attached an operator to the target's old
    # timestepper cache. Its lifetime extends across a restart.
    operator = _get_spectral_linear_operator(solver)
    operator === nothing || (solver.problem.parameters["spectral_linear_operator"] = operator)
    solver.timestepper_state = history
    if history !== nothing
        # Keep retained handles bound to the newly accepted level.
        for (field, accepted) in zip(solver.state, last(history.history))
            set_grid_data!(field, get_grid_data(accepted))
            set_coeff_data!(field, get_coeff_data(accepted))
            field.current_layout = accepted.current_layout
            field.scales = accepted.scales
        end
        _sync_solver_from_timestepper!(solver)
    end
    isempty(unused) || @info "load_state!: '$path' also holds variable(s) " *
        "$(join(unused, ", ")) with no matching field in solver.state; they were " *
        "not loaded."
    reseed_reason === nothing || _warn_multistep_restart(solver, reseed_reason)
    return solver
end

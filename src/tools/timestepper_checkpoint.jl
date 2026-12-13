# Accepted numerical history only. Device arrays, scratch storage, transform
# plans and factorizations are rebuilt by the destination solver. The byte
# record contains bounded primitive arrays, never serialized Julia objects.
const _HISTORY_VAR = "__tarang_timestepper_history"
const _HISTORY_TYPES = (Float16, Float32, Float64, ComplexF16, ComplexF32, ComplexF64)
const _HISTORY_COUNTERS = (:iteration, :cnab1_iteration, :cnab2_iteration, :sbdf1_iteration,
    :sbdf2_iteration, :sbdf3_iteration, :sbdf4_iteration, :ddi_sbdf2_iteration, :dd_imex_iter)
const _HISTORY_VECTORS = (:MX_history, :LX_history, :F_history)
const _HISTORY_FIELDS = (:explicit_field_ms_X, :explicit_field_ms_F, :ddi_sbdf2_F_history, :dd_imex_Fhist)
const _HISTORY_DERIVATIVES = (:dd_etd_previous_N, :etd_field_previous_F)
const _HISTORY_RINGS = (:sp_multistep_MX_rings, :sp_multistep_LX_rings, :sp_multistep_F_rings)
# Order is part of version 1 of the file format.
const _HISTORY_KEYS = (_HISTORY_COUNTERS..., _HISTORY_VECTORS..., :etd_previous_N,
                       _HISTORY_FIELDS..., _HISTORY_DERIVATIVES..., _HISTORY_RINGS...)

function _history_context(solver)
    dist, plan = first(solver.state).dist, solver.execution_plan
    fields = map(solver.state) do field
        bases = map(field.bases) do b
            (nameof(typeof(b)), b.meta.element_label, b.meta.size, b.meta.bounds, b.meta.dealias,
             b isa JacobiBasis ? (b.a, b.b, b.a0, b.b0) : ())
        end
        (field.name, field.dtype, field.fft_mode, bases)
    end
    problem = solver.problem
    # add_parameters! records substitutions in the equation namespace.
    # set_parameter! records them in the problem parameter dictionary.
    scalar_values(values) = sort!([(name, typeof(value), value) for (name, value) in values
                                  if name != "t" && value isa Union{Number,String,Symbol}]; by=first)
    parameters = (scalar_values(problem.namespace), scalar_values(problem.parameters))
    op = _get_spectral_linear_operator(solver)
    diagonal = if op === nothing
        nothing
    else
        coefficients = _checkpoint_host_slab!(solver.checkpoint_workspace, op.coefficients)
        (op.operator_type, op.ν, op.order, size(coefficients), eltype(coefficients),
         Base._crc32c(IOBuffer(reinterpret(UInt8, vec(coefficients)))))
    end
    # NetCDF.jl reads NC_CHAR attributes through ASCIIChar. Preserve UTF-8
    # equation strings (e.g. a tau lift) in this ASCII text attribute.
    context = repr((nameof(typeof(solver.timestepper)), dist.size, dist.mesh,
                 typeof(dist.architecture), dist.use_pencil_arrays, plan.spectral_structure,
                 plan.assembled_global_matrices, plan.assembled_subproblems, diagonal,
                 Base.ENDIAN_BOM, fields, problem.equations, problem.boundary_conditions, parameters))
    return bytes2hex(codeunits(context))
end

# The global mesh alone does not describe rank reordering or the order of
# Fourier groups inside a coupled solve. Compare the rank-local ownership too.
function _history_local_geometry(solver)
    haskey(_MULTISTEP_RESEED_STEPS, string(nameof(typeof(solver.timestepper)))) || return nothing
    io = IOBuffer()
    for f in solver.state
        isempty(f.bases) && continue
        print(io, _field_slab_geometry(f), '\n')
        for data in (get_grid_data(f), get_coeff_data(f))
            data isa PencilArrays.PencilArray || continue
            print(io, PencilArrays.range_local(data), Tuple(PencilArrays.permutation(data)), '\n')
        end
    end
    subs = _timestepper_subproblems(solver)
    if subs !== nothing
        for sp in subs
            print(io, sp.group, isnothing(sp.M_min) ? nothing : size(sp.M_min), '\n')
        end
    end
    # These bytes are rank-local. An older checkpoint without a fingerprint
    # can still restore fields, but cannot establish that its tendencies match.
    problem = solver.problem
    evolving = Base.IdSet{Any}()
    for var in problem.variables
        union!(evolving, scalar_components(var))
    end
    verifiable = true
    for (source, params) in ((:namespace, problem.namespace), (:parameters, problem.parameters))
        for name in sort!(collect(keys(params)))
            name == "t" && continue
            source === :parameters && name in ("L_matrix", "M_matrix", "F_vector", "subproblems") && continue
            if source === :namespace && params[name] isa Function
                # The namespace also contains Tarang's parser registry.
                params[name] === get(OPERATOR_ALIASES, name, nothing) && continue
                params[name] === get(OPERATOR_PARSEABLES, name, nothing) && continue
            end
            known = _history_parameter!(io, (source, name), params[name], evolving, solver.checkpoint_workspace)
            params[name] isa Function && (verifiable &= known)
        end
    end
    # Deterministic sources use the forcing registry but have no RNG checkpoint.
    # Include the target and model inputs, excluding mutable stage scratch.
    # Fingerprint the empty set too. Older files cannot distinguish removal
    # of a source from a run that never had one.
    println(io, :deterministic_forcings)
    for index in sort!(collect(keys(problem.stochastic_forcings)))
        forcing = problem.stochastic_forcings[index]
        forcing isa DeterministicForcing || continue
        path = (:deterministic, index, forcing.field_size, eltype(forcing.cached_forcing))
        verifiable &= _history_parameter!(io, path, forcing.forcing_function, evolving, solver.checkpoint_workspace)
        for name in sort!(collect(keys(forcing.parameters)))
            verifiable &= _history_parameter!(io, (path, :parameter, name), forcing.parameters[name],
                                              evolving, solver.checkpoint_workspace)
        end
    end
    return verifiable ? string(Base._crc32c(take!(io))) : "unverified"
end

# Return whether the input is covered by the signature. Unknown callback
# captures must never silently compare equal to an earlier model.
function _history_parameter!(io, path, value, evolving, workspace)
    known = true
    if value isa Union{ScalarField,VectorField,TensorField}
        for (component, field) in enumerate(scalar_components(value))
            if field in evolving
                # Its current values are checkpoint state. A reference inside
                # an expression still distinguishes which unknown it reads.
                length(path) > 2 && println(io, (path, :state, field.name))
                continue
            end
            # Canonical coefficients compare a freshly initialized grid with
            # the same parameter left in spectral space by a solve.
            data = if isempty(field.bases)
                get_grid_data(field)
            elseif field.current_layout === :c
                get_coeff_data(field)
            else
                coeff_data!(copy(field))
            end
            print(io, (path, component, field.dtype, field.fft_mode, field.scales,
                       map(_output_basis_signature, field.bases)))
            _history_parameter_checksum!(io, get_local_data(data), workspace)
        end
    elseif value isa ArrayOperator
        return _history_parameter!(io, path, value.value, evolving, workspace)
    elseif value isa AbstractArray{<:Number} && isbitstype(eltype(value))
        print(io, path)
        _history_parameter_checksum!(io, get_local_data(value), workspace)
    elseif value isa Operator
        kind = nameof(typeof(value))
        println(io, (path, kind))
        for name in fieldnames(typeof(value))
            known &= _history_parameter!(io, (path, kind, name), getfield(value, name), evolving, workspace)
        end
    elseif value isa Union{Future,Tuple}
        children = value isa Future ? future_args(value) : value
        println(io, (path, nameof(typeof(value)), length(children)))
        for (i, child) in enumerate(children)
            known &= _history_parameter!(io, (path, :arg, i), child, evolving, workspace)
        end
    elseif value isa Union{Function,NamedTuple}
        # Top-level callback parameters have a two-element path too.
        println(io, (path, typeof(value)))
        for name in fieldnames(typeof(value))
            known &= _history_parameter!(io, (path, :capture, name), getfield(value, name), evolving, workspace)
        end
    elseif length(path) > 2
        if value isa Union{Number,Symbol,AbstractString,Nothing}
            println(io, (path, typeof(value), value))
        elseif value isa Basis
            println(io, (path, _output_basis_signature(value)))
        elseif value isa Coordinate
            println(io, (path, :coordinate, value.name))
        elseif value isa CoordinateSystem
            println(io, (path, nameof(typeof(value)), map(c -> c.name, value.coords)))
        elseif value isa Base.RefValue{<:Number} && isassigned(value)
            println(io, (path, typeof(value), value[]))
        elseif value isa Core.Box && isdefined(value, :contents) && value.contents isa Number
            println(io, (path, typeof(value.contents), value.contents))
        else
            known = false
        end
    end
    return known
end

function _history_parameter_checksum!(io, data, workspace)
    host = _checkpoint_host_slab!(workspace, data)
    crc = Base._crc32c(IOBuffer(reinterpret(UInt8, vec(host))))
    println(io, (size(host), eltype(host), crc))
end

function _history_write_array(io, data, ws)
    host = _checkpoint_host_slab!(ws, data)
    index = findfirst(==(eltype(host)), _HISTORY_TYPES)
    isnothing(index) && error("Unsupported timestepper history element type $(eltype(host))")
    write(io, UInt8(index), UInt8(ndims(host)))
    foreach(n -> write(io, Int64(n)), size(host))
    write(io, host)
end

function _history_read_array(io)
    index, dimensions = read(io, UInt8), read(io, UInt8)
    1 <= index <= length(_HISTORY_TYPES) && dimensions <= 16 || error("Invalid history array header")
    T = _HISTORY_TYPES[index]
    shape = ntuple(_ -> Int(read(io, Int64)), Int(dimensions))
    all(>=(0), shape) || error("Invalid history array dimensions")
    count = foldl(Base.checked_mul, shape; init=1)
    count <= div(bytesavailable(io), sizeof(T)) || error("Truncated history array")
    return read!(io, Array{T}(undef, shape))
end

function _history_write_fields(io, fields, ws)
    for f in fields
        write(io, UInt32(ncodeunits(f.name)))
        write(io, f.name)
        grid = f.current_layout === :g
        write(io, UInt8(grid))
        scales = f.scales
        write(io, isnothing(scales) ? typemax(UInt8) : UInt8(length(scales)))
        isnothing(scales) || foreach(s -> write(io, Float64(s)), scales)
        _history_write_array(io, get_local_data(grid ? get_grid_data(f) : get_coeff_data(f)), ws)
    end
end

function _history_read_fields(io, template, ws)
    fields = _empty_workspace_fields(template)
    sizehint!(fields, length(template))
    for f in template
        bytes = Int(read(io, UInt32))
        bytes <= bytesavailable(io) || error("Truncated history field name")
        name = String(read(io, bytes))
        tag = read(io, UInt8)
        tag <= 1 || error("Invalid history field layout")
        layout = tag == 1 ? :g : :c
        nscales = read(io, UInt8)
        # Boundary tau fields can carry only tangential bases but inherit the
        # full distributor's scale tuple. Also accept per-basis scale records.
        nscales == typemax(UInt8) || nscales == length(f.bases) ||
            (f.scales !== nothing && nscales == length(f.scales)) ||
            error("Invalid history field scales")
        scales = nscales == typemax(UInt8) ? nothing : ntuple(_ -> read(io, Float64), Int(nscales))
        isnothing(scales) || all(s -> isfinite(s) && s > 0, scales) || error("Invalid history field scales")
        data = _history_read_array(io)
        buffer = layout === :g ? get_grid_data(f) : get_coeff_data(f)
        local_data = get_local_data(buffer)
        eltype(data) == eltype(local_data) || error("History element type differs for $(f.name)")
        if size(local_data) != size(data)
            if isempty(f.bases)
                length(data) <= 1 || error("Invalid scalar history for $(f.name)")
            elseif f.dist.size == 1
                shape = get_local_shape(layout, get_operator_domain(f), scales, f.dist.rank)
                size(data) == Tuple(shape) || error("Invalid history shape for $(f.name)")
            else
                error("History pencil shape differs for $(f.name)")
            end
        end
        active = if buffer isa Array
            data
        else
            staged = size(local_data) == size(data) ? similar(buffer) : similar(buffer, size(data))
            _upload_checkpoint!(ws, get_local_data(staged), data)
            staged
        end
        other = layout === :g ? get_coeff_data(f) : get_grid_data(f)
        inactive = other isa PencilArrays.PencilArray ? similar(other) :
            _copy_inactive_buffer(f, other, layout === :g ? :c : :g)
        g, c = layout === :g ? (active, inactive) : (inactive, active)
        decoded = ScalarField(f, typeof(f.storage)(f.buffers.architecture, g, c, layout))
        decoded.name = name
        decoded.scales = scales
        push!(fields, decoded)
    end
    return fields
end

function _history_write_cache(io, key, value, ws)
    if key in _HISTORY_COUNTERS
        write(io, Int64(value))
    elseif key === :etd_previous_N
        _history_write_array(io, value, ws)
    elseif key in _HISTORY_DERIVATIVES
        _history_write_fields(io, value, ws)
    elseif key in _HISTORY_RINGS
        write(io, Int64(length(value)))
        for ring in value
            write(io, UInt8(ring.capacity), UInt8(ring.count))
            for age in ring.count:-1:1
                _history_write_array(io, ring_get(ring, age), ws)
            end
        end
    else
        write(io, UInt8(length(value)))
        writer = key in _HISTORY_VECTORS ? _history_write_array : _history_write_fields
        foreach(item -> writer(io, item, ws), value)
    end
end

function _history_read_cache(io, key, solver, state)
    if key in _HISTORY_COUNTERS
        value = Int(read(io, Int64))
        value >= 0 || error("Invalid history iteration counter")
        return value
    elseif key in _HISTORY_DERIVATIVES
        return _history_read_fields(io, last(state.history), solver.checkpoint_workspace)
    elseif key in _HISTORY_RINGS
        subs = _timestepper_subproblems(solver)
        subs !== nothing && read(io, Int64) == length(subs) || error("History subproblem count differs")
        rings = SPHistoryRing[]
        for sp in subs
            cap, count = Int(read(io, UInt8)), Int(read(io, UInt8))
            0 <= count <= cap <= 4 && cap > 0 || error("Invalid history ring depth")
            ring = SPHistoryRing(cap)
            for _ in 1:count
                host = _history_read_array(io)
                host isa Union{Vector{ComplexF32},Vector{ComplexF64}} &&
                    sp.M_min !== nothing && length(host) == size(sp.M_min, 1) || error("Invalid subproblem history vector")
                ref = on_architecture(first(solver.state).dist.architecture, host)
                push!(ring.buffers, ref)
            end
            if count > 0
                # Encoded entries arrive oldest first. The newest entry is the
                # head and the remaining slots are available for future steps.
                ring.head = ring.count = count
                ref = first(ring.buffers)
                for _ in count+1:cap+1
                    push!(ring.buffers, similar_zeros(ref, eltype(ref), length(ref)))
                end
            end
            push!(rings, ring)
        end
        return rings
    end
    n = key === :etd_previous_N ? 1 : Int(read(io, UInt8))
    n <= 4 || error("Invalid multistep history depth")
    if key in _HISTORY_VECTORS || key === :etd_previous_N
        M = _get_problem_matrix(solver.problem, "M_matrix")
        values = Vector{ComplexF64}[]
        for _ in 1:n
            data = _history_read_array(io)
            data isa Vector{ComplexF64} && (M === nothing || length(data) == size(M, 1)) ||
                error("Invalid global history vector")
            push!(values, data)
        end
        return key === :etd_previous_N ? only(values) : values
    end
    template = last(state.history)
    values = typeof(template)[_history_read_fields(io, template, solver.checkpoint_workspace) for _ in 1:n]
    return key in (:ddi_sbdf2_F_history, :dd_imex_Fhist) ? Vector{ScalarField}[v for v in values] : values
end

function _timestepper_checkpoint_payload(solver, geometry)
    geometry === nothing && return nothing
    any(f -> f.name == _HISTORY_VAR, solver.state) && error("Reserved checkpoint field name $_HISTORY_VAR")
    ws = solver.checkpoint_workspace
    io = IOBuffer(ws.history_bytes; write=true, truncate=true)
    state = solver.timestepper_state
    write(io, Int64(solver.iteration), Float64(solver.sim_time), Float64(solver.dt))
    write(io, UInt8(!isnothing(state)))
    if state !== nothing
        write(io, Float64(state.dt))
        _history_write_array(io, state.dt_history, ws)
        write(io, UInt8(length(state.history)))
        foreach(fields -> _history_write_fields(io, fields, ws), state.history)
        for key in _HISTORY_KEYS
            present = haskey(state.timestepper_data, key)
            write(io, UInt8(present))
            present && _history_write_cache(io, key, state.timestepper_data[key], ws)
        end
    end
    bytes = take!(io)
    solver.checkpoint_workspace.history_bytes = bytes
    return (; context=_history_context(solver), geometry,
            bytes, rank=first(solver.state).dist.rank)
end

_history_header_checksum(context, geometry, rank, crc) =
    string(Base._crc32c(Vector{UInt8}(codeunits(repr((context, geometry, rank, crc))))))

function _write_timestepper_checkpoint!(path, record)
    record === nothing && return
    nccreate(path, _HISTORY_VAR, "__tarang_history_bytes", length(record.bytes); t=NetCDF.NC_BYTE)
    NetCDF.open(path; mode=NetCDF.NC_WRITE) do nc
        var = nc[_HISTORY_VAR]
        length(var) == length(record.bytes) || error("Invalid checkpoint history byte count")
        NetCDF.nc_put_var_schar(var.ncid, var.varid, reinterpret(Int8, record.bytes))
    end
    crc = string(Base._crc32c(record.bytes))
    checksum = _history_header_checksum(record.context, record.geometry, record.rank, crc)
    ncputatt(path, "global", Dict("history_version" => 1, "history_context" => record.context,
        "history_rank" => record.rank, "history_geometry" => record.geometry,
        "history_crc32c" => crc, "history_header_crc32c" => checksum))
end

function _prepare_timestepper_restart(solver, src, clock, geometry)
    geometry === nothing && return nothing, nothing
    reference = nothing
    ranked = Dict{Int,String}()
    for path in src.files
        info = netcdf_file_info(path)
        attrs = info.gatts
        present = haskey(attrs, "history_version")
        has_data = any(v -> v.name == _HISTORY_VAR, info.vars)
        present == has_data || error("Incomplete timestepper history in '$path'")
        present || continue
        attrs["history_version"] == 1 || error("Unsupported timestepper history version")
        context = attrs["history_context"]
        isnothing(reference) || reference == context || error("Inconsistent checkpoint history contexts")
        reference = context
        rank = Int(attrs["history_rank"])
        0 <= rank < length(src.files) && !haskey(ranked, rank) || error("Invalid checkpoint history rank")
        haskey(attrs, "history_crc32c") && haskey(attrs, "history_geometry") ||
            error("Incomplete timestepper history attributes")
        expected_header = _history_header_checksum(context, attrs["history_geometry"], rank, attrs["history_crc32c"])
        expected_header == attrs["history_header_crc32c"] || error("Invalid timestepper history header in '$path'")
        ranked[rank] = path
    end
    isempty(ranked) && return nothing, "this checkpoint has no stored time levels"
    length(ranked) == length(src.files) || error("Timestepper history is missing from some slabs")
    reference == _history_context(solver) || return nothing, "the model, scheme, field configuration or decomposition changed"
    geometry == "unverified" && return nothing, "a forcing parameter or callback capture could not be verified"
    rank = first(solver.state).dist.rank
    path = ranked[rank]
    attrs = netcdf_file_info(path).gatts
    attrs["history_geometry"] == geometry ||
        return nothing, "rank-local ownership, subproblem ordering, or model parameter values changed"
    payload = _with_netcdf_read_path(file -> ncread(file, _HISTORY_VAR), path)
    bytes = reinterpret(UInt8, payload::Vector{Int8})
    io = IOBuffer(bytes)
    string(Base._crc32c(io)) == attrs["history_crc32c"] || error("Invalid timestepper history checksum in '$path'")
    seekstart(io)
    (read(io, Int64), read(io, Float64), read(io, Float64)) ==
        (clock.iteration, clock.sim_time, clock.dt) || error("History and checkpoint clocks differ")
    initialized = read(io, UInt8)
    initialized == 0 && eof(io) && return nothing, nothing
    initialized == 1 || error("Invalid timestepper history header")
    dt = read(io, Float64)
    isfinite(dt) && dt > 0 || error("Invalid timestepper history clock")
    steps = _history_read_array(io)
    steps isa Vector{Float64} && 1 <= length(steps) <= get_max_timestep_history(solver.timestepper) &&
        last(steps) == dt && all(t -> isfinite(t) && t > 0, steps) || error("Invalid timestep history")
    n = Int(read(io, UInt8))
    1 <= n <= 5 || error("Invalid number of accepted states")
    history = [_history_read_fields(io, solver.state, solver.checkpoint_workspace) for _ in 1:n]
    state = TimestepperState(solver.timestepper, dt, solver.state; workspace_sets=0, owned_history=history)
    state.dt_history = steps
    all(level -> map(f -> f.name, level) == map(f -> f.name, solver.state), state.history) ||
        error("Accepted history field names differ from the solver")
    for key in _HISTORY_KEYS
        present = read(io, UInt8)
        present <= 1 || error("Invalid timestepper history flag")
        present == 1 && (state.timestepper_data[key] = _history_read_cache(io, key, solver, state))
    end
    for group in (_HISTORY_VECTORS, _HISTORY_RINGS, (:explicit_field_ms_X, :explicit_field_ms_F),
                  (:ddi_sbdf2_iteration, :ddi_sbdf2_F_history), (:dd_imex_iter, :dd_imex_Fhist))
        count(key -> haskey(state.timestepper_data, key), group) in (0, length(group)) ||
            error("Incomplete timestepper history for keys $group")
    end
    eof(io) || error("Trailing data in timestepper history")
    synchronize_device!(first(solver.state).dist.architecture)
    return state, nothing
end

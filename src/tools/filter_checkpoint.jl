# Filter accumulators use the same grid-slab coordinates as their source field.
# Stable slots keep user-chosen registration names out of NetCDF variable names.
const _FILTER_CHECKPOINT_PREFIX = "__tarang_filter_"

_filter_arrays(f::ExponentialMean) = (; mean=f.h̄, previous_mean=f.h̄_prev)
_filter_arrays(f::ButterworthFilter) =
    (; mean=f.h̄, previous_mean=f.h̄_prev, auxiliary=f.h̃, previous_auxiliary=f.h̃_prev)

function _checkpoint_filters(solver)
    registrations = get_all_temporal_filters(solver.problem)
    names = sort!([name for (name, reg) in registrations
                   if reg.filter isa Union{ExponentialMean, ButterworthFilter}])
    return [name => registrations[name] for name in names]
end

function _filter_configuration(filters)
    config = map(filters) do (name, reg)
        f = reg.filter
        (name, reg.source, nameof(typeof(f)), eltype(f.h̄), f.α,
         f isa ButterworthFilter ? Tuple(f.A) : ())
    end
    # NetCDF.jl's classic text attributes require ASCII, including filter names.
    return bytes2hex(codeunits(repr(config)))
end

function _filter_buffers(filters)
    buffers = NamedTuple[]
    for (i, (_, reg)) in enumerate(filters)
        source = reg.source_field
        field = source isa VectorField ? first(source.components) : source
        for (slot, buffer) in pairs(_filter_arrays(reg.filter))
            grid = buffer isa PencilArrays.PencilArray ? buffer : get_grid_data(field)
            global_shape, local_shape, start = _field_slab_geometry(field, grid)
            data = _logical_local_grid(buffer)
            size(data) == Tuple(local_shape) || error(
                "Temporal filter for '$(reg.source)' has local size $(size(data)) but the source field owns $(Tuple(local_shape))")
            variable = string(_FILTER_CHECKPOINT_PREFIX, i, "_", slot)
            push!(buffers, (; variable, data, global_shape, start))
        end
    end
    return buffers
end

function _write_filter_checkpoint!(path, solver)
    filters = _checkpoint_filters(solver)
    isempty(filters) && return
    buffers = _filter_buffers(filters)
    field_names = Set(f.name for f in solver.state)
    for b in buffers
        b.variable in field_names && error("Temporal filter checkpoint name '$(b.variable)' conflicts with a state field")
        host = _checkpoint_host_slab!(solver.checkpoint_workspace, b.data)
        write_local_slab(path, b.variable, host, b.start, b.global_shape)
    end
    ncputatt(path, "global", Dict("temporal_filter_version" => 1,
                                 "temporal_filter_config" => _filter_configuration(filters)))
end

function _prepare_filter_restart(solver, src)
    filters = _checkpoint_filters(solver)
    buffers = _filter_buffers(filters)
    variables = [b.variable for b in buffers]
    staged = Pair[]
    stored = Set(name for name in keys(src.entries) if startswith(name, _FILTER_CHECKPOINT_PREFIX))
    isempty(filters) && isempty(stored) && return (; staged, variables, legacy=false)
    config = _filter_configuration(filters)
    legacy = nothing
    for path in src.files
        attrs = netcdf_file_info(path).gatts
        missing = !haskey(attrs, "temporal_filter_version")
        isnothing(legacy) || missing == legacy || error("Missing temporal filter metadata in '$path'")
        legacy = missing
        if missing
            isdisjoint(stored, variables) && !haskey(attrs, "temporal_filter_config") ||
                error("Incomplete temporal filter metadata in '$path'")
        else
            attrs["temporal_filter_version"] == 1 || error("Unsupported temporal filter checkpoint version")
            get(attrs, "temporal_filter_config", nothing) == config ||
                error("Registered temporal filter configuration differs from checkpoint '$path'")
            issubset(variables, stored) || error("Checkpoint temporal filter variables are missing in '$path'")
        end
    end
    for b in buffers
        host = Array{eltype(b.data)}(undef, size(b.data))
        if legacy
            fill!(host, zero(eltype(host)))
        else
            src.global_shape[b.variable] == b.global_shape ||
                error("Checkpoint global shape differs for temporal filter '$(b.variable)'")
            read_local_slab!(host, src, b.variable, b.start)
        end
        data = b.data isa Array ? host : _upload_checkpoint!(solver.checkpoint_workspace, similar(b.data), host)
        push!(staged, b.data => data)
    end
    synchronize_device!(first(solver.state).dist.architecture)
    return (; staged, variables, legacy)
end

function _restore_filter_restart!(state, solver)
    # Existing references from user equations and callbacks must keep pointing at
    # the same accumulator arrays. All allocations and disk reads finished above.
    for (target, data) in state.staged
        copyto!(target, data)
    end
    isempty(state.staged) || synchronize_device!(first(solver.state).dist.architecture)
    if state.legacy && first(solver.state).dist.rank == 0
        @warn "Checkpoint has no temporal filter state. Registered filters restart with zero accumulators."
    end
    return nothing
end

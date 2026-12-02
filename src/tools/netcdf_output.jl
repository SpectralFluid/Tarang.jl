"""
NetCDF Output Support for Tarang.jl

This module provides NetCDF output capabilities:
- Per-processor NetCDF files: handler_s1/handler_s1_p0.nc
- User-selectable precision (Float32/Float64)
- Rich metadata and coordinate information
- CF conventions compliance
- Set-based file organization with automatic file management
- Task-based field output system
"""

using NetCDF
using MPI
using Dates
using Printf

# Precision types for user selection
const NetCDFPrecision = Union{Type{Float32}, Type{Float64}}
const NETCDF_TIME_GROUP = "time"
const NETCDF_GRIDS_GROUP = "grids"
const NETCDF_VARS_GROUP = "vars"

# Transient values are valid for one write; owned scratch survives between writes.
# Rescaled-field accounting uses global shapes so cache eviction stays identical
# across MPI ranks, even when their local slabs have different sizes.
mutable struct NetCDFStagingCache
    cpu_cache::Dict{Tuple, Any}
    buffers::Dict{Tuple, Any}
    rescaled::Dict{Tuple, Any}
    buffer_bytes::Int
    rescaled_bytes::Int
    max_bytes::Int
    max_entries::Int
    function NetCDFStagingCache(; max_bytes::Integer=256*1024^2, max_entries::Integer=32)
        max_bytes >= 0 || throw(ArgumentError("staging_max_bytes must be nonnegative"))
        max_entries >= 0 || throw(ArgumentError("staging_max_entries must be nonnegative"))
        new(Dict{Tuple, Any}(), Dict{Tuple, Any}(), Dict{Tuple, Any}(),
            0, 0, Int(max_bytes), Int(max_entries))
    end
end

function Base.empty!(cache::NetCDFStagingCache)
    empty!(cache.cpu_cache)
    empty!(cache.buffers)
    empty!(cache.rescaled)
    cache.buffer_bytes = cache.rescaled_bytes = 0
    return cache
end

function _output_buffer!(cache::NetCDFStagingCache, key, ::Type{T}, shape::Tuple) where T
    buffer_key = (key, T, shape)
    buffer = get(cache.buffers, buffer_key, nothing)
    buffer === nothing || return buffer
    buffer = Array{T}(undef, shape)
    bytes = sizeof(T) * length(buffer)
    available = cache.max_bytes - cache.rescaled_bytes
    available_entries = cache.max_entries - length(cache.rescaled)
    if cache.max_bytes > 0 && available_entries > 0 && bytes <= available
        if length(cache.buffers) >= available_entries || cache.buffer_bytes + bytes > available
            empty!(cache.buffers)
            cache.buffer_bytes = 0
        end
        cache.buffers[buffer_key] = buffer
        cache.buffer_bytes += bytes
    end
    return buffer
end
_output_buffer!(::Nothing, key, ::Type{T}, shape::Tuple) where T = Array{T}(undef, shape)

function _stage_cpu_array!(cache::NetCDFStagingCache, key, data)
    local_data = data isa PencilArrays.PencilArray ? parent(data) : data
    if is_gpu_array(local_data)
        buffer = _output_buffer!(cache, (:host, key), eltype(local_data), size(local_data))
        copyto!(buffer, local_data)
        return buffer
    end
    return get_cpu_data(local_data)
end

"""
Write scheduled field snapshots and diagnostics to NetCDF-4. Each file set
has its own directory. A single-rank handler with `parallel="gather"` writes
`<name>_s1/<name>_s1.nc`. Multi-rank runs and `parallel="virtual"` write
`<name>_s1/<name>_s1_p<rank>.nc`. Files store task data in `vars`, per-record
metadata in `time` and coordinate arrays in `grids`.

`staging_max_bytes` (default 256 MiB) and `staging_max_entries` (default 32)
bound retained output scratch per handler. Setting either limit to zero disables
retention. Outputs larger than the byte budget still work using transient scratch;
the budget does not limit peak memory during a write. Scaled-field scratch is
charged by global size to keep MPI cache decisions consistent across ranks.
Retained buffers refresh on every write and are released by `close!`.
"""
mutable struct NetCDFFileHandler
    # Base attributes (matching Tarang)
    base_path::String
    name::String
    dist::Any  # Domain distributor
    vars::Dict{String, Any}  # Variables for parsing
    solver::Any  # Optional solver context for refreshing diagnostic constraints
    
    # Scheduling (matching Tarang Handler)
    group::Union{String, Nothing}
    wall_dt::Union{Float64, Nothing}
    sim_dt::Union{Float64, Nothing}
    iter::Union{Int, Nothing}
    max_writes::Union{Int, Nothing}
    
    # File management
    set_num::Int
    total_write_num::Int
    file_write_num::Int
    mode::String  # 'overwrite' or 'append'
    
    # NetCDF specific
    precision::NetCDFPrecision
    parallel::String  # 'gather', 'virtual', or 'mpio'
    
    # Tasks and metadata
    tasks::Vector{Dict{String, Any}}
    
    # MPI info
    comm::Any
    rank::Int
    size::Int

    # Independent schedule tracking (avoids cross-contamination between criteria)
    last_sim_div::Int   # Last sim_time interval that triggered a write
    last_wall_div::Int  # Last wall_time interval that triggered a write

    last_iteration::Int
    last_sim_time::Float64
    last_wall_time::Float64
    wall_time_offset::Float64
    skip_replayed_records::Bool

    # Cache of variable names already created in the current file set
    _created_vars::Set{String}
    _staging_cache::NetCDFStagingCache
    
    function NetCDFFileHandler(base_path::String, dist, vars;
                              group=nothing, wall_dt=nothing, sim_dt=nothing, iter=nothing,
                              max_writes=nothing, mode="overwrite", 
                              precision::NetCDFPrecision=Float64,
                              parallel="gather", solver=nothing,
                              staging_max_bytes::Integer=256*1024^2,
                              staging_max_entries::Integer=32)
        
        mode in ("overwrite", "append") ||
            throw(ArgumentError("NetCDFFileHandler mode must be \"overwrite\" or \"append\", got $(repr(mode))"))

        # Use the Distributor's communicator whenever it has one. A handler may be
        # created collectively by only a subgroup of COMM_WORLD.
        comm = _handler_communicator(dist)
        rank, size = _communicator_rank_size(comm)
        
        # Base path handling (matching Tarang)
        if endswith(base_path, ".nc")
            base_path = base_path[1:end-3]  # Remove .nc extension
        end
        
        # Extract handler name from path
        name = splitpath(base_path)[end]
        
        # Initialize file numbering 
        set_num = 1
        total_write_num = 0
        file_write_num = 0
        
        handler = new(base_path, name, dist, vars, solver,
                     group, wall_dt, sim_dt, iter, max_writes,
                     set_num, total_write_num, file_write_num, mode,
                     precision, parallel,
                     Vector{Dict{String, Any}}(),
                     comm, rank, size,
                     -1, -1,  # last_sim_div, last_wall_div (uninitialized)
                     -1, -Inf, 0.0, 0.0, false,
                     Set{String}(),  # _created_vars
                     NetCDFStagingCache(; max_bytes=staging_max_bytes, max_entries=staging_max_entries))

        if mode == "overwrite"
            _output_collectively(handler, "NetCDFFileHandler overwrite cleanup") do
                handler.rank == 0 && _cleanup_handler_artifacts!(handler)
            end
        else
            _recover_append_state!(handler)
        end

        # Register finalizer to ensure close! is called on GC
        finalizer(close, handler)

        # Create output directory structure (defer to when first used)
        # This is done later to avoid calling current_path too early

        # MPI setup will be done when first needed

        return handler
    end
end

function output_root_from_base_path(base_path::String)
    parent = dirname(base_path)
    return isempty(parent) ? base_path : parent
end

function output_root(handler::NetCDFFileHandler)
    return output_root_from_base_path(handler.base_path)
end

function _handler_communicator(dist)
    if dist !== nothing && hasproperty(dist, :comm)
        return getproperty(dist, :comm)
    end
    return MPI.Initialized() ? MPI.COMM_WORLD : nothing
end

function _communicator_rank_size(comm)
    if comm !== nothing && MPI.Initialized() && !MPI.Finalized()
        return MPI.Comm_rank(comm), MPI.Comm_size(comm)
    end
    return 0, 1
end

"""Return the set number for an exact handler artifact, or `nothing` for siblings."""
function _handler_artifact_set_number(path::String, handler_name::String)
    entry = basename(path)
    prefix = "$(handler_name)_s"
    startswith(entry, prefix) || return nothing
    suffix = replace(entry, prefix => ""; count=1)

    set_text = if isdir(path)
        suffix
    elseif isfile(path) && endswith(suffix, ".nc")
        stem = chop(suffix; tail=3)
        proc_parts = split(stem, "_p"; limit=2)
        if length(proc_parts) == 2
            !isempty(proc_parts[2]) && all(isdigit, proc_parts[2]) || return nothing
        end
        proc_parts[1]
    else
        return nothing
    end

    isempty(set_text) && return nothing
    all(isdigit, set_text) || return nothing
    return parse(Int, set_text)
end

function _cleanup_handler_artifacts!(handler::NetCDFFileHandler)
    root = output_root(handler)
    (!isempty(root) && isdir(root)) || return nothing
    for path in readdir(root; join=true)
        _handler_artifact_set_number(path, handler.name) === nothing && continue
        isdir(path) ? rm(path; recursive=true) : rm(path)
    end
    return nothing
end

function _handler_file_for_set(handler::NetCDFFileHandler, set_num::Int, rank::Int=handler.rank)
    set_name = "$(handler.name)_s$(set_num)"
    set_path = joinpath(output_root(handler), set_name)
    if handler.parallel == "gather" && handler.size == 1
        return joinpath(set_path, "$(set_name).nc")
    end
    return joinpath(set_path, @sprintf("%s_p%d.nc", set_name, rank))
end

function _append_file_state(filename::String, handler::NetCDFFileHandler)
    sim_times = vec(group_ncread(filename, NETCDF_TIME_GROUP, "sim_time"))
    attrs = netcdf_file_info(filename).gatts
    # Unlimited dimensions can include an unfinished tail. Only committed records
    # advance append state; older files without a marker retain legacy behavior.
    record_count = Int(get(attrs, "committed_writes", length(sim_times)))
    0 <= record_count <= length(sim_times) || error(
        "append recovery: '$filename' has an invalid committed record count")
    sim_times = sim_times[1:record_count]
    total_count = Int(get(attrs, "committed_total_writes", record_count))
    if record_count > 0 && group_var_exists(filename, NETCDF_TIME_GROUP, "write_number")
        write_numbers = vec(group_ncread(filename, NETCDF_TIME_GROUP, "write_number"))
        length(write_numbers) >= record_count || error(
            "append recovery: '$filename' has $record_count time records but " *
            "$(length(write_numbers)) write-number records")
        total_count = Int(write_numbers[record_count])
    end

    iteration = -1
    wall_time = 0.0
    if record_count > 0
        if group_var_exists(filename, NETCDF_TIME_GROUP, "iteration")
            iteration = Int(group_ncread(filename, NETCDF_TIME_GROUP, "iteration"; start=[record_count], count=[1])[1])
        end
        if group_var_exists(filename, NETCDF_TIME_GROUP, "wall_time")
            wall_time = Float64(group_ncread(filename, NETCDF_TIME_GROUP, "wall_time"; start=[record_count], count=[1])[1])
        end
    end
    sim_time = record_count > 0 ? Float64(last(sim_times)) : -Inf
    return (; record_count, total_count, iteration, sim_time, wall_time)
end

"""Recover the append position and the clock of the last committed record."""
function _recover_append_state!(handler::NetCDFFileHandler)
    init_mpi!(handler)
    state = _output_collectively(handler, "NetCDFFileHandler append discovery") do
        handler.rank == 0 || return nothing
        root = output_root(handler)
        isdir(root) || return nothing
        sets = Int[]
        for path in readdir(root; join=true)
            isdir(path) || continue
            number = _handler_artifact_set_number(path, handler.name)
            number === nothing || push!(sets, number)
        end
        active = nothing
        for number in sort!(unique!(sets); rev=true)
            file = _handler_file_for_set(handler, number, 0)
            isfile(file) || continue
            saved = _append_file_state(file, handler)
            active === nothing && (active = (; number, saved))
            # A failed first write after rollover leaves an empty active set.
            # Retry there, using the previous committed set for the clock.
            saved.record_count > 0 && return (; active, clock_set=number, clock=saved)
        end
        return active === nothing ? nothing : (; active, clock_set=active.number, clock=active.saved)
    end
    handler.size > 1 && (state = MPI.bcast(state, 0, handler.comm))
    state === nothing && return handler
    active = state.active
    handler.set_num = active.number
    handler.file_write_num = active.saved.record_count
    handler.total_write_num = active.saved.total_count
    clock = state.clock
    if clock.record_count > 0
        handler.last_iteration = clock.iteration
        handler.last_sim_time = clock.sim_time
        handler.last_wall_time = clock.wall_time
        handler.wall_time_offset = clock.wall_time
        handler.skip_replayed_records = true
        handler.sim_dt === nothing || (handler.last_sim_div = floor(Int, clock.sim_time / handler.sim_dt))
        handler.wall_dt === nothing || (handler.last_wall_div = floor(Int, clock.wall_time / handler.wall_dt))
    end
    _output_collectively(handler, "NetCDFFileHandler append validation") do
        for number in unique((active.number, state.clock_set))
            file = _handler_file_for_set(handler, number)
            isfile(file) || error("append recovery: missing processor file '$file'")
            expected = number == active.number ? active.saved : clock
            local_record = _append_file_state(file, handler)
            for key in (:record_count, :total_count, :iteration, :sim_time)
                local_record[key] == expected[key] || error(
                    "append recovery: inconsistent $key in '$file'")
            end
            if number == active.number && local_record.record_count > 0
                union!(handler._created_vars, group_variable_names(file, NETCDF_VARS_GROUP))
            end
        end
    end
    return handler
end

function _begin_output_run!(handler::NetCDFFileHandler, pickup)
    handler.wall_time_offset = handler.last_wall_time
    pickup !== false && handler.total_write_num > 0 && (handler.skip_replayed_records = true)
    return nothing
end


"""
Initialize MPI information for handler
"""
function init_mpi!(handler::NetCDFFileHandler)
    if handler.comm === nothing && MPI.Initialized() && !MPI.Finalized()
        handler.comm = _handler_communicator(handler.dist)
    end
    if handler.comm !== nothing && MPI.Initialized() && !MPI.Finalized()
        handler.rank = MPI.Comm_rank(handler.comm)
        handler.size = MPI.Comm_size(handler.comm)
    end
end

"""Run `f()` and settle its outcome collectively across the handler's ranks.

The write path mixes rank-locally fallible NetCDF I/O (each rank writes its own
`_p<rank>.nc` file — one node's ENOSPC is invisible to the others) with
unconditionally collective postprocess reductions. Without this sync a failing
rank unwinds while its peers walk into the next task's `MPI.Allreduce` and hang
forever. Delegates to `_collectively` (one `Allreduce` per call, success and
failure alike, so the collective count stays rank-uniform)."""
function _output_collectively(f, handler::NetCDFFileHandler, context::AbstractString)
    handler.dist !== nothing && return _collectively(f, handler.dist, context)
    # A handler built without a Distributor still runs on a communicator
    # (COMM_WORLD under MPI). Settle the phase on it so a root-only filesystem
    # step (overwrite cleanup, directory creation) is complete on every rank
    # before any rank continues; `_collectively` only needs `.size`/`.comm`.
    return _collectively(f, (size=handler.size, comm=handler.comm), context)
end

"""
Get current set path following Tarang naming: handler_name_s1/
"""
function current_path(handler::NetCDFFileHandler)
    set_name = "$(handler.name)_s$(handler.set_num)"
    return joinpath(output_root(handler), set_name)
end

"""
Get current file path following Tarang naming: handler_name_s1/handler_name_s1_p0.nc
"""
function current_file(handler::NetCDFFileHandler)
    init_mpi!(handler)  # Ensure MPI info is available
    return _handler_file_for_set(handler, handler.set_num)
end

"""
Add task to handler (matching Tarang API)

# Example usage (matching Tarang style):
snapshots = evaluator.add_file_handler('snapshots', sim_dt=0.25, max_writes=50)
snapshots.add_task(b, name='buoyancy')
snapshots.add_task(-d3.div(d3.skew(u)), name='vorticity')
"""
function add_task!(handler::NetCDFFileHandler, task; layout="g", name=nothing, scales=nothing, postprocess=nothing)
    # Default name
    if name === nothing
        name = string(task)
    end
    
    # Create operator following Tarang patterns
    operator = create_operator(task, handler.vars, handler.dist)
    
    # Check and remedy scales following Tarang logic
    if is_locked_field(operator)
        # For locked fields, use domain dealias scales
        if scales === nothing
            scales = get_domain_dealias(operator)
        else
            scales = remedy_scales(handler.dist, scales)
            if scales != get_domain_dealias(operator)
                scales = get_domain_dealias(operator)
                @warn "Cannot specify non-dealias scales for LockedFields"
            end
        end
    else
        scales = remedy_scales(handler.dist, scales)
    end
    
    # Get layout object
    layout_obj = get_layout_object(handler.dist, layout)
    layout_symbol = normalize_layout_symbol(layout)
    
    # Create task dictionary (matching Tarang structure)
    task_dict = Dict{String, Any}(
        "operator" => operator,
        "layout" => layout_obj,
        "layout_symbol" => layout_symbol,
        "scales" => scales,
        "name" => name,
        "dtype" => get_operator_dtype(operator, handler.precision),
        "postprocess" => postprocess
    )
    
    # Add data distribution information following Tarang get_data_distribution
    global_shape, local_start, local_shape = get_data_distribution(handler, task_dict)
    task_dict["global_shape"] = global_shape
    task_dict["local_start"] = local_start
    task_dict["local_shape"] = local_shape
    task_dict["local_size"] = prod(local_shape)
    # Create tuple of ranges for local slices (convert 0-indexed start to 1-indexed Julia ranges)
    task_dict["local_slices"] = Tuple(i:j for (i,j) in zip(local_start .+ 1, local_start .+ local_shape))
    
    push!(handler.tasks, task_dict)
    return handler
end

"""
Create operator from different input types following Tarang patterns
"""
function create_operator(task, vars::Dict, dist)
    if isa(task, AbstractString)
        # Parse string expression like "u*v" or "d(u,x)" using vars namespace
        return parse_field_expression(task, vars, dist)
    elseif isa(task, ScalarField) || isa(task, VectorField) || isa(task, TensorField)
        # Existing field/operator
        return task
    elseif isa(task, Dict)
        return task
    else
        # Assume it's already an operator
        return task
    end
end

"""
    parse_field_expression(expr_str::String, vars::Dict, dist) -> Union{Operator, ScalarField, Dict}

Parse a field expression string into an operator tree or field.

Supports expressions like:
- Variable references: "u", "velocity"
- Arithmetic: "u + v", "2*u", "u - v"
- Derivatives: "∂x(u)", "d(u,x)", "Δ(u)"
- Products: "u*v", "dot(u, v)"

# Arguments
- `expr_str`: Expression string to parse
- `vars`: Dictionary mapping variable names to fields/values
- `dist`: Distributor for creating new fields if needed

# Returns
- Parsed operator, field, or Dict representation

# Examples
```julia
vars = Dict("u" => u_field, "v" => v_field, "nu" => 0.01)
op = parse_field_expression("nu * lap(u)", vars, dist)
```
"""
function parse_field_expression(expr_str::String, vars::Dict, dist)
    expr_str = strip(expr_str)

    if isempty(expr_str)
        @warn "Empty expression string"
        return Dict("type" => "zero", "value" => 0.0)
    end

    # Convert vars Dict to String keys for namespace compatibility
    namespace = Dict{String, Any}()
    for (k, v) in vars
        namespace[string(k)] = v
    end

    # Handle simple variable lookup first
    if haskey(namespace, expr_str)
        value = namespace[expr_str]
        if isa(value, ScalarField) || isa(value, VectorField) || isa(value, TensorField)
            return value
        elseif isa(value, Number)
            return ConstantOperator(Float64(value))
        end
    end

    # Handle numeric literals
    # `tryparse` returns nothing instead of throwing, so a non-numeric string falls
    # through to the parsing below with no handler that could swallow a real fault.
    let num_val = tryparse(Float64, expr_str)
        num_val === nothing || return ConstantOperator(num_val)
    end

    # Handle zero
    if expr_str == "0" || lowercase(expr_str) == "zero"
        return ZeroOperator()
    end

    # Try to parse using the expression parser from problems.jl
    try
        # Use Meta.parse for proper Julia expression parsing
        parsed_ast = Meta.parse(expr_str)

        # Evaluate the parsed AST with the namespace
        result = evaluate_field_ast(parsed_ast, namespace, dist)

        if result !== nothing
            return result
        end
    catch e
        @debug "Expression parsing failed: $e, trying alternative methods"
    end

    # Fallback: try pattern-based parsing for common expressions
    result = parse_field_expression_patterns(expr_str, namespace, dist)
    if result !== nothing
        return result
    end

    # Last resort: return a deferred evaluation Dict
    @debug "Returning deferred expression for: $expr_str"
    return Dict(
        "type" => "deferred_expression",
        "expr" => expr_str,
        "namespace" => namespace
    )
end

"""
    evaluate_field_ast(ast, namespace::Dict{String,Any}, dist) -> Union{Operator, ScalarField, Nothing}

Evaluate a parsed Julia AST in the context of field operations.
"""
function evaluate_field_ast(ast, namespace::Dict{String,Any}, dist)
    # Handle symbols (variable references)
    if isa(ast, Symbol)
        name = string(ast)
        if haskey(namespace, name)
            value = namespace[name]
            if isa(value, Number)
                return ConstantOperator(Float64(value))
            end
            return value
        end
        return nothing
    end

    # Handle numeric literals
    if isa(ast, Number)
        return ConstantOperator(Float64(ast))
    end

    # Handle expressions
    if isa(ast, Expr)
        if ast.head == :call
            return evaluate_field_call(ast, namespace, dist)
        elseif ast.head == :block
            # Handle begin...end blocks - evaluate last expression
            for arg in ast.args
                if !isa(arg, LineNumberNode)
                    result = evaluate_field_ast(arg, namespace, dist)
                    if result !== nothing
                        return result
                    end
                end
            end
        end
    end

    return nothing
end

"""
    evaluate_field_call(ast::Expr, namespace::Dict{String,Any}, dist) -> Union{Operator, Nothing}

Evaluate a function call expression for field operations.
"""
function evaluate_field_call(ast::Expr, namespace::Dict{String,Any}, dist)
    func = ast.args[1]
    args = ast.args[2:end]

    func_name = isa(func, Symbol) ? string(func) : string(func)

    # Special handling for derivative function - coordinate argument should not be evaluated
    # as a field lookup since coordinates like x, y, z are typically not in the namespace
    if func_name == "d" && length(args) >= 2
        # First argument is the field to differentiate - evaluate it
        operand = evaluate_field_ast(args[1], namespace, dist)
        if operand === nothing
            return nothing
        end

        # Second argument is the coordinate - keep as symbol/string, don't evaluate as field
        coord_arg = args[2]
        coord_name = if isa(coord_arg, Symbol)
            string(coord_arg)
        elseif isa(coord_arg, String)
            coord_arg
        elseif isa(coord_arg, QuoteNode) && isa(coord_arg.value, Symbol)
            string(coord_arg.value)
        else
            # Try to evaluate in case it's a namespace lookup
            coord_eval = evaluate_field_ast(coord_arg, namespace, dist)
            if coord_eval !== nothing && isa(coord_eval, String)
                coord_eval
            else
                "x"  # Default fallback
            end
        end

        # Third argument (optional) is the order
        order = 1
        if length(args) >= 3
            order_arg = evaluate_field_ast(args[3], namespace, dist)
            if order_arg !== nothing && isa(order_arg, ConstantOperator)
                order = Int(order_arg.value)
            elseif isa(args[3], Integer)
                order = Int(args[3])
            end
        end

        return create_differentiate_operator(operand, coord_name, order, namespace)
    end

    # Evaluate arguments recursively for other functions
    eval_args = []
    for arg in args
        eval_arg = evaluate_field_ast(arg, namespace, dist)
        if eval_arg === nothing
            return nothing
        end
        push!(eval_args, eval_arg)
    end

    # Handle arithmetic operators
    if func_name == "+" && length(eval_args) == 2
        return create_add_operator(eval_args[1], eval_args[2])
    elseif func_name == "-" && length(eval_args) == 2
        return create_subtract_operator(eval_args[1], eval_args[2])
    elseif func_name == "-" && length(eval_args) == 1
        # Unary minus
        return create_multiply_operator(ConstantOperator(-1.0), eval_args[1])
    elseif func_name == "*" && length(eval_args) == 2
        return create_multiply_operator(eval_args[1], eval_args[2])
    elseif func_name == "/" && length(eval_args) == 2
        if isa(eval_args[2], ConstantOperator)
            return create_multiply_operator(eval_args[1], ConstantOperator(1.0 / eval_args[2].value))
        end
        return nothing

    elseif func_name in ["lap", "laplacian"] && length(eval_args) == 1
        return create_laplacian_operator(eval_args[1], namespace)

    elseif func_name in ["grad", "gradient"] && length(eval_args) == 1
        return create_gradient_operator(eval_args[1], namespace)

    elseif func_name in ["div", "divergence"] && length(eval_args) == 1
        return create_divergence_operator(eval_args[1], namespace)

    elseif func_name == "curl" && length(eval_args) == 1
        return create_curl_operator(eval_args[1], namespace)

    elseif func_name == "dot" && length(eval_args) == 2
        return create_dot_product(eval_args[1], eval_args[2])
    end

    return nothing
end

"""
    parse_field_expression_patterns(expr_str::String, namespace::Dict, dist) -> Union{Operator, Nothing}

Parse common field expression patterns using regex matching.
Fallback for when AST parsing fails.
"""
function parse_field_expression_patterns(expr_str::AbstractString, namespace::Dict, dist)
    # Pattern: ∂x(var), ∂y(var), ∂z(var) - Unicode only
    m = match(r"^∂([xyz])\((\w+)\)$", expr_str)
    if m !== nothing
        coord_name = m.captures[1]
        var_name = m.captures[2]
        if haskey(namespace, var_name)
            return create_differentiate_operator(namespace[var_name], coord_name, 1, namespace)
        end
    end

    # Pattern: lap(var) or laplacian(var)
    m = match(r"^(?:lap|laplacian)\((\w+)\)$", expr_str)
    if m !== nothing
        var_name = m.captures[1]
        if haskey(namespace, var_name)
            return create_laplacian_operator(namespace[var_name], namespace)
        end
    end

    # Pattern: scalar * var
    m = match(r"^([\d.]+)\s*\*\s*(\w+)$", expr_str)
    if m !== nothing
        scalar = parse(Float64, m.captures[1])
        var_name = m.captures[2]
        if haskey(namespace, var_name)
            return create_multiply_operator(ConstantOperator(scalar), namespace[var_name])
        end
    end

    # Pattern: var * scalar
    m = match(r"^(\w+)\s*\*\s*([\d.]+)$", expr_str)
    if m !== nothing
        var_name = m.captures[1]
        scalar = parse(Float64, m.captures[2])
        if haskey(namespace, var_name)
            return create_multiply_operator(namespace[var_name], ConstantOperator(scalar))
        end
    end

    return nothing
end

# Helper functions for creating operators

function create_add_operator(left, right)
    if isa(left, Operator) && isa(right, Operator)
        return AddOperator(left, right)
    elseif isa(left, ScalarField) && isa(right, ScalarField)
        # Return a deferred addition
        return Dict("type" => "add", "left" => left, "right" => right)
    end
    return Dict("type" => "add", "left" => left, "right" => right)
end

function create_subtract_operator(left, right)
    if isa(left, Operator) && isa(right, Operator)
        return SubtractOperator(left, right)
    end
    return Dict("type" => "subtract", "left" => left, "right" => right)
end

function create_multiply_operator(left, right)
    if isa(left, Operator) || isa(right, Operator)
        left_op = isa(left, Operator) ? left : ConstantOperator(Float64(left))
        right_val = isa(right, Number) ? Float64(right) : right
        return MultiplyOperator(left_op, right_val)
    end
    return Dict("type" => "multiply", "left" => left, "right" => right)
end

function create_differentiate_operator(operand, coord_name::AbstractString, order::Int, namespace::Dict)
    coord = get(namespace, coord_name, nothing)
    if isa(operand, ScalarField)
        # A handler's `vars` rarely carries coordinates, so resolve the name
        # against the field's own Distributor. `Differentiate` requires a
        # `Coordinate`; handing it a Symbol used to raise a MethodError from
        # deep inside the operator layer for a documented task syntax.
        if coord === nothing
            idx = findfirst(c -> c.name == coord_name, operand.dist.coords)
            idx === nothing && throw(ArgumentError(
                "∂$(coord_name)($(operand.name)): field $(repr(operand.name)) has no " *
                "coordinate named $(repr(coord_name)); available: " *
                join((c.name for c in operand.dist.coords), ", ")))
            coord = operand.dist.coords[idx]
        end
        coord isa Coordinate || throw(ArgumentError(
            "∂$(coord_name)($(operand.name)): namespace entry $(repr(coord_name)) is a " *
            "$(typeof(coord)), not a Coordinate"))
        return Differentiate(operand, coord, order)
    end
    return Dict("type" => "differentiate", "operand" => operand, "coord" => coord_name, "order" => order)
end

function create_laplacian_operator(operand, namespace::Dict)
    if isa(operand, ScalarField) || isa(operand, VectorField)
        coordsys = get(namespace, "coordsys", nothing)
        if coordsys !== nothing
            return CartesianLaplacian(operand, coordsys)
        end
    end
    return Dict("type" => "laplacian", "operand" => operand)
end

function create_gradient_operator(operand, namespace::Dict)
    if isa(operand, ScalarField)
        coordsys = get(namespace, "coordsys", nothing)
        if coordsys !== nothing
            return CartesianGradient(operand, coordsys)
        end
    end
    return Dict("type" => "gradient", "operand" => operand)
end

function create_divergence_operator(operand, namespace::Dict)
    if isa(operand, VectorField)
        coordsys = get(namespace, "coordsys", nothing)
        if coordsys !== nothing
            return CartesianDivergence(operand, coordsys)
        end
    end
    return Dict("type" => "divergence", "operand" => operand)
end

function create_curl_operator(operand, namespace::Dict)
    if isa(operand, VectorField)
        coordsys = get(namespace, "coordsys", nothing)
        if coordsys !== nothing
            return CartesianCurl(operand, coordsys)
        end
    end
    return Dict("type" => "curl", "operand" => operand)
end

function create_dot_product(left, right)
    return Dict("type" => "dot", "left" => left, "right" => right)
end

"""
Create copy operator for existing fields
"""
function create_copy_operator(field)
    return Dict("type" => "copy", "operand" => field)
end

"""
Check if operator represents a locked field.
Locked fields have fixed scales and cannot be rescaled.
"""
function is_locked_field(operator)
    # Check for Dict-based operators
    if isa(operator, Dict)
        return get(operator, "locked", false) == true
    end

    # Check for field types with locked property
    if hasproperty(operator, :locked)
        return getproperty(operator, :locked) == true
    end

    # Check for LockedField type (if defined)
    type_name = string(typeof(operator))
    if occursin("Locked", type_name)
        return true
    end

    return false
end

"""
Check if input is a field object
"""
function is_field(obj)
    return isa(obj, ScalarField) || isa(obj, VectorField) || isa(obj, TensorField)
end

"""
    get_domain_dealias(operator) -> Union{Tuple, Vector, Nothing}

Extract dealias scales from an operator's domain.

Returns the dealias scales defined in the domain's bases, which control
the padding used for dealiasing in nonlinear computations (typically 3/2 rule).

# Arguments
- `operator`: An operator, field, or Dict that may contain domain information

# Returns
- Tuple or Vector of dealias scales for each dimension, or `nothing` if not available
"""
function get_domain_dealias(operator)
    # Try to extract domain from different operator types
    domain = nothing

    if isa(operator, ScalarField)
        domain = operator.domain
    elseif isa(operator, VectorField)
        # Get domain from first component
        if !isempty(operator.components)
            domain = operator.components[1].domain
        end
    elseif isa(operator, TensorField)
        # Get domain from first component
        if !isempty(operator.components)
            domain = operator.components[1, 1].domain
        end
    elseif isa(operator, Dict)
        # Check for domain in Dict-based operators
        if haskey(operator, "domain")
            domain = operator["domain"]
        elseif haskey(operator, "operand")
            # Recursively get from operand
            return get_domain_dealias(operator["operand"])
        end
    elseif hasfield(typeof(operator), :operand)
        # Recursive case for wrapped operators
        return get_domain_dealias(operator.operand)
    elseif hasfield(typeof(operator), :domain)
        domain = operator.domain
    end

    if domain === nothing
        return nothing
    end

    # Extract dealias scales from domain's bases
    if hasfield(typeof(domain), :bases) && domain.bases !== nothing
        dealias_scales = Float64[]
        for basis in domain.bases
            if basis === nothing
                push!(dealias_scales, 1.0)
            elseif hasfield(typeof(basis), :meta) && hasfield(typeof(basis.meta), :dealias)
                push!(dealias_scales, Float64(basis.meta.dealias))
            elseif hasfield(typeof(basis), :dealias)
                push!(dealias_scales, Float64(basis.dealias))
            else
                push!(dealias_scales, 1.0)  # Default: no dealiasing
            end
        end
        return Tuple(dealias_scales)
    end

    return nothing
end

"""
    remedy_scales(dist, scales) -> Tuple

Remedy and validate scales parameter for a distributor.

Converts various scale input formats to a standardized tuple of Float64 values,
ensuring consistency and validity.

# Arguments
- `dist`: Distributor object (or nothing for default behavior)
- `scales`: Scale input - can be Nothing, Number, Tuple, or Vector

# Returns
- Tuple of Float64 scales matching the distributor's dimensionality

# Example
```julia
scales = remedy_scales(dist, 1.5)      # -> (1.5, 1.5, 1.5) for 3D
scales = remedy_scales(dist, nothing)  # -> (1.0, 1.0, 1.0) for 3D
scales = remedy_scales(dist, [1.0, 2.0, 1.5])  # -> (1.0, 2.0, 1.5)
```
"""
function remedy_scales(dist, scales)
    # Determine dimensionality
    ndim = 3  # Default
    if dist !== nothing
        if hasfield(typeof(dist), :dim)
            ndim = dist.dim
        elseif hasfield(typeof(dist), :coords)
            ndim = length(dist.coords)
        end
    end

    # Handle nothing -> default scales of 1.0
    if scales === nothing
        return Tuple(ones(Float64, ndim))
    end

    # Handle single number -> broadcast to all dimensions
    if isa(scales, Number)
        return Tuple(fill(Float64(scales), ndim))
    end

    # Handle tuple or array -> convert to Float64 tuple
    if isa(scales, Tuple) || isa(scales, AbstractVector)
        scale_vec = Float64.(collect(scales))

        # Pad or truncate to match dimensionality
        if length(scale_vec) < ndim
            # Extend with last value or 1.0
            last_val = isempty(scale_vec) ? 1.0 : scale_vec[end]
            scale_vec = vcat(scale_vec, fill(last_val, ndim - length(scale_vec)))
        elseif length(scale_vec) > ndim
            scale_vec = scale_vec[1:ndim]
        end

        # Validate positive scales
        if any(s -> s <= 0, scale_vec)
            @warn "Scales must be positive; using absolute values"
            scale_vec = abs.(scale_vec)
            scale_vec[scale_vec .== 0] .= 1.0
        end

        return Tuple(scale_vec)
    end

    # Fallback: return default
    @warn "Unrecognized scales type $(typeof(scales)), using default"
    return Tuple(ones(Float64, ndim))
end

"""
    get_layout_object(dist, layout) -> Any

Get a layout object from a distributor for a given layout specification.

# Arguments
- `dist`: Distributor object
- `layout`: Layout specification (Symbol like :g or :c, or layout object)

# Returns
- Layout object suitable for data transformation
"""
function get_layout_object(dist, layout)
    if dist === nothing
        return layout
    end

    # If layout is already an object, return it
    if !isa(layout, Symbol) && !isa(layout, String)
        return layout
    end

    # Convert string to symbol
    layout_sym = isa(layout, String) ? Symbol(layout) : layout

    # Check if distributor has layouts cache
    if hasfield(typeof(dist), :layouts) && dist.layouts !== nothing
        layout_key = layout_sym == :g ? "grid" : (layout_sym == :c ? "coeff" : string(layout_sym))

        if haskey(dist.layouts, layout_key)
            return dist.layouts[layout_key]
        end

        # Try alternative keys
        if haskey(dist.layouts, layout_sym)
            return dist.layouts[layout_sym]
        end
    end

    # Return the symbol as-is if no layout object found
    return layout_sym
end

function normalize_layout_symbol(layout)
    if isa(layout, Symbol)
        sym = layout
    elseif isa(layout, String)
        sym = Symbol(layout)
    else
        return :g
    end

    if sym in (:g, :grid, :grid_space)
        return :g
    elseif sym in (:c, :coeff, :coeff_space)
        return :c
    end

    return sym
end

"""
Get operator data type.
"""
function get_operator_dtype(operator, default_precision)
    # Check for Dict-based operators
    if isa(operator, Dict)
        return get(operator, "dtype", default_precision)
    end

    # Check for field types with dtype property
    if isa(operator, ScalarField)
        return operator.dtype
    elseif isa(operator, VectorField)
        return operator.components[1].dtype
    elseif isa(operator, TensorField)
        return operator.components[1, 1].dtype
    end

    # Check for generic dtype property
    if hasproperty(operator, :dtype)
        return getproperty(operator, :dtype)
    end

    return default_precision
end

"""
Get data distribution information following Tarang patterns
"""
function get_data_distribution(handler::NetCDFFileHandler, task::Dict, rank=nothing)
    init_mpi!(handler)  # Ensure MPI info is available
    
    if rank === nothing
        rank = handler.rank
    end
    
    layout = get(task, "layout_symbol", task["layout"])
    scales = task["scales"]
    operator = task["operator"]
    
    # Get domain and tensor signature from operator
    domain = get_operator_domain(operator)
    tensorsig = get_operator_tensorsig(operator)

    # Calculate shapes using layout and domain information
    global_shape = get_global_shape(layout, domain, scales)
    local_shape = get_local_shape(layout, domain, scales, rank)
    local_start = get_local_start(layout, domain, scales, rank)
    
    return global_shape, local_start, local_shape
end

function build_layout_metadata(task::Dict, operator, data)
    if get(task, "postprocess", nothing) !== nothing
        return nothing
    end

    if !(isa(operator, ScalarField) || isa(operator, VectorField) || isa(operator, TensorField))
        return nothing
    end

    local_start = get(task, "local_start", nothing)
    local_shape = get(task, "local_shape", nothing)
    global_shape = get(task, "global_shape", nothing)
    if local_start === nothing || local_shape === nothing || global_shape === nothing
        return nothing
    end

    ndims_data = ndims(data)
    if ndims_data == 0
        return nothing
    end

    comp_dims = isa(operator, ScalarField) ? 0 : (isa(operator, VectorField) ? 1 : 2)
    base_ndims = comp_dims + length(local_shape)
    # Complex data is written with a leading [real,imag] split dimension (size 2)
    # before this is called (write_task_data!), so ndims(data) is base_ndims + 1.
    # Account for it instead of bailing — otherwise NO start/count/global_shape
    # attrs are written, and the RECONSTRUCT merge falls back to inferring a
    # single-last-axis decomposition, which scrambles the restart on a >=2D process
    # mesh. All leading (component + complex) dims are
    # non-spatial; the decomposed spatial dims are trailing.
    has_complex_split = (ndims_data == base_ndims + 1)
    if ndims_data != base_ndims && !has_complex_split
        return nothing
    end

    lead_dims = comp_dims + (has_complex_split ? 1 : 0)
    if operator.dist.size == 1 && get(task, "layout_symbol", :g) == :c
        # A serial coefficient buffer can carry the current scaled transform.
        global_shape = local_shape = size(data)[lead_dims+1:end]
    end
    Tuple(size(data)[lead_dims+1:end]) == Tuple(local_shape) || throw(DimensionMismatch(
        "output task '$(task["name"])': staged spatial shape $(size(data)[lead_dims+1:end]) " *
        "does not match slab metadata $(Tuple(local_shape))"))
    lead_sizes = lead_dims > 0 ? collect(Int.(size(data)[1:lead_dims])) : Int[]
    start = vcat(fill(0, lead_dims), collect(Int.(local_start)))
    count = vcat(lead_sizes, collect(Int.(local_shape)))
    global_dims = vcat(lead_sizes, collect(Int.(global_shape)))

    return (start=start, count=count, global_shape=global_dims, local_shape=count)
end

"""
    get_operator_domain(operator)

Extract domain information from an operator or field.

Returns a Dict with:
- `dims`: Number of dimensions
- `shape`: Global shape tuple
- `domain`: The actual Domain object if available (for accessing bases, distributor)
- `dist`: The Distributor object if available

Handles ScalarField, VectorField, TensorField, and Dict-based operators.
"""
function get_operator_domain(operator)
    if isa(operator, Dict) && haskey(operator, "shape")
        return Dict(
            "dims" => length(operator["shape"]),
            "shape" => operator["shape"],
            "domain" => get(operator, "domain", nothing),
            "dist" => get(operator, "dist", nothing)
        )
    elseif isa(operator, ScalarField)
        # Get domain from field if available
        domain_obj = operator.domain
        dist_obj = domain_obj !== nothing ? domain_obj.dist : nothing

        # Get global shape from domain's bases
        if domain_obj !== nothing
            global_shape = tuple([basis.meta.size for basis in domain_obj.bases]...)
        else
            # Fallback to grid data shape
            if get_grid_data(operator) === nothing
                ensure_layout!(operator, :g)
            end
            global_shape = size(get_grid_data(operator))
        end

        return Dict(
            "dims" => length(global_shape),
            "shape" => global_shape,
            "domain" => domain_obj,
            "dtype" => operator.dtype,
            "dist" => dist_obj
        )
    elseif isa(operator, VectorField) || isa(operator, TensorField)
        return get_operator_domain(first(operator.components))
    elseif isa(operator, Operator)
        for child in _operator_domain_children(operator)
            domain_info = get_operator_domain(child)
            if get(domain_info, "dims", 0) > 0
                return domain_info
            end
        end
    end
    return Dict("dims" => 0, "shape" => (), "domain" => nothing, "dist" => nothing)
end

function _operator_domain_children(operator)
    children = Any[]
    for name in fieldnames(typeof(operator))
        value = getfield(operator, name)
        if isa(value, ScalarField) || isa(value, VectorField) ||
           isa(value, TensorField) || isa(value, Operator)
            push!(children, value)
        elseif isa(value, Tuple) || isa(value, AbstractVector)
            for item in value
                if isa(item, ScalarField) || isa(item, VectorField) ||
                   isa(item, TensorField) || isa(item, Operator)
                    push!(children, item)
                end
            end
        end
    end
    return children
end

"""
    get_operator_tensorsig(operator)

Get tensor signature from operator based on field type.
Returns empty tuple for scalars, (:component,) for vectors, etc.
"""
function get_operator_tensorsig(operator)
    if isa(operator, ScalarField)
        return ()
    elseif isa(operator, VectorField)
        return (:component,)
    elseif isa(operator, TensorField)
        return (:component_i, :component_j)
    else
        return ()
    end
end

"""
    get_global_shape(layout, domain_info, scales)

Compute the global shape for data output, applying dealiasing scales.

# Arguments
- `layout`: Layout specification (symbol like :g/:c, or Layout object)
- `domain_info`: Dict containing domain information from get_operator_domain
- `scales`: Tuple of scale factors (e.g., (1.0, 1.0, 1.0) or (2/3, 2/3, 2/3))

# Returns
- Tuple of global dimensions after applying scales

The scales parameter allows for dealiased output - scale < 1.0 reduces
the resolution for each dimension (typically 2/3 for standard dealiasing).

Coefficient sizes follow the transform for the field's dtype and basis order.
"""
function get_global_shape(layout, domain_info, scales)
    base_shape = domain_info["shape"]

    if isempty(base_shape)
        return ()
    end

    if normalize_layout_symbol(layout) == :c
        domain = get(domain_info, "domain", nothing)
        domain isa Domain || return base_shape
        dtype = get(domain_info, "dtype", domain.dist.dtype)
        return global_shape(domain, :c, dtype)
    end

    # Apply scales to get output shape
    # Scales can be:
    # - A tuple of floats (e.g., (1.0, 1.0, 1.0) for full resolution)
    # - A single float to apply uniformly
    # - An integer (treated as scale of 1.0)

    if scales === nothing || scales == 1 || scales == 1.0
        return base_shape
    end

    if isa(scales, Number)
        # Single scale value applied to all dimensions
        return tuple([max(1, ceil(Int, s * scales)) for s in base_shape]...)
    elseif isa(scales, Tuple) || isa(scales, AbstractVector)
        # Per-dimension scales
        n_scales = length(scales)
        n_dims = length(base_shape)

        scaled_shape = Vector{Int}(undef, n_dims)
        for i in 1:n_dims
            scale_i = i <= n_scales ? scales[i] : 1.0
            scaled_shape[i] = max(1, ceil(Int, base_shape[i] * scale_i))
        end
        return tuple(scaled_shape...)
    end

    return base_shape
end

"""
    get_local_shape(layout, domain_info, scales, rank)

Compute the local shape owned by a specific MPI rank after mesh decomposition.

# Arguments
- `layout`: Layout specification (symbol like :g/:c, or Layout object)
- `domain_info`: Dict containing domain information from get_operator_domain
- `scales`: Tuple of scale factors for dealiasing
- `rank`: MPI rank (0-indexed)

# Returns
- Tuple of local dimensions for this rank

The local shape depends on:
1. The global shape (after scaling)
2. The MPI mesh decomposition
3. This rank's position in the mesh

For dimensions that are decomposed, the local size is computed by
dividing the global size among processes with remainder distribution.
"""
function get_local_shape(layout, domain_info, scales, rank)
    # First get the scaled global shape
    global_shape = get_global_shape(layout, domain_info, scales)

    if isempty(global_shape)
        return ()
    end

    # Get distributor for mesh decomposition info
    dist = domain_info["dist"]

    if dist === nothing || dist.size == 1 || dist.mesh === nothing
        # Serial execution - local shape equals global shape
        return global_shape
    end

    # Parallel execution - compute local shape based on mesh decomposition
    # IMPORTANT: Use different conventions based on dist.use_pencil_arrays,
    # per decomposed_axes (the single statement of both conventions).
    mesh = dist.mesh
    n_dims = length(global_shape)

    local_dims = Vector{Int}(undef, n_dims)

    if dist.use_pencil_arrays
        for i in 1:n_dims
            mesh_dim_idx = mesh_axis_for(dist, n_dims, i)

            if mesh_dim_idx !== nothing
                # This dimension is decomposed. Match the actual PencilArrays slab
                # EXACTLY (remainder-on-LAST, MPI-Cart row-major coords) so the
                # written start/count attrs agree with the data actually written.
                # The previous remainder-on-FIRST + column-major formula diverged
                # from the slab on non-divisible / >=2D-mesh decompositions, so the
                # RECONSTRUCT merge size-guard dropped every slab and NaN-filled the
                # whole field.
                n_procs = mesh[mesh_dim_idx]
                global_size = global_shape[i]

                pr = (rank == dist.rank) ?
                     pencil_local_range(dist, mesh_dim_idx, n_procs, global_size) : nothing
                if pr !== nothing
                    local_dims[i] = length(pr)
                else
                    proc_coord = get_process_coordinate_for_rank(dist, mesh_dim_idx, rank)
                    # PencilArrays local_data_range: count = N*(c+1)÷P - N*c÷P.
                    local_dims[i] = div(global_size * (proc_coord + 1), n_procs) -
                                    div(global_size * proc_coord, n_procs)
                end
            else
                # This dimension is not decomposed
                local_dims[i] = global_shape[i]
            end
        end
    else
        # GPU+MPI / TransposableField ZLocal convention (decomposed_axes): decompose FIRST dims.
        # Which axis that is comes from mesh_axis_for, the same authority the
        # PencilArrays branch above uses -- only the coordinate/remainder
        # arithmetic below is convention-specific (TransposableField's
        # column-major coords, remainder-on-FIRST-rank).
        for i in 1:n_dims
            mesh_dim_idx = mesh_axis_for(dist, n_dims, i)

            if mesh_dim_idx === nothing
                # This dimension is not decomposed
                local_dims[i] = global_shape[i]
                continue
            end

            n_procs = mesh[mesh_dim_idx]
            proc_coord = get_process_coordinate(dist, mesh_dim_idx, rank)

            global_size = global_shape[i]
            base_size = div(global_size, n_procs)
            remainder = global_size % n_procs

            if proc_coord < remainder
                local_dims[i] = base_size + 1
            else
                local_dims[i] = base_size
            end
        end
    end

    return tuple(local_dims...)
end

"""
    get_process_coordinate_for_rank(dist, mesh_dim, rank)

Get the process coordinate in a specific mesh dimension for a given rank.
Uses row-major ordering consistent with PencilArrays.
"""
function get_process_coordinate_for_rank(dist, mesh_dim::Int, rank::Int)
    if dist.mesh === nothing
        return 0
    end

    mesh = dist.mesh
    if mesh_dim < 1 || mesh_dim > length(mesh)
        return 0
    end

    # MPI Cartesian ordering: last mesh dim varies fastest (row-major, matching
    # MPI.Cart_create / PencilArrays coords_local). The previous
    # prod(mesh[1:mesh_dim-1]) was column-major and disagreed with the actual
    # PencilArrays slab on >=2D meshes.
    stride = prod(mesh[mesh_dim+1:end]; init=1)
    return div(rank, stride) % mesh[mesh_dim]
end

"""
    get_local_start(layout, domain_info, scales, rank)

Compute the global starting indices for a specific MPI rank's local data.

# Arguments
- `layout`: Layout specification (symbol like :g/:c, or Layout object)
- `domain_info`: Dict containing domain information from get_operator_domain
- `scales`: Tuple of scale factors for dealiasing
- `rank`: MPI rank (0-indexed)

# Returns
- Tuple of 0-indexed starting indices for each dimension

These indices represent where this rank's local data begins in the global
array, which is essential for parallel NetCDF writes where each process
writes to a different region of the global dataset.
"""
function get_local_start(layout, domain_info, scales, rank)
    # First get the scaled global shape
    global_shape = get_global_shape(layout, domain_info, scales)

    if isempty(global_shape)
        return ()
    end

    n_dims = length(global_shape)

    # Get distributor for mesh decomposition info
    dist = domain_info["dist"]

    if dist === nothing || dist.size == 1 || dist.mesh === nothing
        # Serial execution - starts at origin
        return ntuple(_ -> 0, n_dims)
    end

    # Parallel execution - compute start indices based on mesh decomposition
    # IMPORTANT: Use different conventions based on dist.use_pencil_arrays,
    # per decomposed_axes (the single statement of both conventions).
    mesh = dist.mesh

    start_indices = Vector{Int}(undef, n_dims)

    # Helper: 0-based start of the PencilArrays local_data_range (remainder-on-LAST
    # ranks): start = N*c÷P. The previous remainder-on-FIRST formula diverged from
    # the actual slab on non-divisible decompositions.
    function compute_start(global_size, n_procs, proc_coord)
        return div(global_size * proc_coord, n_procs)
    end

    if dist.use_pencil_arrays
        for i in 1:n_dims
            mesh_dim_idx = mesh_axis_for(dist, n_dims, i)

            if mesh_dim_idx !== nothing
                # This dimension is decomposed - compute start index matching the
                # actual PencilArrays slab (see get_local_shape).
                n_procs = mesh[mesh_dim_idx]
                global_size = global_shape[i]
                pr = (rank == dist.rank) ?
                     pencil_local_range(dist, mesh_dim_idx, n_procs, global_size) : nothing
                if pr !== nothing
                    start_indices[i] = first(pr) - 1
                else
                    proc_coord = get_process_coordinate_for_rank(dist, mesh_dim_idx, rank)
                    start_indices[i] = compute_start(global_size, n_procs, proc_coord)
                end
            else
                # This dimension is not decomposed - starts at 0
                start_indices[i] = 0
            end
        end
    else
        # GPU+MPI / TransposableField ZLocal convention (decomposed_axes): decompose FIRST dims.
        # The start formula MUST be the cumulative form of get_local_shape's
        # remainder-on-FIRST counts (which match the actual slab from
        # get_local_array_size). The balanced `div(N*c, P)` start paired with
        # remainder-first counts produced overlapping AND gapped hyperslabs
        # whenever N % P != 0 (the fix updated only this start side
        # for the pencil convention).
        function compute_start_remfirst(global_size, n_procs, proc_coord)
            base = div(global_size, n_procs)
            return proc_coord * base + min(proc_coord, global_size % n_procs)
        end

        # Which axis is decomposed comes from mesh_axis_for -- the same
        # authority the PencilArrays branch above uses -- mirroring
        # get_local_shape; only compute_start_remfirst above is
        # convention-specific.
        for i in 1:n_dims
            mesh_dim_idx = mesh_axis_for(dist, n_dims, i)

            if mesh_dim_idx === nothing
                # This dimension is not decomposed - starts at 0
                start_indices[i] = 0
                continue
            end

            n_procs = mesh[mesh_dim_idx]
            proc_coord = get_process_coordinate(dist, mesh_dim_idx, rank)
            start_indices[i] = compute_start_remfirst(global_shape[i], n_procs, proc_coord)
        end
    end

    return tuple(start_indices...)
end

"""
Check if handler should process based on schedule (matching Tarang logic)

Always writes initial conditions (iteration=0) when any scheduling mode is configured.
For subsequent iterations, uses the configured cadence.
"""
function check_schedule(handler::NetCDFFileHandler; iteration=0, wall_time=0.0, sim_time=0.0, timestep=0.0)
    scheduled = false
    has_schedule = false

    # Iteration cadence
    if handler.iter !== nothing
        has_schedule = true
        if iteration % handler.iter == 0
            scheduled = true
        end
    end

    # Simulation time cadence - uses independent last_sim_div counter
    # to avoid cross-contamination from writes triggered by other criteria
    if handler.sim_dt !== nothing
        has_schedule = true
        sim_div = floor(Int, sim_time / handler.sim_dt)
        if sim_div > handler.last_sim_div
            scheduled = true
        end
    end

    # Wall time cadence - uses independent last_wall_div counter
    if handler.wall_dt !== nothing
        has_schedule = true
        wall_div = floor(Int, wall_time / handler.wall_dt)
        if wall_div > handler.last_wall_div
            scheduled = true
        end
    end

    # Always write initial conditions (iteration=0) when any scheduling is configured
    if iteration == 0 && has_schedule && handler.total_write_num == 0
        scheduled = true
    end

    # No cadence means process! is being used as an explicit write request.
    return has_schedule ? scheduled : true
end

"""
Create NetCDF file with Tarang-style structure
"""
function create_current_file!(handler::NetCDFFileHandler; create::Bool=true)
    init_mpi!(handler)
    filename = current_file(handler)

    # Directory creation is a root-only phase whose outcome is settled before any
    # rank opens its processor file. This is both the synchronization point and the
    # failure propagation path; an inner Barrier would strand peers if root throws.
    dir = dirname(filename)
    _output_collectively(handler, "create_current_file! directory") do
        if handler.rank == 0 && !isempty(dir) && !isdir(dir)
            mkpath(dir)
        end
        return nothing
    end

    # Every rank owns a distinct `_p<rank>.nc` target. Settle the complete local
    # create sequence collectively so ENOSPC/corruption on one rank reaches all.
    # `create=false` keeps a rank inside both collectives without touching its
    # file: the caller's decision is rank-local (its own file may be missing
    # while its peers' files exist), but the collective count must not be.
    _output_collectively(handler, "create_current_file! initialize") do
    create || return nothing
    isfile(filename) && rm(filename)

    create_empty_netcdf4_file!(filename)
    # A fresh file has no data-variable groups. `_created_vars` memoizes which
    # variables already exist in the CURRENT file so `write_task_data!` can skip
    # group/variable creation; when a file is recreated mid-set (its earlier
    # copy vanished), that memo is stale and the next write would target a
    # group that no longer exists ("NetCDF: No group found").
    empty!(handler._created_vars)

    group_nccreate(filename, NETCDF_TIME_GROUP, "sim_time", "sim_time", Inf,
                   atts=Dict("long_name" => "simulation time",
                             "units" => "dimensionless time",
                             "axis" => "T"))
    group_nccreate(filename, NETCDF_TIME_GROUP, "wall_time", "sim_time", Inf,
                   atts=Dict("long_name" => "wall clock time",
                             "units" => "seconds"))
    group_nccreate(filename, NETCDF_TIME_GROUP, "timestep", "sim_time", Inf,
                   atts=Dict("long_name" => "timestep",
                             "units" => "dimensionless time"))
    group_nccreate(filename, NETCDF_TIME_GROUP, "iteration", "sim_time", Inf,
                   t=Int64, atts=Dict("long_name" => "iteration number"))
    group_nccreate(filename, NETCDF_TIME_GROUP, "write_number", "sim_time", Inf,
                   t=Int64, atts=Dict("long_name" => "write number"))
    
    # Add global attributes (matching Tarang metadata)
    # Note: NetCDF.jl doesn't support Bool attributes, so we use Int (0/1)
    global_attrs = Dict(
        "set_number" => handler.set_num,
        "handler_name" => handler.name,
        "writes" => handler.file_write_num,
        "committed_writes" => 0,
        "committed_total_writes" => max(0, handler.total_write_num - 1),
        "title" => "Tarang.jl simulation output",
        "institution" => "Generated by Tarang.jl",
        "source" => "Tarang.jl - Julia implementation of Tarang",
        "history" => "Created on $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))",
        "Conventions" => "CF-1.8",
        "tarang_version" => string(pkgversion(Tarang)),
        "software" => "Tarang",
        "software_repository" => "https://github.com/subhk/Tarang.jl",
        "restart_compatible" => 0  # 0 = false, 1 = true (NetCDF doesn't support Bool)
    )
    
    # Add MPI information
    if handler.size > 1
        global_attrs["mpi_size"] = handler.size
        global_attrs["processor_rank"] = handler.rank
    end
    
    # ncputatt expects (filename, varname, Dict) - write all attributes at once
    # Convert all values to supported types (strings for safety)
    string_attrs = Dict{String, Any}()
    for (att_name, att_value) in global_attrs
        if att_value isa Number
            string_attrs[string(att_name)] = att_value
        else
            string_attrs[string(att_name)] = string(att_value)
        end
    end
    ncputatt(filename, "global", string_attrs)
    end

    return true
end

"""
Process handler: write all tasks to NetCDF (matching Tarang process method)
"""
function process!(handler::NetCDFFileHandler; iteration=nothing, wall_time=nothing, sim_time=nothing, timestep=nothing)
    init_mpi!(handler)
    use_iteration = iteration !== nothing || handler.solver !== nothing
    use_sim_time = sim_time !== nothing || handler.solver !== nothing
    iteration, wall_time, sim_time, timestep = output_metadata(
        handler; iteration=iteration, wall_time=wall_time,
        sim_time=sim_time, timestep=timestep
    )

    wall_time += handler.wall_time_offset
    if handler.skip_replayed_records &&
       ((use_iteration && iteration <= handler.last_iteration) ||
        (use_sim_time && sim_time <= handler.last_sim_time))
        return false
    end
    scheduled = check_schedule(handler; iteration=iteration, wall_time=wall_time,
                               sim_time=sim_time, timestep=timestep)
    # `wall_time` differs per rank (per-rank `time()`), so a `wall_dt` cadence makes
    # check_schedule's decision rank-divergent: some ranks would enter process! and
    # block in its collectives (the `_output_collectively` phases in
    # create_current_file!, MPI.Allreduce in extrema/mean/var postprocess) while
    # others return here → DEADLOCK.
    # Broadcast rank 0's decision so every rank writes or skips together, mirroring
    # process!(VirtualFileHandler,...). iter/sim_dt
    # cadences are already rank-consistent, so the Bcast is a no-op for them.
    # Only a `wall_dt` cadence makes check_schedule's decision rank-divergent
    # (per-rank wall_time); iter/sim_dt decisions are identical on every rank.
    # So the deadlock-guard Bcast is needed only when wall_dt is set — skipping
    # it otherwise removes a per-step collective (C1 efficiency fix).
    if handler.wall_dt !== nothing && MPI.Initialized() && handler.size > 1 && handler.comm !== nothing
        sc = Ref(scheduled)
        MPI.Bcast!(sc, handler.comm; root=0)
        scheduled = sc[]
    end
    if !scheduled
        return false
    end

    # A scheduled write is a transaction with respect to handler state. Snapshot
    # every field that affects the next path/index/schedule before any fallible
    # refresh, filesystem operation, staging callback, or NetCDF write.
    prior_state = (
        set_num=handler.set_num,
        total_write_num=handler.total_write_num,
        file_write_num=handler.file_write_num,
        last_sim_div=handler.last_sim_div,
        last_wall_div=handler.last_wall_div,
        created_vars=copy(handler._created_vars),
    )

    try
        _output_collectively(handler, "process! diagnostic refresh") do
            refresh_solver_diagnostics!(handler)
        end

        handler.total_write_num += 1
        handler.file_write_num += 1
        handler.sim_dt === nothing ||
            (handler.last_sim_div = floor(Int, sim_time / handler.sim_dt))
        handler.wall_dt === nothing ||
            (handler.last_wall_div = floor(Int, wall_time / handler.wall_dt))

        if handler.max_writes !== nothing && handler.file_write_num > handler.max_writes
            _output_collectively(handler, "process! rollover finalization") do
                old_filename = current_file(handler)
                if isfile(old_filename)
                    ncputatt(old_filename, "global", Dict{String, Any}(
                        "writes" => handler.file_write_num - 1,
                        "total_writes" => handler.total_write_num - 1,
                        "closed" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
                    ))
                end
            end
            handler.set_num += 1
            handler.file_write_num = 1
            empty!(handler._created_vars)
        end

        # Per-rank decision (each rank owns its own `_p<rank>.nc`), but
        # `create_current_file!` runs collectives, so EVERY rank enters it and
        # the decision only gates the rank-local create body. Branching around
        # the call would desynchronize the collective count as soon as one
        # rank's file is missing while its peers' files exist.
        filename = current_file(handler)
        needs_create = !isfile(filename) ||
                       (handler.file_write_num == 1 && handler.mode == "overwrite")
        create_current_file!(handler; create=needs_create)

        write_index = handler.file_write_num
        _output_collectively(handler, "process! time metadata") do
            # Also establishes the marker before extending legacy append files.
            ncputatt(filename, "global", Dict(
                "committed_writes" => write_index - 1,
                "committed_total_writes" => handler.total_write_num - 1))
            group_ncwrite([sim_time], filename, NETCDF_TIME_GROUP, "sim_time", start=[write_index])
            group_ncwrite([wall_time], filename, NETCDF_TIME_GROUP, "wall_time", start=[write_index])
            group_ncwrite([timestep], filename, NETCDF_TIME_GROUP, "timestep", start=[write_index])
            group_ncwrite(Int64[iteration], filename, NETCDF_TIME_GROUP, "iteration", start=[write_index])
            group_ncwrite(Int64[handler.total_write_num], filename, NETCDF_TIME_GROUP, "write_number", start=[write_index])
        end

        stage_cache = handler._staging_cache
        empty!(stage_cache.cpu_cache)
        for task in handler.tasks
            write_task_data!(handler, filename, task, write_index, stage_cache)
        end
        _output_collectively(handler, "process! commit record") do
            ncputatt(filename, "global", Dict(
                "committed_writes" => write_index,
                "committed_total_writes" => handler.total_write_num))
        end
        handler.last_iteration = iteration
        handler.last_sim_time = sim_time
        handler.last_wall_time = wall_time
        handler.skip_replayed_records = false
    catch e
        handler.set_num = prior_state.set_num
        handler.total_write_num = prior_state.total_write_num
        handler.file_write_num = prior_state.file_write_num
        handler.last_sim_div = prior_state.last_sim_div
        handler.last_wall_div = prior_state.last_wall_div
        empty!(handler._created_vars)
        union!(handler._created_vars, prior_state.created_vars)
        rethrow(e)
    finally
        # Do not keep borrowed field arrays or evicted scratch alive through the
        # per-write deduplication map, including after a failed callback/write.
        empty!(handler._staging_cache.cpu_cache)
    end

    return true
end

function process!(handler::NetCDFFileHandler, solver::InitialValueSolver; kwargs...)
    handler.solver = solver
    return process!(handler; kwargs...)
end

function output_metadata(handler::NetCDFFileHandler; iteration=nothing, wall_time=nothing,
                         sim_time=nothing, timestep=nothing)
    solver = handler.solver

    if solver !== nothing
        iteration = iteration === nothing ? solver.iteration : iteration
        wall_time = wall_time === nothing ? solver_wall_time(solver) : wall_time
        sim_time = sim_time === nothing ? solver.sim_time : sim_time
        timestep = timestep === nothing ? solver.dt : timestep
    else
        iteration = iteration === nothing ? 0 : iteration
        wall_time = wall_time === nothing ? 0.0 : wall_time
        sim_time = sim_time === nothing ? 0.0 : sim_time
        timestep = timestep === nothing ? 0.0 : timestep
    end

    return iteration, wall_time, sim_time, timestep
end

function solver_wall_time(solver)
    if hasfield(typeof(solver), :wall_time_start)
        return max(0.0, time() - solver.wall_time_start)
    end
    return 0.0
end

function refresh_solver_diagnostics!(handler::NetCDFFileHandler)
    solver = handler.solver
    solver === nothing && return nothing

    if hasfield(typeof(solver), :timestepper_state)
        ts_state = solver.timestepper_state
        if ts_state !== nothing && !isempty(ts_state.history)
            solver.state = ts_state.history[end]
            # A completed timestep already refreshed its algebraic constraints.
            # Re-solving them here is not observational: substitution constraints
            # can overwrite the live history buffers a second time and corrupt
            # derived fields on every writing iteration. Rebind public handles to
            # the current history and stage that state exactly as the solver left it.
            _alias_state_to_problem!(solver.problem, solver.state)
            return nothing
        end
    end

    # Before the first timestep there is no refreshed history yet. Preserve the
    # iteration-zero behavior by materializing algebraic diagnostics once.
    sync_state_to_problem!(solver.problem, solver.state)
    _solve_algebraic_constraints!(solver.problem, solver.state)
    return nothing
end

"""
Write individual task data to NetCDF file
"""
function fallback_coordinate_data(coord_length::Int)
    return coord_length == 1 ? [0.0] : collect(range(0.0, 1.0, length=coord_length))
end

function physical_coordinate_data(task::Dict, operator, data_shape::Tuple, data_dim_index::Int, is_complex_data::Bool)
    layout_symbol = normalize_layout_symbol(get(task, "layout_symbol", get(task, "layout", :g)))
    if layout_symbol != :g || get(task, "postprocess", nothing) !== nothing
        return nothing
    end

    comp_dims = isa(operator, ScalarField) ? 0 : (isa(operator, VectorField) ? 1 : (isa(operator, TensorField) ? 2 : 0))
    prefix_dims = (is_complex_data ? 1 : 0) + comp_dims
    spatial_index = data_dim_index - prefix_dims
    spatial_index <= 0 && return nothing

    domain_info = get_operator_domain(operator)
    domain = get(domain_info, "domain", nothing)
    domain === nothing && return nothing
    spatial_index > length(domain.bases) && return nothing

    basis = domain.bases[spatial_index]
    scales = task["scales"]
    scale = scales === nothing ? 1.0 : (scales isa Number ? scales : scales[spatial_index])
    native = _native_grid(basis, scale)
    full_coord = collect(basis isa FourierBasis ? native :
                         basis.meta.COV !== nothing ? problem_coord(basis.meta.COV, native) :
                         _problem_coord_fallback(basis, native))
    coord_length = data_shape[data_dim_index]

    local_start = get(task, "local_start", nothing)
    local_shape = get(task, "local_shape", nothing)
    if local_start !== nothing && local_shape !== nothing && spatial_index <= length(local_start)
        first_index = Int(local_start[spatial_index]) + 1
        last_index = first_index + Int(local_shape[spatial_index]) - 1
        if 1 <= first_index <= last_index <= length(full_coord) && last_index - first_index + 1 == coord_length
            return full_coord[first_index:last_index]
        end
    end

    return length(full_coord) == coord_length ? full_coord : nothing
end

function coordinate_attributes(dim_name::String, task::Dict, operator, data_dim_index::Int, is_complex_data::Bool)
    if is_complex_data && data_dim_index == 1
        return Dict("long_name" => "complex_component", "units" => "0=real, 1=imag")
    end

    comp_dims = isa(operator, ScalarField) ? 0 : (isa(operator, VectorField) ? 1 : (isa(operator, TensorField) ? 2 : 0))
    prefix_dims = (is_complex_data ? 1 : 0) + comp_dims
    spatial_index = data_dim_index - prefix_dims

    if spatial_index <= 0
        return Dict("long_name" => dim_name)
    end

    axis = "XYZ"[min(spatial_index, 3):min(spatial_index, 3)]
    attrs = Dict{String, Any}("long_name" => dim_name, "axis" => axis)

    domain_info = get_operator_domain(operator)
    domain = get(domain_info, "domain", nothing)
    if domain !== nothing && spatial_index <= length(domain.bases)
        basis = domain.bases[spatial_index]
        coord_name = basis.meta.element_label
        attrs["coordinate"] = coord_name
        attrs["standard_name"] = coord_name
        attrs["actual_grid"] = 1
        attrs["bounds"] = collect(basis.meta.bounds)
    end

    return attrs
end

function physical_coordinate_name(task::Dict, operator, data_dim_index::Int, is_complex_data::Bool)
    layout_symbol = normalize_layout_symbol(get(task, "layout_symbol", get(task, "layout", :g)))
    if layout_symbol != :g || get(task, "postprocess", nothing) !== nothing
        return nothing
    end

    comp_dims = isa(operator, ScalarField) ? 0 : (isa(operator, VectorField) ? 1 : (isa(operator, TensorField) ? 2 : 0))
    prefix_dims = (is_complex_data ? 1 : 0) + comp_dims
    spatial_index = data_dim_index - prefix_dims
    spatial_index <= 0 && return nothing

    domain_info = get_operator_domain(operator)
    domain = get(domain_info, "domain", nothing)
    domain === nothing && return nothing
    spatial_index > length(domain.bases) && return nothing

    return string(domain.bases[spatial_index].meta.element_label)
end

function output_dimension_name(task_name::String, task::Dict, operator, data_dim_index::Int, is_complex_data::Bool)
    coord_name = physical_coordinate_name(task, operator, data_dim_index, is_complex_data)
    scales = get(task, "scales", nothing)
    scaled = scales !== nothing && (scales isa Number ? scales != 1 : any(!=(1), scales))
    # NetCDF dimensions are shared by name. Different output resolutions must
    # not reuse the base grid's dimension or coordinate variable.
    coord_name !== nothing && scaled && return "$(task_name)_$(coord_name)"
    return coord_name === nothing ? "$(task_name)_dim$(data_dim_index)" : coord_name
end

function _stage_task_data!(handler::NetCDFFileHandler, task::Dict,
                           stage_cache::NetCDFStagingCache, layout_symbol::Symbol)
    layout_symbol = normalize_layout_symbol(get(task, "layout_symbol", get(task, "layout", :g)))
    operator = materialize_output_operator(task["operator"], layout_symbol)

    # Generate data from operator/field when possible; otherwise fallback to zeros
    # NOTE: Uses get_cpu_data() to handle GPU arrays - automatically transfers to CPU for file I/O
    data = nothing
    if isa(operator, ScalarField)
        data = _stage_scalar_field!(stage_cache, operator, layout_symbol; scales=task["scales"])
    elseif isa(operator, VectorField)
        comps = operator.components
        comp_data = [_stage_scalar_field!(stage_cache, c, layout_symbol; scales=task["scales"]) for c in comps]
        spatial_shape = size(comp_data[1])
        data_shape = (length(comp_data), spatial_shape...)
        data_arr = _output_buffer!(stage_cache, (:components, objectid(operator)), eltype(comp_data[1]), data_shape)
        for (i, arr) in enumerate(comp_data)
            # Use selectdim-style indexing to handle any number of spatial dimensions
            indices = (i, ntuple(_ -> Colon(), ndims(arr))...)
            data_arr[indices...] = arr
        end
        data = data_arr
    elseif isa(operator, TensorField)
        comps = operator.components
        first_data = _stage_scalar_field!(stage_cache, comps[1, 1], layout_symbol; scales=task["scales"])
        spatial_shape = size(first_data)
        data_shape = (size(comps, 1), size(comps, 2), spatial_shape...)
        data_arr = _output_buffer!(stage_cache, (:components, objectid(operator)), eltype(first_data), data_shape)
        for i in 1:size(comps, 1), j in 1:size(comps, 2)
            # Use selectdim-style indexing to handle any number of spatial dimensions
            indices = (i, j, ntuple(_ -> Colon(), length(spatial_shape))...)
            # Use get_cpu_data() for GPU-safe data extraction
            data_arr[indices...] = _stage_scalar_field!(stage_cache, comps[i, j], layout_symbol; scales=task["scales"])
        end
        data = data_arr
    else
        data_shape = task["local_shape"]
        if handler.precision == Float32
            data = zeros(Float32, data_shape...)
        else
            data = zeros(Float64, data_shape...)
        end
    end
    return operator, data
end

function _postprocess_task_data(task::Dict, data, precision::Type=Float64,
                                cache::Union{Nothing,NetCDFStagingCache}=nothing)
    # A staged array may alias a live CPU field and is reused by other tasks.
    # Give callbacks private storage so in-place operations (even before an
    # exception) cannot change the simulation or contaminate later output.
    if task["postprocess"] !== nothing
        data = task["postprocess"](copy(data))
    end
    # Ensure plain CPU array for NetCDF - handle scalars by wrapping in 1-element array
    # Use get_cpu_data() to handle any remaining GPU arrays
    if isa(data, Number)
        data = [data]
    elseif isa(data, AbstractArray)
        # Use get_cpu_data() for GPU-safe conversion to CPU Array
        data = cache === nothing ? get_cpu_data(data) : _stage_cpu_array!(cache, (:callback, objectid(task)), data)
    else
        data = [data]  # Fallback for other types
    end
    # NetCDF doesn't support complex types: split into real/imag along a leading dimension
    is_complex_data = eltype(data) <: Complex
    if is_complex_data
        packed = _output_buffer!(cache, (:encoded, objectid(task)), precision, (2, size(data)...))
        selectdim(packed, 1, 1) .= real.(data)
        selectdim(packed, 1, 2) .= imag.(data)
        data = packed
    end
    # Ensure contiguous Array (not ReshapedArray/SubArray) for NetCDF.jl, at the
    # handler's requested precision. Only NUMERIC task data can be coerced: a
    # `postprocess` returning anything else (a Bool mask, a label) would hit an
    # InexactError/MethodError here instead of being written as what it is.
    if eltype(data) <: Number
        if !(data isa Array{precision})
            packed = _output_buffer!(cache, (:encoded, objectid(task)), precision, size(data))
            copyto!(packed, data)
            data = packed
        end
        nc_type = precision
    else
        data = data isa Array ? data : Array(data)
        nc_type = eltype(data)
    end
    return data, is_complex_data, nc_type
end

function write_task_data!(handler::NetCDFFileHandler, filename::String, task::Dict, write_index::Int, stage_cache::NetCDFStagingCache)
    init_mpi!(handler)  # Ensure MPI info is available
    task_name = task["name"]
    layout_symbol = normalize_layout_symbol(get(task, "layout_symbol", get(task, "layout", :g)))
    is_coeff_layout = layout_symbol == :c

    # Keep rank-locally fallible staging and postprocessing in distinct settled
    # phases. A failed rank therefore cannot skip ahead while peers enter the
    # next task's transform/reduction or NetCDF write.
    operator, data = _output_collectively(handler, "write_task_data!($(task_name)) staging") do
        _stage_task_data!(handler, task, stage_cache, layout_symbol)
    end
    data, is_complex_data, nc_type =
        _output_collectively(handler, "write_task_data!($(task_name)) postprocess") do
            _postprocess_task_data(task, data, handler.precision, stage_cache)
        end

    # From here on: per-rank fallible NetCDF I/O, settled collectively — see
    # `_output_collectively` for why (one rank's disk failure must not strand
    # its peers in the NEXT task's collective staging/postprocess).
    _output_collectively(handler, "write_task_data!($(task_name))") do
    # Check cached set before opening the file (avoids repeated open/close per task)
    variable_exists = task_name in handler._created_vars
    if !variable_exists
        variable_exists = group_var_exists(filename, NETCDF_VARS_GROUP, task_name)
    end

    if !variable_exists
        # Variable doesn't exist, create it
        # Dimensions: (time, [components], spatial dims...)
        data_shape = size(data)
        dim_names = ["sim_time"]
        for i in 1:length(data_shape)
            push!(dim_names, output_dimension_name(task_name, task, operator, i, is_complex_data))
        end
        
        # Create spatial coordinate variables if they don't exist
        for (i, dim_name) in enumerate(dim_names[2:end])
            coord_exists = group_var_exists(filename, NETCDF_GRIDS_GROUP, dim_name)
            
            if !coord_exists
                coord_length = data_shape[i]
                coord_data = physical_coordinate_data(task, operator, data_shape, i, is_complex_data)
                coord_data = coord_data === nothing ? fallback_coordinate_data(coord_length) : coord_data
                coord_atts = coordinate_attributes(dim_name, task, operator, i, is_complex_data)
                group_nccreate(filename, NETCDF_GRIDS_GROUP, dim_name, dim_name, coord_length, atts=coord_atts)
                group_ncwrite(coord_data, filename, NETCDF_GRIDS_GROUP, dim_name)
            end
        end
        
        # Create main data variable using NetCDF.jl syntax
        # Build dimension arguments for nccreate: dim1, size1, dim2, size2, ...
        # Use Inf for unlimited time dimension, actual sizes for spatial dims

        # Note: NetCDF.jl doesn't support Bool or Symbol attributes, so we convert
        grid_space_flag = is_coeff_layout ? 0 : 1
        var_atts = Dict(
            "long_name" => task_name,
            "standard_name" => task_name,
            "_FillValue" => handler.precision(NaN),
            "grid_space" => grid_space_flag,  # 1 = true (NetCDF doesn't support Bool)
            "layout" => string(layout_symbol)  # Convert Symbol to String
        )
        if task["scales"] !== nothing
            var_atts["scales"] = string(task["scales"])
        end
        if is_complex_data
            var_atts["complex_split"] = 1  # dim1 is [real, imag]
        end

        layout_meta = build_layout_metadata(task, operator, data)
        if layout_meta !== nothing
            var_atts["start"] = layout_meta.start
            var_atts["count"] = layout_meta.count
            var_atts["global_shape"] = layout_meta.global_shape
            var_atts["local_shape"] = layout_meta.local_shape
        end

        # Build the nccreate call with alternating dim names and sizes
        # nccreate(filename, varname, dim1, size1, dim2, size2, ...; kwargs...)
        dim_args = Any[]
        push!(dim_args, "sim_time")
        push!(dim_args, Inf)  # Unlimited time dimension
        for (i, dim_name) in enumerate(dim_names[2:end])
            push!(dim_args, dim_name)
            push!(dim_args, data_shape[i])
        end

        group_nccreate(filename, NETCDF_VARS_GROUP, task_name, dim_args..., t=nc_type, atts=var_atts)
    end
    push!(handler._created_vars, task_name)
    
    # Write data with time index
    # Reshape data to include time dimension: (x,) -> (1, x) for writing at time index
    data_with_time = reshape(data, 1, size(data)...)
    start_indices = [write_index; ones(Int, length(size(data)))]
    group_ncwrite(data_with_time, filename, NETCDF_VARS_GROUP, task_name, start=start_indices)
    end  # _output_collectively

    return true
end

function materialize_output_operator(operator, layout_symbol::Symbol)
    if isa(operator, Operator)
        return evaluate(operator, layout_symbol)
    elseif isa(operator, Future)
        return evaluate(operator; force=true)
    end
    return operator
end

function _refresh_scaled_output!(cache::NetCDFStagingCache, field::ScalarField, output_scales)
    ensure_layout!(field, :g)
    if !_rfft_rescale_resolvable(field, get_scaled_shape(field, field.scales),
                                 get_scaled_shape(field, output_scales))
        # The cached path below inverts coefficients formed at the field's scales
        # on the output grid, which an rfft axis cannot do here (off-base field
        # scales, or a half-spectrum length both grids share; see
        # `backward_axis_op`). Resample an uncached copy in grid space instead.
        work = copy(field)
        set_scales!(work, output_scales)
        return work
    end
    source_grid = get_grid_data(field)
    key = (objectid(field), field.scales, output_scales, size(source_grid))
    entry = get(cache.rescaled, key, nothing)
    if entry === nothing || entry.source.value !== field
        work = copy(field)
        ensure_layout!(work, :c)
        input_grid = get_grid_data(work)
        # Retain both geometries; refreshing must not resize the working grid
        # down and back up on every output. This also retains scale-change guards.
        set_scales!(work, output_scales)
        output_grid = get_grid_data(work)
        entry = (; source=WeakRef(field), work, input_grid, output_grid)

        # Global sizes keep rescaled-field cache decisions rank-independent.
        # Host buffers can be evicted independently because they own no plans.
        bytes = sizeof(field.dtype) * (prod(get_scaled_shape(field, field.scales)) +
                                       prod(get_scaled_shape(field, output_scales))) +
                sizeof(eltype(get_coeff_data(work))) * prod(get_coefficient_shape(field))
        if cache.max_bytes > 0 && cache.max_entries > 0 && bytes <= cache.max_bytes
            if length(cache.rescaled) >= cache.max_entries || cache.rescaled_bytes + bytes > cache.max_bytes
                empty!(cache.rescaled)
                cache.rescaled_bytes = 0
            end
            cache.rescaled[key] = entry
            cache.rescaled_bytes += bytes
            if cache.buffer_bytes + cache.rescaled_bytes > cache.max_bytes ||
               length(cache.buffers) + length(cache.rescaled) > cache.max_entries
                empty!(cache.buffers)
                cache.buffer_bytes = 0
            end
        end
    end
    work = entry.work
    set_grid_data!(work, entry.input_grid)
    work.scales = field.scales
    work.current_layout = :g
    copyto!(entry.input_grid, source_grid)
    ensure_layout!(work, :c)
    set_grid_data!(work, entry.output_grid)
    work.scales = output_scales
    work.current_layout = :c
    return work
end

function _stage_scalar_field!(cache::NetCDFStagingCache, field::ScalarField, layout::Symbol;
                              scales=nothing)
    norm_layout = layout == :c ? :c : :g
    output_scales = scales === nothing ? field.scales : remedy_scales(field.dist, scales)
    key = (objectid(field), norm_layout, output_scales)
    if haskey(cache.cpu_cache, key)
        return cache.cpu_cache[key]
    end
    staged_field = field
    if norm_layout == :g && output_scales != field.scales
        staged_field = _refresh_scaled_output!(cache, field, output_scales)
    end
    ensure_layout!(staged_field, norm_layout)
    arr = norm_layout == :c ? get_coeff_data(staged_field) : get_grid_data(staged_field)
    # Coefficient data on a PencilArray lives on the PERMUTED PencilFFTs output
    # pencil (storage order ≠ logical order, and a different decomposed axis
    # than the grid pencil), while the task metadata (start/count/global_shape)
    # describes the grid convention — staging `parent()` here would write each
    # rank's slab transposed under wrong-axis offsets, silently scrambled on
    # merge whenever the local extents coincide. Refuse loudly until coeff
    # output gets permutation-aware metadata. (Non-pencil coeff storage — the
    # serial and GPU+MPI/TransposableField paths — is unaffected.)
    if norm_layout == :c && arr isa PencilArrays.PencilArray
        error("layout=\"c\" output of `$(field.name)` is not supported on the " *
              "distributed PencilArrays path: the coefficient pencil is permuted " *
              "and decomposed differently than the metadata assumes. Write " *
              "grid-space output instead, or gather coefficients manually.")
    end
    staged = _stage_cpu_array!(cache, key, arr)
    cache.cpu_cache[key] = staged
    return staged
end

"""
Convenience function to create NetCDF file handler (matching Tarang API)
Usage: handler = add_file_handler("snapshots", dist, vars, sim_dt=0.25, max_writes=50)
"""
function add_netcdf_handler(base_path::String, dist, vars; kwargs...)
    return NetCDFFileHandler(base_path, dist, vars; kwargs...)
end

# Export main functionality matching Tarang interface
export NetCDFFileHandler, add_netcdf_handler

"""
Tarang-style helper to create a NetCDF file handler.
Matches evaluator.add_file_handler(...) usage in Tarang.
"""
function add_file_handler(base_path::String, dist, vars; kwargs...)
    return NetCDFFileHandler(base_path, dist, vars; kwargs...)
end

# Namespace used to resolve STRING-expression tasks (e.g. add_task!(h, "u*u")).
# Defaults to the problem namespace, which already maps every problem variable by
# name plus all operators (lap, ∂x, integrate, …) — so the explicit `vars` Dict is
# only needed for names that are NOT problem variables (a field built outside the
# problem). For plain field-object tasks (add_task!(h, u)) the namespace is unused.
function _solver_output_namespace(solver::InitialValueSolver)
    p = solver.problem
    if p !== nothing && hasproperty(p, :namespace) && p.namespace !== nothing
        return p.namespace
    end
    return Dict{String, Any}()
end

function add_file_handler(base_path::String, solver::InitialValueSolver,
                          vars=_solver_output_namespace(solver); kwargs...)
    dist = if !isempty(solver.state)
        solver.state[1].dist
    else
        _first_problem_dist(solver.problem)
    end
    handler = NetCDFFileHandler(base_path, dist, vars; solver=solver, kwargs...)
    # Register the handler with the solver so `run!(solver; ...)` auto-processes
    # it every step — no manual `process!(handler)` in the loop required.
    attach_evaluator!(solver)
    ev = solver.evaluator
    if ev !== nothing && hasproperty(ev, :output_handlers) && !(handler in ev.output_handlers)
        push!(ev.output_handlers, handler)
    end
    return handler
end

function _first_problem_dist(problem::Problem)
    for var in problem.variables
        if isa(var, ScalarField)
            return var.dist
        elseif isa(var, VectorField)
            return var.components[1].dist
        elseif isa(var, TensorField)
            return var.components[1, 1].dist
        end
    end
    throw(ArgumentError("Cannot infer a Distributor from a problem with no field variables"))
end

"""
Alias without bang for Tarang-style task addition.
"""
function add_task(handler::NetCDFFileHandler, task; kwargs...)
    return add_task!(handler, task; kwargs...)
end

"""
Add a task that computes the mean over specified dimensions.

# Arguments
- `handler`: NetCDFFileHandler instance
- `field`: Field to compute mean of
- `dims`: Dimensions to average over (e.g., (:x, :y) or (1, 2))
- `name`: Optional name for the output variable

# Example
```julia
add_mean_task!(handler, u, dims=(:x, :y), name="u_mean_z")
```
"""
function add_mean_task!(handler::NetCDFFileHandler, field; dims=nothing, name=nothing, layout="g", scales=nothing)
    if name === nothing
        field_name = get_field_name(field)
        if dims !== nothing
            dims_str = join(string.(dims), "_")
            name = "$(field_name)_mean_$(dims_str)"
        else
            name = "$(field_name)_mean"
        end
    end

    # Create postprocess function for mean computation
    if dims === nothing
        # Global mean (MPI-aware: combines across ranks)
        postprocess = data -> [_global_mean_val(data, field)]
    else
        # Mean over specified dimensions (MPI-aware: reduce the replicated global array)
        dim_indices = resolve_dimension_indices(field, dims)
        postprocess = data -> dropdims(netcdf_mean(_global_grid_or_local(field, data), dims=dim_indices), dims=dim_indices)
    end

    return add_task!(handler, field; name=name, layout=layout, scales=scales, postprocess=postprocess)
end

"""
Add a task that extracts a slice of a field.

# Arguments
- `handler`: NetCDFFileHandler instance
- `field`: Field to slice
- `slices`: Dictionary or named tuple specifying slice positions
          e.g., Dict(:z => 0.5) or (z=0.5,) for midplane slice
- `name`: Optional name for the output variable

# Example
```julia
add_slice_task!(handler, u, slices=Dict(:z => 0.0), name="u_bottom")
add_slice_task!(handler, T, slices=(x=0.5, y=0.5), name="T_centerline")
```
"""
function add_slice_task!(handler::NetCDFFileHandler, field; slices=Dict(), dim=nothing, idx=nothing, name=nothing, layout="g", scales=nothing)
    if dim !== nothing && idx !== nothing
        name === nothing && (name = "$(get_field_name(field))_slice_dim$(dim)_idx$(idx)")
        slices = Dict(dim => idx)
    elseif name === nothing
        parts = ["$(k)=$(v)" for (k, v) in pairs(slices)]
        name = isempty(parts) ? get_field_name(field) : "$(get_field_name(field))_$(join(parts, "_"))"
    end

    operator = create_operator(field, handler.vars, handler.dist)
    domain = get_operator_domain(operator)["domain"]
    geometry = domain === nothing ? operator : domain
    selections = Dict(resolve_dimension_index(geometry, d) => value for (d, value) in pairs(slices))
    comm = _reduction_comm(geometry)
    add_task!(handler, operator; name, layout, scales)
    task = last(handler.tasks)
    shape, ranges = task["global_shape"], task["local_slices"]
    task["postprocess"] = data -> _slice_output_data(data, selections, shape, ranges, comm)
    return handler
end

"""
Add a task that computes a 1D profile (mean over all but one dimension).

# Arguments
- `handler`: NetCDFFileHandler instance
- `field`: Field to compute profile of
- `dim`: The dimension to keep (profile along this dimension)
- `name`: Optional name for the output variable

# Example
```julia
add_profile_task!(handler, u, dim=:z, name="u_profile_z")
```
"""
function add_profile_task!(handler::NetCDFFileHandler, field; dim=nothing, name=nothing, layout="g", scales=nothing)
    if dim === nothing
        throw(ArgumentError("Must specify 'dim' for profile task"))
    end

    if name === nothing
        field_name = get_field_name(field)
        name = "$(field_name)_profile_$(dim)"
    end

    # Create postprocess function for profile computation
    keep_dim = resolve_dimension_index(field, dim)

    # profile = mean over all dims except keep_dim. MPI-aware: reduce the replicated
    # global array (the kept dim may itself be distributed, but the result is global
    # + replicated so the postprocess write path is correct on every rank).
    postprocess = function(data)
        arr = _global_grid_or_local(field, data)
        ndims_data = ndims(arr)
        result = arr
        for d in ndims_data:-1:1
            if d != keep_dim
                result = dropdims(netcdf_mean(result, dims=d), dims=d)
            end
        end
        return result
    end

    return add_task!(handler, field; name=name, layout=layout, scales=scales, postprocess=postprocess)
end

"""
Add a task that computes the variance over specified dimensions.
"""
function add_variance_task!(handler::NetCDFFileHandler, field; dims=nothing, name=nothing)
    if name === nothing
        field_name = get_field_name(field)
        if dims !== nothing
            dims_str = join(string.(dims), "_")
            name = "$(field_name)_var_$(dims_str)"
        else
            name = "$(field_name)_var"
        end
    end

    if dims === nothing
        postprocess = data -> [_global_var_val(data, field)]   # MPI-aware global variance
    else
        dim_indices = resolve_dimension_indices(field, dims)
        postprocess = data -> dropdims(netcdf_var(_global_grid_or_local(field, data), dims=dim_indices), dims=dim_indices)
    end

    return add_task!(handler, field; name=name, postprocess=postprocess)
end

"""
Add a task that computes the RMS (root mean square) over specified dimensions.
"""
function add_rms_task!(handler::NetCDFFileHandler, field; dims=nothing, name=nothing)
    if name === nothing
        field_name = get_field_name(field)
        if dims !== nothing
            dims_str = join(string.(dims), "_")
            name = "$(field_name)_rms_$(dims_str)"
        else
            name = "$(field_name)_rms"
        end
    end

    if dims === nothing
        postprocess = data -> [_global_rms_val(data, field)]   # MPI-aware global RMS
    else
        dim_indices = resolve_dimension_indices(field, dims)
        postprocess = data -> sqrt.(dropdims(netcdf_mean(_global_grid_or_local(field, data) .^ 2, dims=dim_indices), dims=dim_indices))
    end

    return add_task!(handler, field; name=name, postprocess=postprocess)
end

"""
Add a task that computes min/max over the domain.
"""
function add_extrema_task!(handler::NetCDFFileHandler, field; name=nothing)
    field_name = get_field_name(field)

    # Add min task
    min_name = name !== nothing ? "$(name)_min" : "$(field_name)_min"
    add_task!(handler, field; name=min_name, postprocess=data -> [_global_extremum_val(data, field, MPI.MIN)])

    # Add max task
    max_name = name !== nothing ? "$(name)_max" : "$(field_name)_max"
    add_task!(handler, field; name=max_name, postprocess=data -> [_global_extremum_val(data, field, MPI.MAX)])

    return handler
end

# ── MPI-aware GLOBAL reductions ──────────────────────────────────────────────
# A task's `postprocess` runs on the field's LOCAL slab. Under MPI a whole-domain
# reduction (mean/variance/rms/min/max with dims=nothing) must combine across ranks,
# otherwise every rank writes only its slab's statistic. These reduce locally and, when
# the field is MPI-distributed, Allreduce across the field's communicator (serial →
# identical to the old local computation).

# Communicator for a field's data distribution, or `nothing` when not MPI-distributed.
function _reduction_comm(field)
    (hasproperty(field, :dist) && field.dist !== nothing) || return nothing
    dist = field.dist
    (MPI.Initialized() && hasproperty(dist, :size) && dist.size > 1) || return nothing
    return dist.comm
end

function _global_mean_val(data, field)
    ld = _local_reduction_data(data)
    s, n = _allreduce_moments((sum(ld), length(ld)), _reduction_comm(field))
    return s / n
end

# Local centered sums of squares combine with the parallel variance formula of
# Chan, Golub and LeVeque. Counts stay integral and one MPI reduction suffices.
struct _VarianceMoments{T,R}
    count::Int
    origin::T
    mean_offset::T
    squares::R
end

function Base.:+(a::_VarianceMoments{T,R}, b::_VarianceMoments{T,R}) where {T,R}
    a.count == 0 && return b
    b.count == 0 && return a
    count = a.count + b.count
    delta = (b.origin - a.origin) + (b.mean_offset - a.mean_offset)
    weight = R(b.count) / count
    return _VarianceMoments(count, a.origin, a.mean_offset + delta * weight,
                            a.squares + b.squares + abs2(delta) * (weight * a.count))
end

function _global_var_val(data, field)
    ld = _local_reduction_data(data)
    result_type = real(float(eltype(ld)))
    T = promote_type(float(eltype(ld)), Float64)
    R = real(T)
    n = length(ld)
    # Center before accumulating, including when a large offset nearly
    # exhausts the precision of the samples.
    origin = isempty(ld) ? zero(T) : T(first(ld))
    shift = n == 0 ? zero(T) : sum(x -> T(x) - origin, ld) / n
    squares = sum(x -> abs2((T(x) - origin) - shift), ld; init=zero(R))
    moments = _VarianceMoments(n, origin, shift, squares)
    comm = _reduction_comm(field)
    comm === nothing || (moments = MPI.Allreduce(moments, _moment_sum_op(), comm))
    return moments.count == 0 ? result_type(NaN) : result_type(moments.squares / max(1, moments.count - 1))
end

function _global_rms_val(data, field)
    ld = _local_reduction_data(data)
    s2, n = _allreduce_moments((sum(abs2, ld), length(ld)), _reduction_comm(field))
    return sqrt(s2 / n)
end

function _global_extremum_val(data, field, op)   # op = MPI.MIN or MPI.MAX
    v = (op === MPI.MIN) ? minimum(data) : maximum(data)
    comm = _reduction_comm(field)
    comm === nothing || (v = MPI.Allreduce(v, op, comm))
    return v
end

# PARTIAL reductions (mean/variance/rms over specific dims, and add_profile_task!) must
# reduce the WHOLE field, but a task's `postprocess` receives only the field's LOCAL slab.
# Reducing the local slab is wrong whenever the reduced axis is MPI-distributed. Postprocess
# results bypass the per-rank-slab NetCDF write (build_layout_metadata returns nothing for
# postprocess tasks) and every rank writes its result to the same location, so the result
# must be GLOBAL + REPLICATED. This returns exactly that: under MPI it allgathers the field's
# grid to a replicated global array (the same primitive integrate/average use); the partial
# reduction below then runs on the full global data on every rank. Serial → the local array.
function _global_grid_or_local(field, data)
    if hasproperty(field, :dist) && field.dist !== nothing &&
       MPI.Initialized() && hasproperty(field.dist, :size) && field.dist.size > 1
        gd = get_grid_data(field)
        if gd isa PencilArrays.PencilArray
            return _allgather_global_grid(gd, field.dist.comm)
        end
    end
    return data
end

# ============================================================================
# Helper functions
# ============================================================================

"""
Get field name from various field types.
"""
function get_field_name(field)
    if isa(field, ScalarField)
        return field.name
    elseif isa(field, VectorField)
        return field.name
    elseif isa(field, TensorField)
        return field.name
    elseif isa(field, Dict) && haskey(field, "name")
        return field["name"]
    elseif isa(field, AbstractString)
        return field
    else
        return "field"
    end
end

"""
Resolve dimension specification to index.
Handles both symbolic (:x, :y, :z) and integer specifications.

Note: Time dimension (:t) is not valid for spatial operations on field data.
Time is handled separately as the unlimited record dimension in NetCDF.
"""
function resolve_dimension_index(field, dim)
    if isa(dim, Integer)
        if dim < 1
            throw(ArgumentError("Dimension index must be >= 1, got $dim"))
        end
        return dim
    elseif isa(dim, Symbol)
        # Time dimension is not valid for spatial operations
        if dim == :t
            throw(ArgumentError(
                "Time dimension :t is not valid for spatial operations. " *
                "Time is handled separately as the NetCDF record dimension. " *
                "Use :x, :y, or :z for spatial dimensions."
            ))
        end

        # Resolve against the field's ACTUAL axis order first. Coordinate names are
        # arbitrary user strings, so the x=1/y=2/z=3 table must NOT take precedence over a
        # field whose axes are e.g. (z, x): the operator path (integrate.jl)
        # resolves via basis.meta.element_label, and these task helpers must match it, or
        # they silently reduce the WRONG axis (out-of-range dims are a silent no-op).
        idx = get_dimension_index_from_field(field, dim)
        if idx !== nothing
            return idx
        end
        # Last-resort positional default only when no field coordinate matches.
        dim_map = Dict(:x => 1, :y => 2, :z => 3)
        if haskey(dim_map, dim)
            return dim_map[dim]
        end
        throw(ArgumentError("Cannot resolve dimension :$dim against the field's coordinates"))
    else
        throw(ArgumentError("Unsupported dimension specification: $dim"))
    end
end

"""
Resolve multiple dimension specifications to indices.
"""
function resolve_dimension_indices(field, dims)
    if isa(dims, Tuple) || isa(dims, Vector)
        return Tuple(resolve_dimension_index(field, d) for d in dims)
    else
        return (resolve_dimension_index(field, dims),)
    end
end

"""
Get dimension index from field's domain information.
"""
function get_dimension_index_from_field(field, dim_symbol)
    if hasproperty(field, :bases)
        # Match against each basis's coordinate label. Use basis.meta.element_label —
        # the SAME attribute the operator path (integrate.jl) resolves on —
        # not basis.coord.name (which the previous broken fallback used).
        for (i, basis) in enumerate(field.bases)
            if hasproperty(basis, :meta) && Symbol(basis.meta.element_label) == dim_symbol
                return i
            end
        end
    end
    return nothing   # no matching coordinate → caller applies a positional fallback
end

# Spatial axes follow any vector/tensor component axes in the staged array.
# Slice positions are global even when only part of the plane is on this rank.
function _slice_output_data(data, selections, shape, ranges, comm)
    isempty(selections) && return data
    components = ndims(data) - length(shape)
    if comm === nothing
        # A field transformed on a scaled grid can retain that grid's whole
        # spectrum. The staged serial buffer owns every represented mode.
        shape = size(data)[components+1:end]
        ranges = axes(data)[components+1:end]
    end
    indices = Union{Int,Colon}[Colon() for _ in 1:ndims(data)]
    owns_slice = true
    for (axis, value) in selections
        1 <= axis <= length(shape) || throw(ArgumentError("Invalid spatial slice axis $axis"))
        n = shape[axis]
        index = if value isa Integer
            value
        elseif value isa AbstractFloat
            clamp(round(Int, value * (n - 1)) + 1, 1, n)
        else
            throw(ArgumentError("Invalid slice position $value"))
        end
        1 <= index <= n || throw(BoundsError(1:n, index))
        owns_slice &= index in ranges[axis]
        indices[components + axis] = index - first(ranges[axis]) + 1
    end

    if comm === nothing
        result = data[indices...]
        return result isa Number ? [result] : result
    end
    # Each output index has a unique owner. Reduce just the requested slice.
    shape_with_components = (size(data)[1:components]..., shape...)
    ranges_with_components = (axes(data)[1:components]..., ranges...)
    kept = findall(i -> i isa Colon, indices)
    result = zeros(eltype(data), Tuple(shape_with_components[i] for i in kept))
    if owns_slice
        target = view(result, (ranges_with_components[i] for i in kept)...)
        target .= view(data, indices...)
    end
    MPI.Allreduce!(result, +, comm)
    return isempty(kept) ? [result[]] : result
end

"""
Close handler and finalize all files.

Writes final metadata attributes to the current NetCDF file.
Also clears the internal variable-creation cache.

Note: NetCDF.jl's filename-based API (nccreate, ncwrite, ncread, ncputatt)
opens and closes the underlying file descriptor on each call, so there is
no persistent file handle to release here. This method exists to flush
final metadata and reset handler state.
"""
function close!(handler::NetCDFFileHandler)
    # Update global attributes with final write count
    try
        filename = current_file(handler)
        if isfile(filename)
            # ncputatt expects (filename, varname, Dict)
            final_attrs = Dict{String, Any}(
                "writes" => handler.file_write_num,
                "total_writes" => handler.total_write_num,
                "closed" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
            )
            ncputatt(filename, "global", final_attrs)
        end
    catch e
        @warn "Failed to update final attributes" exception=e
    end

    # Clear the variable-creation cache so it does not carry over
    empty!(handler._created_vars)
    empty!(handler._staging_cache)

    return nothing
end

"""
    Base.close(handler::NetCDFFileHandler)

Standard `close` interface for NetCDFFileHandler, enabling `close(handler)`
and use as a finalizer. Delegates to `close!`.
"""
Base.close(handler::NetCDFFileHandler) = close!(handler)

"""
Get list of all output files created by this handler.
"""
function get_output_files(handler::NetCDFFileHandler)
    files = String[]

    for set_num in 1:handler.set_num
        set_name = "$(handler.name)_s$(set_num)"
        set_path = joinpath(output_root(handler), set_name)

        if isdir(set_path)
            for f in readdir(set_path, join=true)
                if endswith(f, ".nc")
                    push!(files, f)
                end
            end
        end
    end

    return files
end

"""
Get metadata about the handler's output.
"""
function get_handler_info(handler::NetCDFFileHandler)
    return Dict(
        "name" => handler.name,
        "base_path" => handler.base_path,
        "set_num" => handler.set_num,
        "total_writes" => handler.total_write_num,
        "file_writes" => handler.file_write_num,
        "max_writes" => handler.max_writes,
        "precision" => string(handler.precision),
        "parallel" => handler.parallel,
        "num_tasks" => length(handler.tasks),
        "task_names" => [t["name"] for t in handler.tasks],
        "mpi_size" => handler.size,
        "mpi_rank" => handler.rank
    )
end

"""
Reset handler for a new simulation run.
"""
function reset!(handler::NetCDFFileHandler; keep_tasks::Bool=true)
    # Finalize current file before resetting
    close!(handler)

    handler.set_num = 1
    handler.total_write_num = 0
    handler.file_write_num = 0
    handler.last_sim_div = -1
    handler.last_wall_div = -1
    handler.last_iteration = -1
    handler.last_sim_time = -Inf
    handler.last_wall_time = 0.0
    handler.wall_time_offset = 0.0
    handler.skip_replayed_records = false
    empty!(handler._created_vars)

    if !keep_tasks
        empty!(handler.tasks)
    end

    return handler
end

# ============================================================================
# Statistics helpers (using Base.mean would require Statistics)
# ============================================================================

# Simple mean implementation to avoid dependency
function netcdf_mean(x; dims=nothing)
    if dims === nothing
        return sum(x) / length(x)
    else
        # Compute the number of elements being averaged over
        dim_sizes = isa(dims, Integer) ? size(x, dims) : prod(size(x, d) for d in dims)
        return sum(x, dims=dims) ./ dim_sizes
    end
end

# Simple variance implementation
function netcdf_var(x; dims=nothing)
    if dims === nothing
        m = netcdf_mean(x)
        return sum((x .- m) .^ 2) / max(1, length(x) - 1)
    else
        m = netcdf_mean(x, dims=dims)
        # Compute the number of elements being averaged over
        n = isa(dims, Integer) ? size(x, dims) : prod(size(x, d) for d in dims)
        return sum((x .- m) .^ 2, dims=dims) ./ max(1, n - 1)
    end
end

# ============================================================================
# Exports
# ============================================================================

export add_file_handler, add_task
export add_task!, check_schedule, process!, close!
export current_path, current_file, create_current_file!
export add_mean_task!, add_slice_task!, add_profile_task!
export add_variance_task!, add_rms_task!, add_extrema_task!
export get_output_files, get_handler_info, reset!, group_ncread

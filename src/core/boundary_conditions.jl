"""
Boundary condition entrypoint and runtime refresh for Tarang.jl.

The parsed BC representations, manager state, and cache storage live in
`boundary_conditions/types.jl`. Constructor and manager setup helpers live in
`boundary_conditions/construction.jl`. This file keeps cache helpers, equation
conversion, dynamic value evaluation, and refresh of `problem.equation_data`.

Read this file alongside `stepping.jl` and `step_subproblem_rk.jl`:
the solver refreshes dynamic BCs once per step, while the subproblem RK path
refreshes them again at each stage time to preserve stage-order accuracy.
"""

# LinearAlgebra, SparseArrays already in Tarang.jl

# GPU support: This module works with both CPU and GPU arrays.
# - Expression evaluation uses broadcast() which handles GPU arrays automatically
# - Cached BC values may be AbstractArray on either CPU or GPU
# - When coordinate arrays (x, y, z grids) are on GPU, results are on GPU

include("boundary_conditions/types.jl")
include("boundary_conditions/construction.jl")

@inline _bc_time_key(bc_index::Int, current_time::Real) = (bc_index, Float64(current_time))
@inline _bc_spatial_key(bc_index::Int, current_time::Real, coordinates::Dict) =
    (bc_index, Float64(current_time), hash((coordinates, Float64(current_time))))

function _clear_time_bc_cache!(cache::BCCacheStore)
    empty!(cache.time_values)
    empty!(cache.time_robin_values)
    return cache
end

function _clear_spatial_bc_cache!(cache::BCCacheStore)
    empty!(cache.spatial_values)
    empty!(cache.spatial_robin_values)
    return cache
end

function _store_time_bc_value!(cache::BCCacheStore, bc_index::Int, current_time::Real, value)
    cache.time_values[_bc_time_key(bc_index, current_time)] = value
    return value
end

function _store_time_bc_value!(cache::BCCacheStore, bc_index::Int, current_time::Real,
                               alpha, beta, value)
    robin = BCRobinCacheValue(alpha, beta, value)
    cache.time_robin_values[_bc_time_key(bc_index, current_time)] = robin
    return robin
end

function _store_spatial_bc_value!(cache::BCCacheStore, bc_index::Int, current_time::Real,
                                  coordinates::Dict, value)
    cache.spatial_values[_bc_spatial_key(bc_index, current_time, coordinates)] = value
    return value
end

function _store_spatial_bc_value!(cache::BCCacheStore, bc_index::Int, current_time::Real,
                                  coordinates::Dict, alpha, beta, value)
    robin = BCRobinCacheValue(alpha, beta, value)
    cache.spatial_robin_values[_bc_spatial_key(bc_index, current_time, coordinates)] = robin
    return robin
end

function _get_time_bc_value(cache::BCCacheStore, bc::AbstractBoundaryCondition,
                            bc_index::Int, current_time::Real)
    key = _bc_time_key(bc_index, current_time)
    if isa(bc, RobinBC)
        robin = get(cache.time_robin_values, key, nothing)
        robin === nothing && return nothing
        return (robin.alpha, robin.beta, robin.value)
    end
    return get(cache.time_values, key, nothing)
end

function _get_spatial_bc_value(cache::BCCacheStore, bc::AbstractBoundaryCondition,
                               bc_index::Int, current_time::Real, coordinates::Dict)
    key = _bc_spatial_key(bc_index, current_time, coordinates)
    if isa(bc, RobinBC)
        robin = get(cache.spatial_robin_values, key, nothing)
        robin === nothing && return nothing
        return (robin.alpha, robin.beta, robin.value)
    end
    return get(cache.spatial_values, key, nothing)
end

# BC to equation conversion
function _bc_value_to_string(value)
    if isa(value, String)
        return value
    elseif isa(value, FieldReference)
        if isa(value.expression, String)
            return value.expression
        elseif isa(value.expression, Function)
            return _bc_value_to_string(value.expression)
        else
            return value.name
        end
    elseif isa(value, Function)
        return string(Base.nameof(value))
    else
        return string(value)
    end
end

function _bc_derivative_str(field::String, coordinate::String, order::Int)
    if order == 1
        return "d($field, $coordinate)"
    end
    return "d($field, $coordinate, $order)"
end

"""Convert Dirichlet BC to equation string"""
function bc_to_equation(manager::BoundaryConditionManager, bc::DirichletBC)
    pos_str = isa(bc.position, String) ? bc.position : string(bc.position)
    val_str = _bc_value_to_string(bc.value)
    
    equation = "$(bc.field)($(bc.coordinate)=$pos_str) = $val_str"
    
    if bc.tau_field !== nothing
        # Include tau term in the equation
        equation = "$equation  # tau: $(bc.tau_field)"
    end
    
    return equation
end

"""Convert Neumann BC to equation string"""
function bc_to_equation(manager::BoundaryConditionManager, bc::NeumannBC)
    pos_str = isa(bc.position, String) ? bc.position : string(bc.position)
    val_str = _bc_value_to_string(bc.value)
    
    # Create derivative notation
    deriv = _bc_derivative_str(bc.field, bc.coordinate, bc.derivative_order)
    
    equation = "$deriv($(bc.coordinate)=$pos_str) = $val_str"
    
    if bc.tau_field !== nothing
        equation = "$equation  # tau: $(bc.tau_field)"
    end
    
    return equation
end

"""Convert Robin BC to equation string"""
function bc_to_equation(manager::BoundaryConditionManager, bc::RobinBC)
    pos_str = isa(bc.position, String) ? bc.position : string(bc.position)
    alpha_str = _bc_value_to_string(bc.alpha)
    beta_str = _bc_value_to_string(bc.beta)
    val_str = _bc_value_to_string(bc.value)
    
    deriv = _bc_derivative_str(bc.field, bc.coordinate, 1)
    equation = "($(alpha_str))*$(bc.field)($(bc.coordinate)=$pos_str) + " *
               "($(beta_str))*$(deriv)($(bc.coordinate)=$pos_str) = $val_str"
    
    if bc.tau_field !== nothing
        equation = "$equation  # tau: $(bc.tau_field)"
    end
    
    return equation
end

"""Convert stress-free BC to equations"""
function bc_to_equation(manager::BoundaryConditionManager, bc::StressFreeBC)
    pos_str = isa(bc.position, String) ? bc.position : string(bc.position)

    component_coordinates = _stress_free_component_coordinates(manager, bc)
    normal_index = findfirst(==(bc.coordinate), component_coordinates)
    normal_index === nothing && throw(ArgumentError(
        "Stress-free normal coordinate '$(bc.coordinate)' not found in component coordinates " *
        "$(component_coordinates)"
    ))

    equations = String[]
    normal_component = "component($(bc.velocity_field), $normal_index)"
    push!(equations, "$normal_component($(bc.coordinate)=$pos_str) = 0")

    for (component_index, _) in enumerate(component_coordinates)
        component_index == normal_index && continue
        tangent_component = "component($(bc.velocity_field), $component_index)"
        derivative = _bc_derivative_str(tangent_component, bc.coordinate, 1)
        push!(equations, "$derivative($(bc.coordinate)=$pos_str) = 0")
    end

    return equations
end

function _stress_free_component_coordinates(manager::BoundaryConditionManager, bc::StressFreeBC)
    if !isempty(bc.component_coordinates)
        return bc.component_coordinates
    end

    if haskey(manager.coordinate_info, "coordinates")
        coordinates = manager.coordinate_info["coordinates"]
        labels = [_bc_coordinate_label(coord) for coord in coordinates]
        if bc.coordinate in labels
            return labels
        end
    end

    throw(ArgumentError(
        "StressFreeBC for '$(bc.velocity_field)' requires component coordinates. " *
        "Pass component_coordinates=[...] to stress_free_bc or register coordinate info on the manager."
    ))
end

function _bc_coordinate_label(coord)
    coord isa String && return coord
    coord isa Symbol && return string(coord)
    hasfield(typeof(coord), :name) && return string(getfield(coord, :name))
    return string(coord)
end

"""Convert custom BC to equation string"""
function bc_to_equation(manager::BoundaryConditionManager, bc::CustomBC)
    return bc.expression
end

# Problem integration
"""Apply all boundary conditions to problem"""
function apply_boundary_conditions!(manager::BoundaryConditionManager, problem)
    
    equations_added = String[]
    
    for bc in manager.conditions
        if isa(bc, PeriodicBC)
            # Periodic BCs are enforced by the Fourier basis (inherently periodic
            # spectral representation) — no equation needed.
            continue
        elseif isa(bc, StressFreeBC)
            # Stress-free BCs generate multiple equations
            eqs = bc_to_equation(manager, bc)
            for eq in eqs
                add_equation!(problem, eq)
                push!(equations_added, eq)
            end
        else
            # Other BCs generate single equation
            eq = bc_to_equation(manager, bc)
            add_equation!(problem, eq)
            push!(equations_added, eq)
        end
    end
    
    return equations_added
end

"""Validate boundary conditions for consistency and completeness"""
function validate_boundary_conditions(manager::BoundaryConditionManager, problem)
    
    warnings = String[]
    errors = String[]
    
    # Check for required tau fields
    for bc in manager.conditions
        tau_needed = false
        tau_field = nothing
        
        if isa(bc, DirichletBC)
            tau_needed = true
            tau_field = bc.tau_field
        elseif isa(bc, NeumannBC)
            tau_needed = true
            tau_field = bc.tau_field
        elseif isa(bc, RobinBC)
            tau_needed = true
            tau_field = bc.tau_field
        end
        
        if tau_needed && tau_field === nothing
            # This is informational - tau fields are optional for simple problems
            @debug "Boundary condition for $(bc.field) does not have tau field (optional for simple problems)"
        elseif tau_needed && tau_field !== nothing && get_tau_field(manager, tau_field) === nothing
            push!(errors, "Tau field $tau_field not registered")
        end
    end

    # Check for coordinate consistency
    field_coords = Dict{String, Set{String}}()
    for bc in manager.conditions
        field_name = ""
        coord = ""
        
        if isa(bc, DirichletBC)
            field_name = bc.field
            coord = bc.coordinate
        elseif isa(bc, NeumannBC)
            field_name = bc.field
            coord = bc.coordinate
        elseif isa(bc, RobinBC)
            field_name = bc.field
            coord = bc.coordinate
        elseif isa(bc, StressFreeBC)
            field_name = bc.velocity_field
            coord = bc.coordinate
        end
        
        if field_name != "" && coord != ""
            if !haskey(field_coords, field_name)
                field_coords[field_name] = Set{String}()
            end
            push!(field_coords[field_name], coord)
        end
    end
    
    # Report validation results
    if !isempty(warnings)
        @warn "Boundary condition warnings:\n" * join(warnings, "\n")
    end
    
    if !isempty(errors)
        throw(ArgumentError("Boundary condition errors:\n" * join(errors, "\n")))
    end
    
    return true
end

# Utility functions
"""Get count of boundary conditions by type"""
function get_bc_count_by_type(manager::BoundaryConditionManager)
    counts = Dict{String, Int}()
    
    for bc in manager.conditions
        bc_type = string(typeof(bc))
        counts[bc_type] = get(counts, bc_type, 0) + 1
    end
    
    return counts
end

"""Get list of required tau field names"""
function get_required_tau_fields(manager::BoundaryConditionManager)
    tau_fields = String[]
    
    for bc in manager.conditions
        if isa(bc, DirichletBC) && bc.tau_field !== nothing
            push!(tau_fields, bc.tau_field)
        elseif isa(bc, NeumannBC) && bc.tau_field !== nothing
            push!(tau_fields, bc.tau_field)
        elseif isa(bc, RobinBC) && bc.tau_field !== nothing
            push!(tau_fields, bc.tau_field)
        elseif isa(bc, StressFreeBC)
            append!(tau_fields, bc.tau_fields)
        elseif isa(bc, CustomBC)
            append!(tau_fields, bc.tau_fields)
        end
    end
    
    return unique(tau_fields)
end

# Time and space dependency management
"""Set the time variable for time-dependent boundary conditions"""
function set_time_variable!(manager::BoundaryConditionManager, time_var::String, time_field=nothing)
    manager.time_variable = time_var
    if time_field !== nothing
        manager.coordinate_fields[time_var] = time_field
    end
    return manager
end

"""Add spatial coordinate field for space-dependent boundary conditions"""
function add_coordinate_field!(manager::BoundaryConditionManager, coord_name::String, field)
    delete!(manager.generated_coordinates, coord_name)
    manager.coordinate_fields[coord_name] = field
    return manager
end

"""Evaluate boundary condition value at current time and spatial coordinates"""
function evaluate_bc_value(manager::BoundaryConditionManager, bc, current_time=0.0, coords=Dict())
    bc isa Union{DirichletBC, NeumannBC, RobinBC} || return nothing
    # Expressions on a boundary use the wall position for its normal coordinate.
    # Leave the shared coordinate grids intact: other walls may use a different
    # position, and their cached values still refer to these original grids.
    boundary_coords = Dict{String,Any}(string(key) => value for (key, value) in coords)
    position = bc.position isa Real ? bc.position :
        _safe_eval_math_expr(bc.position, manager.namespace)
    boundary_coords[bc.coordinate] = position
    # Callbacks historically accept the supplied tangential coordinates. Do not
    # add an argument when the caller deliberately omitted the normal axis.
    callback_coords = haskey(boundary_coords, bc.coordinate) &&
                      any(key -> string(key) == bc.coordinate, keys(coords)) ? boundary_coords : coords
    evaluate_value(value) = evaluate_expression(value, current_time, boundary_coords;
        parameters=manager.namespace, callback_coords)

    if isa(bc, DirichletBC)
        value = bc.value
    elseif isa(bc, NeumannBC)
        value = bc.value
    elseif isa(bc, RobinBC)
        # For Robin BCs, evaluate all components
        alpha = evaluate_value(bc.alpha)
        beta = evaluate_value(bc.beta)
        val = evaluate_value(bc.value)
        
        # Update performance statistics
        manager.performance_stats.total_evaluations += 3
        
        return (alpha, beta, val)
    else
        return nothing
    end
    
    result = evaluate_value(value)
    
    # Update performance statistics
    manager.performance_stats.total_evaluations += 1
    
    return result
end

"""
    evaluate_expression(expr, current_time=0.0, coords=Dict())

Evaluate a boundary condition expression with current time and coordinates.

Supports:
- Numeric values (returned as-is)
- String expressions with mathematical functions and variables
- Function objects
- TimeDependentValue and TimeSpaceDependentValue wrappers

String expressions can contain:
- Variables: t (time), x, y, z, r, θ, φ (coordinates)
- Constants: pi, π, e
- Functions: sin, cos, tan, exp, log, sqrt, abs, sinh, cosh, tanh
- Operators: +, -, *, /, ^, ()

Examples:
- "sin(2*pi*t)" - time-dependent sinusoid
- "exp(-t)*cos(x)" - exponentially decaying spatial cosine
- "x^2 + y^2" - spatial quadratic
- "sin(t)*sin(pi*x)*sin(pi*y)" - product of temporal and spatial modes
"""
function evaluate_expression(expr, current_time=0.0, coords=Dict(); parameters=nothing, callback_coords=coords)
    if isa(expr, Real)
        return expr
    elseif isa(expr, String)
        return _evaluate_string_expression(expr, current_time, coords; parameters)
    elseif isa(expr, Function)
        return _evaluate_function_expression(expr, current_time, callback_coords)
    elseif isa(expr, FieldReference)
        return evaluate_expression(expr.expression, current_time, coords; parameters, callback_coords)
    elseif isa(expr, TimeDependentValue) || isa(expr, TimeSpaceDependentValue)
        if expr.function_obj !== nothing
            names = expr isa TimeSpaceDependentValue && !isempty(expr.space_coordinates) ?
                    expr.space_coordinates : nothing
            return _evaluate_function_expression(expr.function_obj, current_time, callback_coords; coordinate_names=names)
        else
            return evaluate_expression(expr.expression, current_time, coords; parameters, callback_coords)
        end
    elseif isa(expr, SpaceDependentValue)
        if expr.function_obj !== nothing
            names = isempty(expr.coordinates) ? nothing : expr.coordinates
            return _evaluate_space_function_expression(expr.function_obj, callback_coords;
                                                       coordinate_names=names)
        else
            return evaluate_expression(expr.expression, current_time, coords; parameters, callback_coords)
        end
    end

    return expr
end

"""
Evaluate a string expression by substituting variables and parsing.
Uses Julia's Meta.parse for safe expression evaluation.
"""
function _evaluate_string_expression(expr::String, current_time, coords; parameters=nothing)
    # Handle simple constant cases first
    stripped = strip(expr)
    if stripped == "0" || stripped == "0.0"
        return 0.0
    elseif stripped == "1" || stripped == "1.0"
        return 1.0
    elseif stripped == "-1" || stripped == "-1.0"
        return -1.0
    end

    # Try to parse as a simple number
    # `tryparse` returns nothing rather than throwing, so a symbolic BC value falls
    # through to expression parsing with no handler that could mask a real fault.
    let simple = tryparse(Float64, stripped)
        simple === nothing || return simple
    end

    # Build variable substitution dictionary
    vars = Dict{String, Any}()
    if parameters !== nothing
        for (key, val) in parameters
            val isa Union{Number,AbstractArray} && (vars[string(key)] = val)
        end
    end
    vars["pi"] = Float64(π)
    vars["π"] = Float64(π)
    vars["e"] = Float64(ℯ)

    # Add coordinate values
    for (key, val) in coords
        if isa(val, Real)
            vars[string(key)] = Float64(val)
        elseif isa(val, AbstractArray)
            # For array-valued coordinates, we'll need special handling
            vars[string(key)] = val
        end
    end
    # Simulation time and coordinates take precedence over registered parameters.
    vars["t"] = Float64(current_time)

    # Check if all required variables are present
    # Build the expression with variable substitution
    try
        result = _safe_eval_math_expr(expr, vars)
        return result
    catch e
        @warn "BC expression evaluation failed for '$expr': $e" maxlog=5
        return expr
    end
end

# These immutable plans contain syntax and whitelisted functions only. They never
# retain a coordinate array, parameter dictionary, time, or evaluated BC value.
# A bounded, locked cache also serves direct evaluate_expression calls that do
# not belong to a BoundaryConditionManager, without growing with generated input.
struct _BCExpressionVariable
    name::String
end
struct _BCExpressionCall{F, A<:Tuple}
    func::F
    args::A
end
struct _BCExpressionBlock{A<:Tuple}
    args::A
end

const _BC_SAFE_FUNCTIONS = (
    sin=sin, cos=cos, tan=tan, sinh=sinh, cosh=cosh, tanh=tanh,
    asin=asin, acos=acos, atan=atan, exp=exp, log=log, log10=log10,
    log2=log2, sqrt=sqrt, abs=abs, sign=sign, floor=floor, ceil=ceil,
    round=round, rem=rem, min=min, max=max, mod=mod,
)
const _BC_EXPRESSION_CACHE = Dict{String, Any}()
const _BC_EXPRESSION_CACHE_LOCK = ReentrantLock()
const _BC_EXPRESSION_CACHE_CAPACITY = 256

function _bc_safe_function(name)
    if name isa Symbol && haskey(_BC_SAFE_FUNCTIONS, name)
        return getproperty(_BC_SAFE_FUNCTIONS, name)
    end
    name === :+ && return +
    name === :- && return -
    name === :* && return *
    name === :/ && return /
    name === :^ && return ^
    name === :% && return rem
    throw(ArgumentError("Function not allowed: $name"))
end

"""Validate parsed syntax and convert it to an immutable evaluation plan."""
function _build_bc_expression(node)
    if node isa Number
        return Float64(node)
    elseif node isa Symbol
        return _BCExpressionVariable(string(node))
    elseif node isa Expr
        if node.head == :call
            func = _bc_safe_function(node.args[1])
            args = Tuple(_build_bc_expression(arg) for arg in node.args[2:end])
            return _BCExpressionCall(func, args)
        elseif node.head == :block
            args = Tuple(_build_bc_expression(arg) for arg in node.args if !(arg isa LineNumberNode))
            return _BCExpressionBlock(args)
        elseif node.head == :(=)
            throw(ArgumentError("Assignment not allowed in expressions"))
        end
        throw(ArgumentError("Expression type not allowed: $(node.head)"))
    elseif node isa LineNumberNode
        return nothing
    end
    throw(ArgumentError("Unsupported node type: $(typeof(node))"))
end

function _cached_bc_expression(expr::String)
    lock(_BC_EXPRESSION_CACHE_LOCK) do
        haskey(_BC_EXPRESSION_CACHE, expr) && return _BC_EXPRESSION_CACHE[expr]
        plan = _build_bc_expression(Meta.parse(expr))
        length(_BC_EXPRESSION_CACHE) >= _BC_EXPRESSION_CACHE_CAPACITY && empty!(_BC_EXPRESSION_CACHE)
        _BC_EXPRESSION_CACHE[expr] = plan
        return plan
    end
end

"""
Safely evaluate a mathematical expression with current variable substitutions.
Only validated syntax is cached; calls never reuse values from earlier inputs.
"""
function _safe_eval_math_expr(expr_str::String, vars::Dict{String, T}) where T
    return _eval_bc_expression(_cached_bc_expression(expr_str), vars)
end

_eval_bc_expression(node::Number, vars) = node
_eval_bc_expression(::Nothing, vars) = nothing
function _eval_bc_expression(node::_BCExpressionVariable, vars)
    name = node.name
    if haskey(vars, name)
        return vars[name]
    elseif name == "pi" || name == "π"
        return Float64(π)
    elseif name == "e" || name == "ℯ"
        return Float64(ℯ)
    end
    throw(ArgumentError("Unknown variable: $name"))
end
function _eval_bc_expression(node::_BCExpressionCall, vars)
    args = map(arg -> _eval_bc_expression(arg, vars), node.args)
    return _apply_safe_function(node.func, args)
end
function _eval_bc_expression(node::_BCExpressionBlock, vars)
    result = nothing
    for arg in node.args
        result = _eval_bc_expression(arg, vars)
    end
    return result
end

function _apply_safe_function(func::Function, args::Union{Tuple, AbstractVector})
    if any(arg -> arg isa AbstractArray, args)
        return broadcast(func, args...)
    end
    return func(args...)
end

_apply_safe_operator(op::Function, args::Union{Tuple, AbstractVector}) = _apply_safe_function(op, args)

"""
Evaluate a function expression with appropriate arguments.
"""
function _coord_value(coords, name::String)
    if haskey(coords, name)
        return coords[name]
    end
    sym = Symbol(name)
    return haskey(coords, sym) ? coords[sym] : nothing
end

"""
    _is_signature_mismatch(e, func, nargs) -> Bool

True when `e` is a `MethodError` raised by dispatch on `func` itself for a call with `nargs`
arguments — i.e. the candidate signature simply does not exist, so the next one may be tried.

Any other exception, including a `MethodError` raised *inside* the body, is a real failure.
Callbacks must never have their errors mistaken for a wrong argument count: that turns a typo
or a `BoundsError` into a silent degradation to a shorter (wrong) call.
"""
_is_signature_mismatch(e, func, nargs::Int) =
    e isa MethodError && e.f === func && length(e.args) == nargs

"""Try callback signatures in order without catching errors raised inside a callback body."""
function _try_callback_candidates(func::Function, candidates)
    for candidate in candidates
        applicable(func, candidate...) || continue
        return true, func(candidate...)
    end
    return false, nothing
end

function _callback_coordinate_args(coords, coordinate_names=nothing)
    if coordinate_names !== nothing
        return Tuple(map(coordinate_names) do name
            value = _coord_value(coords, String(name))
            value === nothing && throw(ArgumentError("Boundary callback coordinate '$name' is unavailable"))
            value
        end)
    end

    # Preserve coordinate order even for domains such as (x,z), (y,z), or z alone.
    # Dictionary iteration order does not determine positional callback arguments.
    x = _coord_value(coords, "x")
    y = _coord_value(coords, "y")
    z = _coord_value(coords, "z")
    if x !== nothing || y !== nothing
        return Tuple(value for value in (x, y, z) if value !== nothing)
    end
    r = _coord_value(coords, "r")
    theta = something(_coord_value(coords, "θ"), _coord_value(coords, "theta"), missing)
    phi = something(_coord_value(coords, "φ"), _coord_value(coords, "phi"), missing)
    # An axial z also occurs in cylindrical domains. Include it after the radial
    # coordinates instead of mistaking it for a one-dimensional Cartesian domain.
    return Tuple(value for value in (r, theta, phi, z) if value !== nothing && value !== missing)
end

function _evaluate_function_expression(func::Function, current_time, coords; coordinate_names=nothing)
    coordinate_args = _callback_coordinate_args(coords, coordinate_names)
    args = (current_time, coordinate_args...)
    # Speculative probe of the container convention `func(t, coords)`. This one probe must
    # stay permissive: a two-argument callback written as `func(t, x)` is indistinguishable
    # from `func(t, coords)` by dispatch, so it gets *called* here with the coordinate
    # container and can fail from inside its own body. Preserve that first failure: if no
    # coordinate-style signature is applicable below, it is the callback's real error.
    try
        return func(current_time, coords)
    catch e
        @debug "BC callback did not accept the (time, coords) form" exception = e

        x = _coord_value(coords, "x")
        y = _coord_value(coords, "y")
        z = _coord_value(coords, "z")
        r = _coord_value(coords, "r")
        theta = _coord_value(coords, "θ")
        if theta === nothing
            theta = _coord_value(coords, "theta")
        end
        phi = _coord_value(coords, "φ")
        if phi === nothing
            phi = _coord_value(coords, "phi")
        end

        legacy_args = if x !== nothing && y !== nothing && z !== nothing
            (current_time, x, y, z)
        elseif x !== nothing && y !== nothing
            (current_time, x, y)
        elseif r !== nothing && theta !== nothing && phi !== nothing
            (current_time, r, theta, phi)
        elseif r !== nothing && theta !== nothing
            (current_time, r, theta)
        elseif x !== nothing
            (current_time, x)
        else
            (current_time,)
        end

        candidates = coordinate_names === nothing ?
            (args, legacy_args, (current_time,), ()) : (args, (current_time,), ())
        matched, value = _try_callback_candidates(func, candidates)
        matched && return value

        # The container call entered the callback body but no alternative signature
        # applies, so retain the exact exception object and its original backtrace.
        _is_signature_mismatch(e, func, 2) || rethrow()
    end

    throw(ArgumentError(
        "Time-dependent boundary condition callback accepts none of the supported " *
        "signatures. Tried (time, coords), $(length(args))-argument (time, coordinates...), " *
        "(time,) and (). Define a method for one of these."))
end

function _evaluate_space_function_expression(func::Function, coords; coordinate_names=nothing)
    args = _callback_coordinate_args(coords, coordinate_names)
    # Speculative probe of the container convention `func(coords)`; see the note in
    # `_evaluate_function_expression`. Preserve its failure unless a coordinate-style
    # signature is actually applicable.
    try
        return func(coords)
    catch e
        @debug "BC callback did not accept the (coords,) form" exception = e

        x = _coord_value(coords, "x")
        y = _coord_value(coords, "y")
        z = _coord_value(coords, "z")
        r = _coord_value(coords, "r")
        theta = _coord_value(coords, "θ")
        if theta === nothing
            theta = _coord_value(coords, "theta")
        end
        phi = _coord_value(coords, "φ")
        if phi === nothing
            phi = _coord_value(coords, "phi")
        end

        legacy_args = if x !== nothing && y !== nothing && z !== nothing
            (x, y, z)
        elseif x !== nothing && y !== nothing
            (x, y)
        elseif r !== nothing && theta !== nothing && phi !== nothing
            (r, theta, phi)
        elseif r !== nothing && theta !== nothing
            (r, theta)
        elseif x !== nothing
            (x,)
        elseif r !== nothing
            (r,)
        elseif theta !== nothing
            (theta,)
        elseif phi !== nothing
            (phi,)
        else
            ()
        end

        candidates = coordinate_names === nothing ? (args, legacy_args, ()) : (args, ())
        matched, value = _try_callback_candidates(func, candidates)
        matched && return value

        _is_signature_mismatch(e, func, 1) || rethrow()
    end

    throw(ArgumentError(
        "Space-dependent boundary condition callback accepts none of the supported " *
        "signatures. Tried (coords,), $(length(args))-argument (coordinates...) and (). " *
        "Define a method for one of these."))
end

"""Update all time-dependent boundary conditions for current time"""
function update_time_dependent_bcs!(manager::BoundaryConditionManager, current_time)
    
    if isempty(manager.time_dependent_bcs)
        return manager
    end
    
    start_time = time()
    @debug "Updating $(length(manager.time_dependent_bcs)) time-dependent BCs at t=$current_time"
    
    # Use coordinate fields for BCs that are both time and space dependent
    coords = manager.coordinate_fields

    # Clear stale cache entries from previous timesteps to prevent unbounded growth.
    # Each BC only needs its current-time value cached (for substep reuse within a step).
    if !isempty(manager.bc_cache.time_values) || !isempty(manager.bc_cache.time_robin_values)
        _clear_time_bc_cache!(manager.bc_cache)
        manager.performance_stats.cache_misses += 1
    end

    for bc_index in manager.time_dependent_bcs
        bc = manager.conditions[bc_index]

        # Tuple key avoids string allocation every timestep
        if isa(bc, DirichletBC) && bc.is_time_dependent
            if _get_time_bc_value(manager.bc_cache, bc, bc_index, current_time) === nothing
                new_value = evaluate_bc_value(manager, bc, current_time, coords)
                _store_time_bc_value!(manager.bc_cache, bc_index, current_time, new_value)
            end
            @debug "Updated Dirichlet BC for $(bc.field)"

        elseif isa(bc, NeumannBC) && bc.is_time_dependent
            if _get_time_bc_value(manager.bc_cache, bc, bc_index, current_time) === nothing
                new_value = evaluate_bc_value(manager, bc, current_time, coords)
                _store_time_bc_value!(manager.bc_cache, bc_index, current_time, new_value)
            end
            @debug "Updated Neumann BC for $(bc.field)"

        elseif isa(bc, RobinBC) && bc.is_time_dependent
            if _get_time_bc_value(manager.bc_cache, bc, bc_index, current_time) === nothing
                alpha, beta, value = evaluate_bc_value(manager, bc, current_time, coords)
                _store_time_bc_value!(manager.bc_cache, bc_index, current_time, alpha, beta, value)
            end
            @debug "Updated Robin BC for $(bc.field)"
        end
    end
    
    # Update performance statistics
    update_time = time() - start_time
    manager.performance_stats.total_time += update_time
    manager.performance_stats.bc_updates += 1
    
    manager.bc_update_required = false
    return manager
end

"""Retrieve the most recently cached value for a time-dependent BC."""
function get_current_bc_value(manager::BoundaryConditionManager, bc_index::Int, current_time)
    bc = manager.conditions[bc_index]
    return _get_time_bc_value(manager.bc_cache, bc, bc_index, current_time)
end

"""Check if boundary conditions need updating"""
function requires_bc_update(manager::BoundaryConditionManager)
    return manager.bc_update_required || !isempty(manager.time_dependent_bcs)
end

"""Check if manager has any time-dependent boundary conditions"""
function has_time_dependent_bcs(manager::BoundaryConditionManager)
    return !isempty(manager.time_dependent_bcs)
end

"""Check if manager has any space-dependent boundary conditions"""
function has_space_dependent_bcs(manager::BoundaryConditionManager)
    return !isempty(manager.space_dependent_bcs)
end

"""Clear all boundary conditions and associated caches"""
function clear_boundary_conditions!(manager::BoundaryConditionManager)
    empty!(manager.conditions)
    empty!(manager.tau_fields)
    empty!(manager.lift_operators)
    empty!(manager.time_dependent_bcs)
    empty!(manager.space_dependent_bcs)
    empty!(manager.bc_equation_indices)
    empty!(manager.bc_cache)
    empty!(manager.workspace)
    manager.bc_update_required = false
    return manager
end

"""Log boundary condition performance statistics"""
function log_bc_performance(manager::BoundaryConditionManager)

    stats = manager.performance_stats

    @info "BC performance:"
    @info "  Total evaluations: $(stats.total_evaluations)"
    @info "  BC updates: $(stats.bc_updates)"
    @info "  Total time: $(round(stats.total_time, digits=3)) seconds"
    if stats.total_evaluations > 0
        @info "  Average evaluation time: $(round(stats.total_time/stats.total_evaluations*1000, digits=3)) ms"
    end
    @info "  Cache performance: $(stats.cache_hits) hits / $(stats.cache_misses) misses ($(round(100*stats.cache_hits/max(stats.cache_hits+stats.cache_misses, 1), digits=1))% hit rate)"
end

function evaluate_space_dependent_bcs!(manager::BoundaryConditionManager, coordinates::Dict,
                                      current_time::Real=0.0)
    """Evaluate space-dependent boundary conditions at the given time and coordinates"""

    if isempty(manager.space_dependent_bcs)
        return manager
    end

    start_time = time()

    @debug "Evaluating $(length(manager.space_dependent_bcs)) space-dependent BCs at t=$current_time"

    for bc_index in manager.space_dependent_bcs
        bc = manager.conditions[bc_index]

        if _get_spatial_bc_value(manager.bc_cache, bc, bc_index, current_time, coordinates) === nothing
            if isa(bc, DirichletBC) && bc.is_space_dependent
                new_value = evaluate_bc_value(manager, bc, current_time, coordinates)
                _store_spatial_bc_value!(manager.bc_cache, bc_index, current_time, coordinates, new_value)
                manager.performance_stats.cache_misses += 1
            elseif isa(bc, NeumannBC) && bc.is_space_dependent
                new_value = evaluate_bc_value(manager, bc, current_time, coordinates)
                _store_spatial_bc_value!(manager.bc_cache, bc_index, current_time, coordinates, new_value)
                manager.performance_stats.cache_misses += 1
            elseif isa(bc, RobinBC) && bc.is_space_dependent
                alpha, beta, value = evaluate_bc_value(manager, bc, current_time, coordinates)
                _store_spatial_bc_value!(manager.bc_cache, bc_index, current_time, coordinates, alpha, beta, value)
                manager.performance_stats.cache_misses += 1
            end
        else
            manager.performance_stats.cache_hits += 1
        end
    end

    manager.performance_stats.total_time += time() - start_time

    return manager
end

"""Clear cache for boundary conditions"""
function clear_bc_cache!(manager::BoundaryConditionManager)
    empty!(manager.bc_cache)
    return manager
end

# Export all public functions
export AbstractBoundaryCondition, DirichletBC, NeumannBC, RobinBC, PeriodicBC,
       StressFreeBC, CustomBC, BoundaryConditionManager,
       dirichlet_bc, neumann_bc, robin_bc, periodic_bc, stress_free_bc, custom_bc,
       add_bc!, add_dirichlet!, add_neumann!, add_robin!, add_periodic!,
       add_stress_free!, add_custom!,
       register_tau_field!, get_tau_field, auto_generate_tau_fields!, validate_tau_fields!,
       create_lift_operator, apply_lift, bc_to_equation, get_boundary_basis,
       apply_boundary_conditions!, validate_boundary_conditions,
       get_bc_count_by_type, get_required_tau_fields, clear_boundary_conditions!,
       TimeDependentValue, SpaceDependentValue, TimeSpaceDependentValue, FieldReference,
       set_time_variable!, add_coordinate_field!, evaluate_bc_value, evaluate_expression,
       update_time_dependent_bcs!, requires_bc_update, has_time_dependent_bcs, has_space_dependent_bcs,
       is_time_dependent, is_space_dependent, get_current_bc_value,
       register_coordinate_info!, register_domain_info!,
       log_bc_performance, evaluate_space_dependent_bcs!, clear_bc_cache!

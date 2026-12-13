"""
Arithmetic futures for deferred operations.

These types create deferred-operation nodes that integrate with the
``Future`` infrastructure provided in ``future.jl``.
"""

export Add, Multiply, DotProduct, CrossProduct, Power, Negate, Subtract, Divide
export dot, cross, ⋅, ×

# Static name for temporary arithmetic fields — avoids string allocation per operation
const _ARITH_TMP_NAME = "_arith_tmp"

"""Check out a pooled arithmetic result and restore the operand's scaled shape."""
function _checkout_field_arithmetic_result(field::ScalarField, dtype::DataType=field.dtype)
    result = checkout_or_alloc(field.bases, dtype, field.dist)
    preset_scales!(result, field.scales)
    return result
end

# ---------------------------------------------------------------------------
# Add
# ---------------------------------------------------------------------------

mutable struct Add <: Future
    state::FutureState
    function Add(state::FutureState)
        new(state)
    end
end

function Add(args...)
    processed = preprocess_add(args)
    if isempty(processed)
        return 0
    elseif length(processed) == 1
        return processed[1]
    end
    state = build_future_state(collect(Any, processed); name=:Add)
    return Add(state)
end

function preprocess_add(args)
    collected = Any[]
    for arg in args
        if arg === nothing
            continue
        elseif arg isa Add
            append!(collected, future_args(arg))
        elseif isa(arg, Number) && arg == 0
            continue
        else
            push!(collected, arg)
        end
    end
    return collected
end

function operate(::Add, evaluated_args::Vector{Any})
    result = evaluated_args[1]
    for idx in 2:length(evaluated_args)
        result = combine_add(result, evaluated_args[idx])
    end
    return result
end

# Multiple dispatch methods for combine_add — avoids isa() chain overhead
combine_add(a::ScalarField, b::ScalarField) = a + b
combine_add(a::ScalarField, b::Number) = add_scalar_to_field(a, b)
combine_add(a::Number, b::ScalarField) = add_scalar_to_field(b, a)
combine_add(a::Number, b::Number) = a + b
combine_add(a::VectorField, b::VectorField) = add_vector_fields(a, b)
combine_add(a::VectorField, b::Number) = add_scalar_to_vector_field(a, b)
combine_add(a::Number, b::VectorField) = add_scalar_to_vector_field(b, a)
combine_add(a::VectorField, ::ScalarField) = throw(ArgumentError("Cannot add VectorField and ScalarField directly - incompatible types"))
combine_add(::ScalarField, b::VectorField) = throw(ArgumentError("Cannot add ScalarField and VectorField directly - incompatible types"))
combine_add(a::AbstractArray, b::AbstractArray) = _binary_array_op(+, a, b)
combine_add(a, b) = a + b  # Generic fallback

function add_scalar_to_vector_field(field::VectorField, value::Number)
    """Add a scalar to each component of a VectorField"""
    result = VectorField(field.dist, field.coordsys, _ARITH_TMP_NAME, field.bases, field.dtype)
    for i in 1:length(field.components)
        result[i] = add_scalar_to_field(field.components[i], value)
    end
    return result
end

# ---------------------------------------------------------------------------
# Multiply
# ---------------------------------------------------------------------------

mutable struct Multiply <: Future
    state::FutureState
    function Multiply(state::FutureState)
        new(state)
    end
end

function Multiply(args...)
    processed = preprocess_multiply(args)
    if isempty(processed)
        return 1
    elseif length(processed) == 1
        return processed[1]
    end
    state = build_future_state(collect(Any, processed); name=:Multiply)
    return Multiply(state)
end

function preprocess_multiply(args)
    collected = Any[]
    for arg in args
        if arg === nothing
            continue
        elseif isa(arg, Multiply)
            append!(collected, future_args(arg))
        elseif isa(arg, Number)
            if arg == 0
                return [0]
            elseif arg == 1
                continue
            else
                push!(collected, arg)
            end
        else
            push!(collected, arg)
        end
    end
    return collected
end

function operate(::Multiply, evaluated_args::Vector{Any})
    result = evaluated_args[1]
    for idx in 2:length(evaluated_args)
        result = combine_multiply(result, evaluated_args[idx])
    end
    return result
end

# Multiple dispatch methods for combine_multiply — avoids isa() chain overhead
combine_multiply(a::ScalarField, b::ScalarField) = a * b
combine_multiply(a::ScalarField, b::Number) = a * b
combine_multiply(a::Number, b::ScalarField) = b * a
combine_multiply(a::Number, b::Number) = a * b
combine_multiply(a::VectorField, b::Union{ScalarField, Number}) = scale_vector_field(a, b)
combine_multiply(a::Union{ScalarField, Number}, b::VectorField) = scale_vector_field(b, a)
combine_multiply(::VectorField, ::VectorField) = throw(ArgumentError("VectorField * VectorField is ambiguous. Use dot(a, b) for dot product or cross(a, b) for cross product"))
combine_multiply(a::AbstractArray, b::AbstractArray) = _binary_array_op((x, y) -> x .* y, a, b)  # elementwise (field product), NOT matrix `*`
combine_multiply(a, b) = a * b  # Generic fallback

@inline function _align_arrays(a::AbstractArray, b::AbstractArray)
    if is_gpu_array(a) && !is_gpu_array(b)
        return a, copy_to_device(b, a)
    elseif !is_gpu_array(a) && is_gpu_array(b)
        return copy_to_device(a, b), b
    else
        return a, b
    end
end

@inline function _binary_array_op(op::Function, a::AbstractArray, b::AbstractArray)
    a_aligned, b_aligned = _align_arrays(a, b)
    return op(a_aligned, b_aligned)
end

# ---------------------------------------------------------------------------
# Dot product
# ---------------------------------------------------------------------------

mutable struct DotProduct <: Future
    state::FutureState
    function DotProduct(state::FutureState)
        new(state)
    end
end

function DotProduct(a, b)
    state = build_future_state(Any[a, b]; name=:DotProduct)
    return DotProduct(state)
end

function operate(::DotProduct, evaluated_args::Vector{Any})
    if length(evaluated_args) != 2
        throw(ArgumentError("DotProduct expects exactly two operands"))
    end
    return dot_operands(evaluated_args[1], evaluated_args[2])
end

function dot_operands(a::VectorField, b::VectorField)
    if length(a.components) != length(b.components)
        throw(ArgumentError("VectorField components mismatch for dot product"))
    end
    if a.bases != b.bases
        throw(ArgumentError("Cannot compute dot product of VectorFields with different bases"))
    end
    result = a.components[1] * b.components[1]
    for i in 2:length(a.components)
        result = result + a.components[i] * b.components[i]
    end
    return result
end

function dot_operands(a::Number, b::Number)
    return a * b
end

function dot_operands(a::AbstractArray, b::AbstractArray)
    a_aligned, b_aligned = _align_arrays(a, b)
    return a_aligned .* b_aligned
end

function dot_operands(a, b)
    throw(ArgumentError("Dot product not implemented for operands of type $(typeof(a)) and $(typeof(b))"))
end

# ---------------------------------------------------------------------------
# Cross product
# ---------------------------------------------------------------------------

mutable struct CrossProduct <: Future
    state::FutureState
    function CrossProduct(state::FutureState)
        new(state)
    end
end

function CrossProduct(a, b)
    state = build_future_state(Any[a, b]; name=:CrossProduct)
    return CrossProduct(state)
end

function operate(::CrossProduct, evaluated_args::Vector{Any})
    if length(evaluated_args) != 2
        throw(ArgumentError("CrossProduct expects exactly two operands"))
    end
    return cross_operands(evaluated_args[1], evaluated_args[2])
end

function cross_operands(a::VectorField, b::VectorField)
    if length(a.components) != 3 || length(b.components) != 3
        throw(ArgumentError("Cross product requires 3-component vector fields"))
    end
    if a.coordsys !== b.coordsys
        throw(ArgumentError("Cross product requires identical coordinate systems"))
    end
    if a.bases != b.bases
        throw(ArgumentError("Cannot compute cross product of VectorFields with different bases"))
    end
    dist = a.dist
    coordsys = a.coordsys
    result = VectorField(dist, coordsys, _ARITH_TMP_NAME, a.bases, a.dtype)

    handedness = (hasproperty(coordsys, :right_handed) && coordsys.right_handed === false) ? -1 : 1

    result[1] = handedness * (a.components[2] * b.components[3] - a.components[3] * b.components[2])
    result[2] = handedness * (a.components[3] * b.components[1] - a.components[1] * b.components[3])
    result[3] = handedness * (a.components[1] * b.components[2] - a.components[2] * b.components[1])

    return result
end

function cross_operands(a::AbstractVector, b::AbstractVector)
    if length(a) != 3 || length(b) != 3
        throw(ArgumentError("Cross product requires 3-element vectors"))
    end
    # LinearAlgebra.cross scalar-indexes, so use one-element device views.
    if is_gpu_array(a) || is_gpu_array(b)
        is_gpu_array(a) && is_gpu_array(b) || throw(ArgumentError(
            "Cross-product operands must share an architecture; implicit staging is disabled"))
        result = similar(a, promote_type(eltype(a), eltype(b)), 3)
        @views result[1:1] .= a[2:2] .* b[3:3] .- a[3:3] .* b[2:2]
        @views result[2:2] .= a[3:3] .* b[1:1] .- a[1:1] .* b[3:3]
        @views result[3:3] .= a[1:1] .* b[2:2] .- a[2:2] .* b[1:1]
        return result
    else
        return LinearAlgebra.cross(a, b)
    end
end

function cross_operands(a, b)
    throw(ArgumentError("Cross product not implemented for operands of type $(typeof(a)) and $(typeof(b))"))
end

# ---------------------------------------------------------------------------
# Support utilities
# ---------------------------------------------------------------------------

function add_scalar_to_field(field::ScalarField, value::Number)
    const_field = constant_field_like(field, value)
    return field + const_field
end

function constant_field_like(field::ScalarField, value::Number)
    dtype = promote_type(field.dtype, typeof(value))
    const_field = _checkout_field_arithmetic_result(field, dtype)
    if grid_data!(const_field) !== nothing
        fill!(get_grid_data(const_field), convert(dtype, value))
    end
    return const_field
end

function add_vector_fields(a::VectorField, b::VectorField)
    if length(a.components) != length(b.components)
        throw(ArgumentError("VectorField component mismatch for addition"))
    end
    if a.bases != b.bases
        throw(ArgumentError("Cannot add VectorFields with different bases"))
    end
    result = VectorField(a.dist, a.coordsys, _ARITH_TMP_NAME, a.bases, a.dtype)
    for i in 1:length(a.components)
        result[i] = a.components[i] + b.components[i]
    end
    return result
end

function scale_vector_field(field::VectorField, scalar)
    result = VectorField(field.dist, field.coordsys, _ARITH_TMP_NAME, field.bases, field.dtype)
    for i in 1:length(field.components)
        result[i] = field.components[i] * scalar
    end
    return result
end

# ---------------------------------------------------------------------------
# Power (deferred exponentiation)
# ---------------------------------------------------------------------------

"""
    Power <: Future

Deferred power operation for field exponentiation.
Following arithmetic:Power pattern.

# Example
```julia
u_squared = Power(u, 2)      # u^2
u_sqrt = Power(u, 0.5)       # sqrt(u)
u_inv = Power(u, -1)         # 1/u
```
"""
mutable struct Power <: Future
    state::FutureState
    function Power(state::FutureState)
        new(state)
    end
end

function Power(operand, exponent::Real)
    state = build_future_state(Any[operand, exponent]; name=:Power)
    return Power(state)
end

function operate(::Power, evaluated_args::Vector{Any})
    if length(evaluated_args) != 2
        throw(ArgumentError("Power expects exactly two arguments (operand, exponent)"))
    end
    return power_operands(evaluated_args[1], evaluated_args[2])
end

function power_operands(a::ScalarField, p::Real)
    p == 2 && return a * a
    ensure_layout!(a, :g)
    result = _checkout_field_arithmetic_result(a)
    grid_data!(result) .= get_grid_data(a) .^ p
    return result
end

function power_operands(a::Number, p::Real)
    return a^p
end

function power_operands(a::VectorField, p::Real)
    # Apply power to each component
    result = VectorField(a.dist, a.coordsys, _ARITH_TMP_NAME, a.bases, a.dtype)
    for i in 1:length(a.components)
        result.components[i] = power_operands(a.components[i], p)
    end
    return result
end

function power_operands(a, p)
    throw(ArgumentError("Power not implemented for operand of type $(typeof(a))"))
end

# ---------------------------------------------------------------------------
# Negate (unary minus)
# ---------------------------------------------------------------------------

"""
    Negate <: Future

Deferred negation operation.
Following arithmetic pattern for unary minus.

# Example
```julia
neg_u = Negate(u)    # -u
neg_u = -u           # Same via operator overload
```
"""
mutable struct Negate <: Future
    state::FutureState
    function Negate(state::FutureState)
        new(state)
    end
end

function Negate(operand)
    state = build_future_state(Any[operand]; name=:Negate)
    return Negate(state)
end

function operate(::Negate, evaluated_args::Vector{Any})
    if length(evaluated_args) != 1
        throw(ArgumentError("Negate expects exactly one argument"))
    end
    return negate_operand(evaluated_args[1])
end

function negate_operand(a::ScalarField)
    result = _checkout_field_arithmetic_result(a)
    # Use the field's current layout to determine which data to negate
    if a.current_layout == :c
        coeff_data!(result) .= .-get_coeff_data(a)
    else
        # Default to grid space (covers :g and any uninitialized state)
        grid_data!(result) .= .-get_grid_data(a)
    end
    return result
end

function negate_operand(a::VectorField)
    result = VectorField(a.dist, a.coordsys, _ARITH_TMP_NAME, a.bases, a.dtype)
    for i in 1:length(a.components)
        result.components[i] = negate_operand(a.components[i])
    end
    return result
end

function negate_operand(a::Number)
    return -a
end

function negate_operand(a)
    throw(ArgumentError("Negate not implemented for operand of type $(typeof(a))"))
end

# ---------------------------------------------------------------------------
# Subtract (a - b = a + (-b))
# ---------------------------------------------------------------------------

"""
    Subtract <: Future

Deferred subtraction operation.
Implemented as Add(a, Negate(b)) for consistency.

# Example
```julia
diff = Subtract(u, v)    # u - v
diff = u - v             # Same via operator overload
```
"""
mutable struct Subtract <: Future
    state::FutureState
    function Subtract(state::FutureState)
        new(state)
    end
end

function Subtract(a, b)
    state = build_future_state(Any[a, b]; name=:Subtract)
    return Subtract(state)
end

function operate(::Subtract, evaluated_args::Vector{Any})
    if length(evaluated_args) != 2
        throw(ArgumentError("Subtract expects exactly two arguments"))
    end
    return subtract_operands(evaluated_args[1], evaluated_args[2])
end

function subtract_operands(a::ScalarField, b::ScalarField)
    _check_field_arithmetic_compatibility(a, b, "subtract")
    result = _checkout_field_arithmetic_result(a, promote_type(a.dtype, b.dtype))
    if a.current_layout == :g && b.current_layout == :g
        grid_data!(result) .= get_grid_data(a) .- get_grid_data(b)
    else
        ensure_layout!(a, :c)
        ensure_layout!(b, :c)
        coeff_data!(result) .= get_coeff_data(a) .- get_coeff_data(b)
    end
    return result
end

function subtract_operands(a::VectorField, b::VectorField)
    if length(a.components) != length(b.components)
        throw(ArgumentError("VectorField component mismatch for subtraction"))
    end
    if a.bases != b.bases
        throw(ArgumentError("Cannot subtract VectorFields with different bases"))
    end
    result = VectorField(a.dist, a.coordsys, _ARITH_TMP_NAME, a.bases, a.dtype)
    for i in 1:length(a.components)
        result.components[i] = subtract_operands(a.components[i], b.components[i])
    end
    return result
end

function subtract_operands(a::Number, b::Number)
    return a - b
end

function subtract_operands(a::ScalarField, b::Number)
    return combine_add(a, -b)
end

function subtract_operands(a::Number, b::ScalarField)
    return combine_add(a, negate_operand(b))
end

function subtract_operands(a::VectorField, b::Number)
    # VectorField - Number: subtract from each component
    return add_scalar_to_vector_field(a, -b)
end

function subtract_operands(a::Number, b::VectorField)
    # Number - VectorField: negate vector then add scalar
    return add_scalar_to_vector_field(negate_operand(b), a)
end

function subtract_operands(a::VectorField, b::ScalarField)
    throw(ArgumentError("Cannot subtract ScalarField from VectorField directly - incompatible types"))
end

function subtract_operands(a::ScalarField, b::VectorField)
    throw(ArgumentError("Cannot subtract VectorField from ScalarField directly - incompatible types"))
end

function subtract_operands(a, b)
    throw(ArgumentError("Subtract not implemented for $(typeof(a)) and $(typeof(b))"))
end

# ---------------------------------------------------------------------------
# Divide (a / b)
# ---------------------------------------------------------------------------

"""
    Divide <: Future

Deferred division operation.
For field / scalar, this is efficient multiplication by 1/scalar.
For field / field, requires grid-space evaluation.

# Example
```julia
half_u = Divide(u, 2)    # u / 2
ratio = Divide(u, v)     # u / v (pointwise)
```
"""
mutable struct Divide <: Future
    state::FutureState
    function Divide(state::FutureState)
        new(state)
    end
end

function Divide(a, b)
    state = build_future_state(Any[a, b]; name=:Divide)
    return Divide(state)
end

function operate(::Divide, evaluated_args::Vector{Any})
    if length(evaluated_args) != 2
        throw(ArgumentError("Divide expects exactly two arguments"))
    end
    return divide_operands(evaluated_args[1], evaluated_args[2])
end

function divide_operands(a::ScalarField, b::Number)
    # a / b = a * (1/b)
    return combine_multiply(a, 1/b)
end

function divide_operands(a::ScalarField, b::ScalarField)
    _check_field_arithmetic_compatibility(a, b, "divide")
    # Pointwise division in grid space
    ensure_layout!(a, :g)
    ensure_layout!(b, :g)
    result = _checkout_field_arithmetic_result(a, promote_type(a.dtype, b.dtype))
    grid_data!(result) .= get_grid_data(a) ./ get_grid_data(b)
    return result
end

function divide_operands(a::VectorField, b::Number)
    return scale_vector_field(a, 1/b)
end

function divide_operands(a::VectorField, b::ScalarField)
    result = VectorField(a.dist, a.coordsys, _ARITH_TMP_NAME, a.bases, a.dtype)
    for i in 1:length(a.components)
        result[i] = divide_operands(a.components[i], b)
    end
    return result
end

function divide_operands(a::Number, b::ScalarField)
    # a / field = a * field^(-1)
    return combine_multiply(a, power_operands(b, -1))
end

function divide_operands(a::Number, b::Number)
    return a / b
end

function divide_operands(a, b)
    throw(ArgumentError("Divide not implemented for $(typeof(a)) and $(typeof(b))"))
end

# ---------------------------------------------------------------------------
# Fallback arithmetic overloads (deferred by default)
# ---------------------------------------------------------------------------

Base.:+(a::Operand, b::Operand) = Add(a, b)
Base.:+(a::Operand, b::Number) = Add(a, b)
Base.:+(a::Number, b::Operand) = Add(a, b)

Base.:-(a::Operand) = Negate(a)
Base.:-(a::Operand, b::Operand) = Subtract(a, b)
Base.:-(a::Operand, b::Number) = Subtract(a, b)
Base.:-(a::Number, b::Operand) = Subtract(a, b)

Base.:*(a::Operand, b::Operand) = Multiply(a, b)
Base.:*(a::Operand, b::Number) = Multiply(a, b)
Base.:*(a::Number, b::Operand) = Multiply(a, b)

Base.:/(a::Operand, b::Operand) = Divide(a, b)
Base.:/(a::Operand, b::Number) = Divide(a, b)
Base.:/(a::Number, b::Operand) = Divide(a, b)

Base.:^(a::Operand, p::Real) = Power(a, p)

# Disambiguating methods for Future-Operand combinations
# These are needed because Future <: Operand, so (Future, Operand) could match
# either (Operand, Operand) or (Future, Any), causing ambiguity.
Base.:+(a::Future, b::Operand) = Add(a, b)
Base.:+(a::Operand, b::Future) = Add(a, b)
Base.:+(a::Future, b::Future) = Add(a, b)
Base.:+(a::Future, b::Number) = Add(a, b)
Base.:+(a::Number, b::Future) = Add(a, b)

Base.:-(a::Future, b::Operand) = Subtract(a, b)
Base.:-(a::Operand, b::Future) = Subtract(a, b)
Base.:-(a::Future, b::Future) = Subtract(a, b)
Base.:-(a::Future, b::Number) = Subtract(a, b)
Base.:-(a::Number, b::Future) = Subtract(a, b)
Base.:-(a::Future) = Negate(a)

Base.:*(a::Future, b::Operand) = Multiply(a, b)
Base.:*(a::Operand, b::Future) = Multiply(a, b)
Base.:*(a::Future, b::Future) = Multiply(a, b)
Base.:*(a::Future, b::Number) = Multiply(a, b)
Base.:*(a::Number, b::Future) = Multiply(a, b)

Base.:/(a::Future, b::Operand) = Divide(a, b)
Base.:/(a::Operand, b::Future) = Divide(a, b)
Base.:/(a::Future, b::Future) = Divide(a, b)
Base.:/(a::Future, b::Number) = Divide(a, b)
Base.:/(a::Number, b::Future) = Divide(a, b)

Base.:^(a::Future, p::Real) = Power(a, p)

import LinearAlgebra: dot, cross, ⋅, ×

# Unicode operators for dot and cross products
# ⋅ (\cdot) for dot product - allows u⋅∇(u) syntax
⋅(a::Operand, b::Operand) = DotProduct(a, b)
⋅(a::Operand, b::Future) = DotProduct(a, b)
⋅(a::Future, b::Operand) = DotProduct(a, b)
⋅(a::Future, b::Future) = DotProduct(a, b)

# × (\times) for cross product - allows u×v syntax
×(a::Operand, b::Operand) = CrossProduct(a, b)
×(a::Operand, b::Future) = CrossProduct(a, b)
×(a::Future, b::Operand) = CrossProduct(a, b)
×(a::Future, b::Future) = CrossProduct(a, b)

# Note: In Julia's LinearAlgebra, `⋅` is an alias for `dot` and `×` is an alias for `cross`.
# The Unicode operator definitions above (⋅ and ×) automatically provide the ASCII `dot` and `cross`
# functions for Operand/Future types, so no additional definitions are needed here.

# ---------------------------------------------------------------------------
# Dispatch integration
# ---------------------------------------------------------------------------

function dispatch_preprocess(::Type{Add}, args::Tuple, kwargs::NamedTuple)
    processed = preprocess_add(args)
    if isempty(processed)
        throw(SkipDispatchException(0))
    elseif length(processed) == 1
        throw(SkipDispatchException(processed[1]))
    end
    return (Tuple(processed), kwargs)
end

dispatch_check(::Type{Add}, args::Tuple, kwargs::NamedTuple) = true

function invoke_constructor(::Type{Add}, args::Tuple, kwargs::NamedTuple)
    state = build_future_state(collect(Any, args); name=:Add)
    return Add(state)
end

function dispatch_preprocess(::Type{Multiply}, args::Tuple, kwargs::NamedTuple)
    processed = preprocess_multiply(args)
    if isempty(processed)
        throw(SkipDispatchException(1))
    elseif length(processed) == 1
        throw(SkipDispatchException(processed[1]))
    end
    return (Tuple(processed), kwargs)
end

dispatch_check(::Type{Multiply}, args::Tuple, kwargs::NamedTuple) = true

function invoke_constructor(::Type{Multiply}, args::Tuple, kwargs::NamedTuple)
    state = build_future_state(collect(Any, args); name=:Multiply)
    return Multiply(state)
end

function dispatch_check(::Type{DotProduct}, args::Tuple, kwargs::NamedTuple)
    return length(args) == 2
end

function invoke_constructor(::Type{DotProduct}, args::Tuple, kwargs::NamedTuple)
    state = build_future_state(collect(Any, args); name=:DotProduct)
    return DotProduct(state)
end

function dispatch_check(::Type{CrossProduct}, args::Tuple, kwargs::NamedTuple)
    return length(args) == 2
end

function invoke_constructor(::Type{CrossProduct}, args::Tuple, kwargs::NamedTuple)
    state = build_future_state(collect(Any, args); name=:CrossProduct)
    return CrossProduct(state)
end

# Power dispatch
function dispatch_check(::Type{Power}, args::Tuple, kwargs::NamedTuple)
    return length(args) == 2 && isa(args[2], Real)
end

function invoke_constructor(::Type{Power}, args::Tuple, kwargs::NamedTuple)
    state = build_future_state(collect(Any, args); name=:Power)
    return Power(state)
end

# Negate dispatch
function dispatch_check(::Type{Negate}, args::Tuple, kwargs::NamedTuple)
    return length(args) == 1
end

function invoke_constructor(::Type{Negate}, args::Tuple, kwargs::NamedTuple)
    state = build_future_state(collect(Any, args); name=:Negate)
    return Negate(state)
end

# Subtract dispatch
function dispatch_check(::Type{Subtract}, args::Tuple, kwargs::NamedTuple)
    return length(args) == 2
end

function invoke_constructor(::Type{Subtract}, args::Tuple, kwargs::NamedTuple)
    state = build_future_state(collect(Any, args); name=:Subtract)
    return Subtract(state)
end

# Divide dispatch
function dispatch_check(::Type{Divide}, args::Tuple, kwargs::NamedTuple)
    return length(args) == 2
end

function invoke_constructor(::Type{Divide}, args::Tuple, kwargs::NamedTuple)
    state = build_future_state(collect(Any, args); name=:Divide)
    return Divide(state)
end

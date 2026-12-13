using Test
using Tarang

import Tarang: is_gpu_array, copy_to_device

const _CUDA_AVAILABLE_ARITH = try
    Tarang.has_cuda() && begin
        using CUDA
        CUDA.functional()
    end
catch
    false
end

function set_field_data!(field::ScalarField, values)
    ensure_layout!(field, :g)
    data = reshape(values, size(field["g"]))
    if is_gpu_array(field["g"])
        field["g"] .= copy_to_device(data, field["g"])
    else
        field["g"] .= data
    end
    return field
end

function scalar_field_fixture(arch)
    coords = CartesianCoordinates("x")
    dist = Distributor(coords; mesh=(1,), architecture=arch, dtype=Float64)
    basis = RealFourier(coords["x"]; size=4, bounds=(0.0, 2π), dealias=1.0)
    u = ScalarField(dist, "u", (basis,), Float64)
    v = ScalarField(dist, "v", (basis,), Float64)
    set_field_data!(u, Float64.(1:4))
    set_field_data!(v, Float64.(4:-1:1))
    return u, v
end

function vector_field_fixture(arch; right_handed::Bool=true)
    coords = CartesianCoordinates("x", "y", "z"; right_handed=right_handed)
    dist = Distributor(coords; mesh=(1, 1, 1), architecture=arch, dtype=Float64)
    bases = (
        RealFourier(coords["x"]; size=2, bounds=(0.0, 2π), dealias=1.0),
        RealFourier(coords["y"]; size=2, bounds=(0.0, 2π), dealias=1.0),
        RealFourier(coords["z"]; size=2, bounds=(0.0, 2π), dealias=1.0)
    )
    a = VectorField(dist, coords, "a", bases, Float64)
    b = VectorField(dist, coords, "b", bases, Float64)
    shape = size(a[1]["g"])
    data_base = reshape(Float64.(1:prod(shape)), shape)
    set_field_data!(a[1], data_base)
    set_field_data!(a[2], 2 .* data_base)
    set_field_data!(a[3], 3 .* data_base)
    set_field_data!(b[1], 0.5 .* data_base)
    set_field_data!(b[2], 0.25 .* data_base)
    set_field_data!(b[3], 0.125 .* data_base)
    return a, b
end

function field_data(field::ScalarField)
    ensure_layout!(field, :g)
    return Array(field["g"])
end

# Helper: resolve a result that may be a Future or an already-evaluated field
_resolve(x::Future) = evaluate(x)
_resolve(x) = x

function run_scalar_tests(arch)
    u, v = scalar_field_fixture(arch)

    # --- Basic binary operations ---
    add_result = evaluate(Add(u, v))
    @test field_data(add_result) == field_data(u) .+ field_data(v)
    mul_result = evaluate(Multiply(u, 2.0))
    @test field_data(mul_result) == 2.0 .* field_data(u)
    div_result = evaluate(Divide(u, 2.0))
    @test field_data(div_result) == field_data(u) ./ 2.0
    pow_result = evaluate(Power(u, 2.0))
    @test field_data(pow_result) == field_data(u) .^ 2
    neg_result = evaluate(Negate(u))
    @test field_data(neg_result) == .-field_data(u)
    sub_result = evaluate(Subtract(u, v))
    @test field_data(sub_result) == field_data(u) .- field_data(v)
    ratio_result = evaluate(Divide(u, v))
    @test field_data(ratio_result) == field_data(u) ./ field_data(v)

    # --- Field * Field ---
    mul_ff = evaluate(Multiply(u, v))
    @test field_data(mul_ff) == field_data(u) .* field_data(v)

    # --- Mixed scalar-field operations ---
    @test field_data(evaluate(Add(u, 3.0)))      ≈ field_data(u) .+ 3.0
    @test field_data(evaluate(Add(3.0, u)))       ≈ field_data(u) .+ 3.0
    @test field_data(evaluate(Subtract(u, 1.0)))  ≈ field_data(u) .- 1.0
    @test field_data(evaluate(Subtract(10.0, u))) ≈ 10.0 .- field_data(u)
    @test field_data(evaluate(Multiply(3.0, u)))  ≈ 3.0 .* field_data(u)
    @test field_data(evaluate(Divide(1.0, v)))    ≈ 1.0 ./ field_data(v)

    # --- Chained / composed operations ---
    chained = evaluate(Add(Multiply(u, 2.0), v))
    @test field_data(chained) ≈ 2.0 .* field_data(u) .+ field_data(v)

    nested = evaluate(Negate(Add(u, v)))
    @test field_data(nested) ≈ .- (field_data(u) .+ field_data(v))

    # --- Operator overload syntax ---
    @test field_data(_resolve(u + v))   == field_data(u) .+ field_data(v)
    @test field_data(_resolve(u - v))   == field_data(u) .- field_data(v)
    @test field_data(_resolve(u * v))   == field_data(u) .* field_data(v)
    @test field_data(_resolve(u * 2.0)) == 2.0 .* field_data(u)
    @test field_data(_resolve(2.0 * u)) == 2.0 .* field_data(u)
    @test field_data(_resolve(u / 2.0)) ≈  field_data(u) ./ 2.0
    @test field_data(_resolve(u ^ 3))   == field_data(u) .^ 3
    @test field_data(_resolve(-u))      == .-field_data(u)

    if arch isa GPU
        @test is_gpu_array(add_result["g"])
        @test is_gpu_array(mul_result["g"])
    end
end

function run_vector_tests(arch)
    a, b = vector_field_fixture(arch)
    dot_result = evaluate(DotProduct(a, b))
    expected_dot = Array(a[1]["g"]) .* Array(b[1]["g"]) .+
                   Array(a[2]["g"]) .* Array(b[2]["g"]) .+
                   Array(a[3]["g"]) .* Array(b[3]["g"])
    @test field_data(dot_result) == expected_dot
    cross_result = evaluate(CrossProduct(a, b))
    expected1 = Array(a[2]["g"]) .* Array(b[3]["g"]) .- Array(a[3]["g"]) .* Array(b[2]["g"])
    expected2 = Array(a[3]["g"]) .* Array(b[1]["g"]) .- Array(a[1]["g"]) .* Array(b[3]["g"])
    expected3 = Array(a[1]["g"]) .* Array(b[2]["g"]) .- Array(a[2]["g"]) .* Array(b[1]["g"])
    @test field_data(cross_result[1]) == expected1
    @test field_data(cross_result[2]) == expected2
    @test field_data(cross_result[3]) == expected3

    # Left-handed Cartesian coordinates should flip the cross product sign
    a_lh, b_lh = vector_field_fixture(arch; right_handed=false)
    cross_lh = evaluate(CrossProduct(a_lh, b_lh))
    expected1_lh = - (Array(a_lh[2]["g"]) .* Array(b_lh[3]["g"]) .- Array(a_lh[3]["g"]) .* Array(b_lh[2]["g"]))
    expected2_lh = - (Array(a_lh[3]["g"]) .* Array(b_lh[1]["g"]) .- Array(a_lh[1]["g"]) .* Array(b_lh[3]["g"]))
    expected3_lh = - (Array(a_lh[1]["g"]) .* Array(b_lh[2]["g"]) .- Array(a_lh[2]["g"]) .* Array(b_lh[1]["g"]))
    @test field_data(cross_lh[1]) == expected1_lh
    @test field_data(cross_lh[2]) == expected2_lh
    @test field_data(cross_lh[3]) == expected3_lh

    # Mismatched coordinate systems should error
    a_rh, _ = vector_field_fixture(arch; right_handed=true)
    _, b_mh = vector_field_fixture(arch; right_handed=false)
    @test_throws ArgumentError evaluate(CrossProduct(a_rh, b_mh))

    # --- VectorField arithmetic ---
    va = field_data.(a.components)
    vb = field_data.(b.components)

    # Add / Subtract
    vec_add = evaluate(Add(a, b))
    for i in 1:3
        @test field_data(vec_add[i]) == va[i] .+ vb[i]
    end

    vec_sub = evaluate(Subtract(a, b))
    for i in 1:3
        @test field_data(vec_sub[i]) == va[i] .- vb[i]
    end

    # Negate
    vec_neg = evaluate(Negate(a))
    for i in 1:3
        @test field_data(vec_neg[i]) == .-va[i]
    end

    # Scale by number
    vec_scale = evaluate(Multiply(a, 3.0))
    for i in 1:3
        @test field_data(vec_scale[i]) == 3.0 .* va[i]
    end

    vec_scale_rev = evaluate(Multiply(0.5, a))
    for i in 1:3
        @test field_data(vec_scale_rev[i]) == 0.5 .* va[i]
    end

    # Divide by number
    vec_div = evaluate(Divide(a, 2.0))
    for i in 1:3
        @test field_data(vec_div[i]) ≈ va[i] ./ 2.0
    end

    # VectorField * VectorField should error (ambiguous)
    @test_throws ArgumentError evaluate(Multiply(a, b))

    # VectorField + ScalarField should error
    u_scalar, _ = scalar_field_fixture(arch)
    @test_throws ArgumentError evaluate(Add(a, u_scalar))

    # --- Unicode operator syntax ---
    dot_unicode = _resolve(a ⋅ b)
    @test field_data(dot_unicode) == expected_dot

    cross_unicode = _resolve(a × b)
    for i in 1:3
        @test field_data(cross_unicode[i]) == field_data(cross_result[i])
    end

    # --- Operator overloads on VectorFields ---
    vec_add_op = _resolve(a + b)
    for i in 1:3
        @test field_data(vec_add_op[i]) == va[i] .+ vb[i]
    end

    vec_sub_op = _resolve(a - b)
    for i in 1:3
        @test field_data(vec_sub_op[i]) == va[i] .- vb[i]
    end

    vec_neg_op = _resolve(-a)
    for i in 1:3
        @test field_data(vec_neg_op[i]) == .-va[i]
    end

    vec_scale_op = _resolve(a * 2.0)
    for i in 1:3
        @test field_data(vec_scale_op[i]) == 2.0 .* va[i]
    end

    if arch isa GPU
        @test all(is_gpu_array(cross_result[i]["g"]) for i in 1:3)
    end
end

@testset "Arithmetic CPU" begin
    run_scalar_tests(CPU())
    run_vector_tests(CPU())
end

@testset "Small Fourier products respect the requested padding" begin
    for n in (2, 3, 4, 16), dtype in (Float64, ComplexF64)
        dom = PeriodicDomain(n; dtype)
        f = ScalarField(dom, "f")
        k = n == 16 ? 7 : n ÷ 2
        x = vec(local_grid(only(dom.bases), dom.dist, 1.0))
        grid_data!(f) .= cos.(k .* x)
        # A complex Nyquist bin is the single mode -n/2. Its square has
        # frequency -n, outside the retained band. A cosine has DC power 1/2.
        expected = dtype <: Complex && 2k == n ? 0.0 : 0.5
        @test maximum(abs, grid_data!(f * f) .- expected) < 1e-12
    end
end

@testset "scaled and mixed-precision ScalarField arithmetic" begin
    coords = CartesianCoordinates("x")
    dist = Distributor(coords; mesh=(1,), dtype=Float64, architecture=CPU())
    basis = RealFourier(coords["x"]; size=4, bounds=(0.0, 2π))
    a = ScalarField(dist, "scaled_f32", (basis,), Float32)
    b = ScalarField(dist, "scaled_f64", (basis,), Float64)
    preset_scales!(a, 1.5)
    preset_scales!(b, 1.5)
    Tarang.get_grid_data(a) .= 2.0f0
    Tarang.get_grid_data(b) .= 4.0

    sum_field = a + b
    @test sum_field.dtype === Float64
    @test sum_field.scales == (1.5,)
    @test size(Tarang.get_grid_data(sum_field)) == (6,)
    @test all(Tarang.get_grid_data(sum_field) .== 6.0)

    scaled = a * (2 + 1im)
    @test scaled.dtype === promote_type(Float32, typeof(2 + 1im))
    @test scaled.scales == (1.5,)
    @test size(Tarang.get_grid_data(scaled)) == (6,)

    large_basis = RealFourier(coords["x"]; size=66, bounds=(0.0, 2π))
    large_a = ScalarField(dist, "large_f32", (large_basis,), Float32)
    large_b = ScalarField(dist, "large_f64", (large_basis,), Float64)
    Tarang.get_grid_data(large_a) .= 2.0f0
    Tarang.get_grid_data(large_b) .= 4.0

    large_ab = large_a * large_b
    large_ba = large_b * large_a
    @test large_ab.dtype === Float64
    @test large_ba.dtype === Float64
    @test large_ab.scales == large_a.scales
    @test large_ba.scales == large_b.scales
    @test all(Tarang.get_grid_data(large_ab) .≈ 8.0)
    @test all(Tarang.get_grid_data(large_ba) .≈ 8.0)

    preset_scales!(large_a, 1.5)
    preset_scales!(large_b, 1.5)
    Tarang.get_grid_data(large_a) .= 2.0f0
    Tarang.get_grid_data(large_b) .= 4.0
    large_scaled = large_a * large_b
    @test large_scaled.dtype === Float64
    @test large_scaled.scales == (1.5,)
    @test size(Tarang.get_grid_data(large_scaled)) == (99,)
    # Scaled products also pass through padded FFTs. Bound roundoff at every node.
    @test maximum(abs, Tarang.get_grid_data(large_scaled) .- 8.0) <= 16 * eps(8.0)

    deferred = (
        evaluate(Negate(a)),
        evaluate(Power(a, 2)),
        evaluate(Subtract(a, b)),
        evaluate(Divide(b, a)),
        evaluate(Add(a, 1im)),
    )
    @test all(result -> result.scales == (1.5,), deferred)
    @test all(result -> size(Tarang.get_grid_data(result)) == (6,), deferred)
    @test deferred[3].dtype === Float64
    @test deferred[4].dtype === Float64
    @test deferred[5].dtype === ComplexF32
end

if _CUDA_AVAILABLE_ARITH
    using CUDA
    @testset "Arithmetic GPU" begin
        CUDA.allowscalar(false)
        run_scalar_tests(GPU())
        run_vector_tests(GPU())
    end
else
    @testset "Arithmetic GPU" begin
        @test_skip "CUDA not available"
    end
end

@testset "Cartesian unit vectors" begin
    coords = CartesianCoordinates("x", "y", "z")
    dist = Distributor(coords; mesh=(1, 1, 1), dtype=Float64)
    ex, ey, ez = unit_vector_fields(coords, dist)

    @test get_grid_data(ex[1])[] == 1.0
    @test get_grid_data(ex[2])[] == 0.0
    @test get_grid_data(ex[3])[] == 0.0

    @test get_grid_data(ey[1])[] == 0.0
    @test get_grid_data(ey[2])[] == 1.0
    @test get_grid_data(ey[3])[] == 0.0

    @test get_grid_data(ez[1])[] == 0.0
    @test get_grid_data(ez[2])[] == 0.0
    @test get_grid_data(ez[3])[] == 1.0
end

@testset "Performance regression — field arithmetic" begin
    using Tarang
    import Tarang: _FIELD_ARITH_TMP_NAME, _local_data, combine_add, combine_multiply

    coords = CartesianCoordinates("x")
    dist = Distributor(coords; mesh=(1,), dtype=Float64)
    basis = RealFourier(coords["x"]; size=8, bounds=(0.0, 2π), dealias=1.0)

    a = ScalarField(dist, "a", (basis,), Float64)
    b = ScalarField(dist, "b", (basis,), Float64)
    ensure_layout!(a, :g)
    ensure_layout!(b, :g)
    get_grid_data(a) .= Float64.(1:8)
    get_grid_data(b) .= Float64.(8:-1:1)

    @testset "Field + produces correct result" begin
        c = a + b
        ensure_layout!(c, :g)
        @test all(get_grid_data(c) .≈ 9.0)
    end

    @testset "Field - produces correct result" begin
        c = a - b
        ensure_layout!(c, :g)
        expected = Float64.(1:8) .- Float64.(8:-1:1)
        @test get_grid_data(c) ≈ expected
    end

    @testset "Field * scalar produces correct result" begin
        c = a * 3.0
        ensure_layout!(c, :g)
        @test get_grid_data(c) ≈ 3.0 .* Float64.(1:8)
    end

    @testset "Scalar * Field is commutative" begin
        c1 = a * 2.5
        c2 = 2.5 * a
        ensure_layout!(c1, :g)
        ensure_layout!(c2, :g)
        @test get_grid_data(c1) ≈ get_grid_data(c2)
    end

    @testset "Field * Field produces correct result" begin
        c = a * b
        ensure_layout!(c, :g)
        @test get_grid_data(c) ≈ Float64.(1:8) .* Float64.(8:-1:1)
    end

    @testset "Result uses static name" begin
        c = a + b
        @test c.name == _FIELD_ARITH_TMP_NAME
    end

    @testset "Result is fresh allocation, not copy of input" begin
        a_data_before = copy(get_grid_data(a))
        c = a + b
        ensure_layout!(c, :g)
        get_grid_data(c) .= 0.0
        @test get_grid_data(a) ≈ a_data_before
    end

    @testset "_local_data for plain Array" begin
        arr = randn(8)
        @test _local_data(arr) === arr
    end

    @testset "combine_add dispatch" begin
        @test combine_add(1.0, 2.0) == 3.0
        @test combine_add(a, b) isa ScalarField
        @test combine_add(a, 1.0) isa ScalarField
        @test combine_add(1.0, a) isa ScalarField
    end

    @testset "combine_multiply dispatch" begin
        @test combine_multiply(2.0, 3.0) == 6.0
        @test combine_multiply(a, b) isa ScalarField
        @test combine_multiply(a, 2.0) isa ScalarField
        @test combine_multiply(2.0, a) isa ScalarField
    end

    @testset "combine_multiply VF×VF throws" begin
        coords2 = CartesianCoordinates("x", "y")
        dist2 = Distributor(coords2; mesh=(1,), dtype=Float64)
        bx = RealFourier(coords2["x"]; size=4, bounds=(0.0, 2π))
        by = RealFourier(coords2["y"]; size=4, bounds=(0.0, 2π))
        u = VectorField(dist2, "u", (bx, by), Float64)
        v = VectorField(dist2, "v", (bx, by), Float64)
        @test_throws ArgumentError combine_multiply(u, v)
    end
end

@testset "dealiased real-complex multiplication from coefficient layout" begin
    N = 65
    coords = CartesianCoordinates("x")
    dist = Distributor(coords; mesh=(1,), dtype=Float64)
    basis = RealFourier(coords["x"]; size=N, bounds=(0.0, 2π))
    a = ScalarField(dist, "real_operand", (basis,), Float64)
    b = ScalarField(dist, "complex_operand", (basis,), ComplexF64)
    values = cos.(2π .* (0:(N - 1)) ./ N)
    grid_data!(a) .= values
    grid_data!(b) .= 1 + 2im

    for (left, right) in ((a, b), (b, a))
        ensure_layout!(a, :c)
        ensure_layout!(b, :c)
        @test size(get_coeff_data(a)) == (N ÷ 2 + 1,)
        @test size(get_coeff_data(b)) == (N,)
        @test grid_data!(left * right) ≈ (1 + 2im) .* values
    end
end

@testset "ScalarField product is correctly dealiased (no aliasing)" begin
    # REGRESSION GUARD: `a*b` used to multiply on the un-padded grid then apply a 2/3
    # OUTPUT cutoff — input modes in (N/3, N/2] aliased BELOW the cutoff and survived.
    # It now routes through the solver's dealiased-product machinery (3/2-padded). A
    # single mode cos(k0·x) with N/3 < k0 ≤ N/2 squares to 0.5 + 0.5cos(2k0·x); 2k0 is
    # unresolved on the N-grid, so the dealiased square is DC ONLY — no spurious mode.
    coords = CartesianCoordinates("x")
    dist = Distributor(coords; mesh=(1,), dtype=Float64)
    N = 128
    xb = RealFourier(coords["x"]; size=N, bounds=(0.0, 2π))   # >64 ⇒ dealiasing engages
    a = ScalarField(dist, "a", (xb,), Float64)
    ensure_layout!(a, :g)
    xs = collect(range(0, 2π, length=N + 1))[1:N]
    Tarang.get_grid_data(a) .= cos.(50 .* xs)                 # k0=50: N/3≈42 < 50 ≤ N/2=64
    p = a * a
    ensure_layout!(p, :c)
    pc = abs.(Array(Tarang.get_coeff_data(p)))
    @test pc[1] > 1.0                                          # DC present
    # no spurious aliased energy anywhere except DC (the k=28 contamination is gone)
    @test maximum(pc[2:end]) < 1e-8

    # The real Nyquist cosine has a constant term in its square. The signed
    # complex mode reaches -N and projects to zero. Neither leaves Nyquist power.
    for dtype in (Float64, ComplexF64)
        nyquist = ScalarField(dist, "nyquist", (xb,), dtype)
        grid_data!(nyquist) .= [iseven(j) ? 1 : -1 for j in 0:(N - 1)]
        expected = dtype <: Real ? dtype(0.5) : zero(dtype)
        @test grid_data!(nyquist * nyquist) ≈ fill(expected, N) atol=1e-12
    end
end

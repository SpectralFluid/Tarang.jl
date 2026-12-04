using Test
using Tarang

isdefined(@__MODULE__, :_parity_channel_solver) || include("mode_batch_cases.jl")

@testset "3D coupled RK batching parity and gather/scatter" begin
    _check_3d_mode_batch_parity()
end

@testset "3D batching cap includes RK working storage" begin
    solver, _ = _parity_channel_solver_3d(; batched_modes=true)
    step!(solver)
    sps = solver.problem.compiled.subproblems
    fields = solver.timestepper_state.timestepper_data[:_sp_state_fields][2]
    foreach(f -> ensure_layout!(f, :c), fields)
    indices = first(values(Tarang.bucket_subproblems(sps)))
    # A cap that can hold only the matrix pack must not allocate additional
    # full state, equation, and stage matrices beyond that cap.
    solver.base.batched_modes_max_bytes = Tarang.mode_batch_bytes(sps[first(indices)], length(indices))
    plan = Tarang._build_batched_rk_plan(solver, sps, fields)
    @test plan === nothing
end

@testset "RK cap is shared across distinct matrix buckets" begin
    solver, _ = _parity_channel_solver_3d(; batched_modes=true)
    step!(solver)
    sps = solver.problem.compiled.subproblems
    fields = solver.timestepper_state.timestepper_data[:_sp_state_fields][2]
    foreach(f -> ensure_layout!(f, :c), fields)
    live = [sp for sp in sps if sp.M_min !== nothing]
    for sp in live[end-1:end]
        matrix = copy(sp.LHS)
        row = findfirst(r -> iszero(matrix[r, 1]), axes(matrix, 1))
        @test row !== nothing
        matrix[row, 1] = 1.0
        sp.LHS = matrix
    end
    buckets = collect(values(Tarang.bucket_subproblems(sps)))
    @test length(buckets) == 2
    costs = [Tarang.mode_batch_bytes(sps[first(ids)], length(ids)) +
             Tarang._mode_batch_rk_workspace_bytes(sps[first(ids)], length(ids), fields, solver.timestepper.stages)
             for ids in buckets]
    solver.base.batched_modes_max_bytes = maximum(costs)
    plan = Tarang._build_batched_rk_plan(solver, sps, fields)
    @test plan !== nothing
    @test length(plan.batches) == 1
    @test !isempty(plan.leftovers)
    retained = sum(Tarang.mode_batch_bytes(sps[first(b.sp_indices)], b.nmodes) +
                   Tarang._mode_batch_rk_workspace_bytes(sps[first(b.sp_indices)], b.nmodes, fields, solver.timestepper.stages)
                   for b in plan.batches)
    @test retained <= solver.base.batched_modes_max_bytes
end

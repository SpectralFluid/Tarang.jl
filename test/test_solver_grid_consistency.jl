using Test, Tarang

include("solver_grid_consistency_cases.jl")
check_solver_grid_consistency(Tarang.CPU())

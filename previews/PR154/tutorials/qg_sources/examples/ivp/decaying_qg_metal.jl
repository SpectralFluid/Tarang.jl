# Decaying barotropic QG on a 2π square, with eighth-order hyperviscosity.
# Gaussian white noise in potential vorticity sets the initial condition.
# julia --project=@qg-metal examples/ivp/decaying_qg_metal.jl [qg_decaying.jls]
include("common/barotropic_qg_metal.jl")
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 1 || error("Expected one optional output filename")
    run_barotropic_qg(isempty(ARGS) ? "qg_decaying.jls" : only(ARGS); forced=false)
end

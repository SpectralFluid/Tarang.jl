# Barotropic QG on a 2π square, with eighth-order hyperviscosity.
# Gaussian white noise seeds the flow and a stochastic source forces a ring at k = 8.
# julia --project=@qg-metal examples/ivp/forced_qg_metal.jl [qg_forced.jls]
include("common/barotropic_qg_metal.jl")
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 1 || error("Expected one optional output filename")
    run_barotropic_qg(isempty(ARGS) ? "qg_forced.jls" : only(ARGS); forced=true)
end

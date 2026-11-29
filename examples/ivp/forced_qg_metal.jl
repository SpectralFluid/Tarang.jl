# Barotropic QG from Gaussian white noise, with stochastic forcing on a spectral ring.
# julia --project=@qg-metal examples/ivp/forced_qg_metal.jl [qg_forced.jls]
include("common/barotropic_qg_metal.jl")
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 1 || error("Expected one optional output filename")
    run_barotropic_qg(isempty(ARGS) ? "qg_forced.jls" : only(ARGS); forced=true)
end

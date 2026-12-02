# Decaying barotropic QG from Gaussian white noise in potential vorticity.
# julia --project=@qg-metal examples/ivp/decaying_qg_metal.jl [qg_decaying.jls]
include("common/barotropic_qg_metal.jl")
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 1 || error("Expected one optional output filename")
    run_barotropic_qg(isempty(ARGS) ? "qg_decaying.jls" : only(ARGS); forced=false)
end

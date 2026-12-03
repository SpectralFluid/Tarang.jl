# julia --project=docs/figures docs/figures/qg_turbulence.jl SNAPSHOT_DIR [OUTPUT_DIR]
using CairoMakie
using Printf
using Serialization: deserialize

function read_qg_run(path; forced)
    run = deserialize(path)
    all(p -> hasproperty(run, p), (:hyperviscosity_order, :nu8, :forced)) ||
        error("Regenerate $path with the eighth-order QG example before rendering")
    run.hyperviscosity_order == 8 && isfinite(run.nu8) && run.nu8 > 0 ||
        error("Expected positive eighth-order hyperviscosity in $path")
    run.forced == forced || error("The forcing in $path does not match the requested movie")
    (; x, y, time, energy, q) = run
    length(time) == length(energy) > 1 && size(q) == (length(x), length(y), length(time)) ||
        error("Mismatched frame, energy or grid dimensions in $path")
    all(isfinite, q) && all(isfinite, energy) && all(isfinite, time) ||
        error("Nonfinite snapshot in $path")
    all(>(0), diff(time)) && all(>=(0), energy) ||
        error("Expected increasing sample times and nonnegative kinetic energy in $path")
    return run
end

function render_qg_movie(run, stem, title, pv_limit, energy_limit, time_limit)
    (; x, y, time, energy, q) = run
    fig = Figure(size=(960, 600), figure_padding=(25, 27, 17, 20))
    px_per_unit = 1.5  # Export each frame and its poster at 1440 × 900.
    frame = Observable(1)
    Label(fig[0, 1:2], title; halign=:left, font=:bold, fontsize=28, tellwidth=false)
    Label(fig[0, 2], lift(i -> @sprintf("t = %.2f", time[i]), frame);
          halign=:right, font=:regular, fontsize=21, tellwidth=false)
    ticks = ([0, π, 2π], ["0", "π", "2π"])
    field_axis = Axis(fig[1, 1]; title="Potential vorticity", xlabel="x", ylabel="y",
                      xticks=ticks, yticks=ticks, aspect=DataAspect())
    energy_axis = Axis(fig[1, 2]; title="Mean kinetic energy", xlabel="Simulation time",
                       ylabel="Energy per unit mass", ygridvisible=true,
                       ygridcolor=(:black, 0.09))

    # Close the periodic grid so the visible endpoints at 2π match the fields at 0.
    padded = lift(frame) do i
        values = view(q, :, :, i)
        return [values values[:, 1]; transpose(values[1, :]) values[1, 1]]
    end
    cmap = Makie.to_colormap(:balance)
    hm = heatmap!(field_axis, [x; 2π], [y; 2π], padded; colormap=cmap,
                  colorscale=identity, colorrange=(-pv_limit, pv_limit),
                  lowclip=first(cmap), highclip=last(cmap), interpolate=false)
    limits!(field_axis, 0, 2π, 0, 2π)
    Colorbar(fig[2, 1], hm; vertical=false, height=10, label="q",
             ticks=range(-pv_limit, pv_limit; length=5), flipaxis=false, ticklabelsize=14)

    points = Point2f.(time, energy)
    linecolor = "#12675F"
    lines!(energy_axis, lift(i -> points[1:i], frame); color=linecolor, linewidth=3)
    scatter!(energy_axis, lift(i -> [points[i]], frame); color=linecolor, markersize=11,
             strokecolor=:white, strokewidth=1.5)
    limits!(energy_axis, -0.015time_limit, 1.015time_limit, 0, energy_limit)
    Label(fig[2, 2], lift(i -> @sprintf("E = %.4g", energy[i]), frame);
          halign=:left, valign=:top, fontsize=17, color=linecolor, tellwidth=false)
    colsize!(fig.layout, 1, Aspect(1, 1.0))
    colgap!(fig.layout, 30)
    rowgap!(fig.layout, 11)

    record(fig, stem * ".mp4", eachindex(time); framerate=12, compression=19,
           px_per_unit) do i
        frame[] = i
    end
    save(stem * ".png", fig; px_per_unit)
end

function main(args)
    1 <= length(args) <= 2 ||
        error("Usage: julia --project=docs/figures docs/figures/qg_turbulence.jl SNAPSHOT_DIR [OUTPUT_DIR]")
    output = length(args) == 2 ? args[2] : joinpath(@__DIR__, "../src/assets/figures/qg")
    cases = ("decaying", "forced")
    runs = [read_qg_run(joinpath(args[1], "qg_$case.jls"); forced=(case == "forced")) for case in cases]
    runs[1].nu8 == runs[2].nu8 || error("Use the same hyperviscosity coefficient in both QG runs")
    # A fixed limit keeps the late vortices visible despite the initial noise spikes.
    # The triangular colorbar ends mark saturation outside this interval.
    pv_limit = maximum(runs) do run
        magnitudes = vec(abs.(run.q))
        percentile = partialsort!(magnitudes, ceil(Int, 0.98 * length(magnitudes)))
        return ceil(percentile; sigdigits=2)
    end
    energy_limit = 1.06 * maximum(r -> maximum(r.energy), runs)
    time_limit = maximum(r -> last(r.time), runs)
    mkpath(output)
    CairoMakie.activate!()
    theme = Theme(fontsize=17, textcolor="#172B42", backgroundcolor=:white,
                  Axis=(; titlefont=:bold, titlesize=20, titlealign=:left,
                        xticklabelsize=15, yticklabelsize=15, xgridvisible=false,
                        ygridvisible=false, topspinevisible=false, rightspinevisible=false))
    with_theme(theme) do
        for (case, run) in zip(cases, runs)
            title = uppercasefirst(case) * " QG turbulence · eighth-order hyperviscosity"
            render_qg_movie(run, joinpath(output, case), title, pv_limit, energy_limit, time_limit)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end

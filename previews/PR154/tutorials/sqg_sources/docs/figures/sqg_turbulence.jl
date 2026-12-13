# julia --project=docs/figures docs/figures/sqg_turbulence.jl SNAPSHOTS [MOVIE]
using CairoMakie
using Printf: @sprintf
using Serialization: deserialize

function render_sqg_movie(snapshots, movie)
    (; x, y, time, buoyancy, front_strength) = deserialize(snapshots)
    shape = (length(x), length(y), length(time))
    size(buoyancy) == size(front_strength) == shape ||
        error("Expected one buoyancy and gradient field per saved time")
    length(time) > 1 && all(isfinite, time) && all(>(0), diff(time)) ||
        error("Expected at least two increasing sample times")
    all(isfinite, buoyancy) && all(isfinite, front_strength) && minimum(front_strength) >= 0 ||
        error("Invalid SQG fields")

    CairoMakie.activate!()
    fig = Figure(size=(1000, 590), fontsize=17, figure_padding=(24, 24, 16, 18))
    frame = Observable(1)
    Label(fig[0, 1], "Decaying SQG turbulence"; fontsize=28, font=:bold, halign=:left, tellwidth=false)
    Label(fig[0, 2], lift(i -> @sprintf("t = %.2f", time[i]), frame);
          fontsize=23, halign=:right, tellwidth=false)
    ticks = ([0, π, 2π], ["0", "π", "2π"])
    axes = [Axis(fig[1, j]; title, titlealign=:left, xlabel="x", ylabel="y",
                 xticks=ticks, yticks=ticks, aspect=DataAspect(), xgridvisible=false,
                 ygridvisible=false) for (j, title) in enumerate(("Surface buoyancy", "Front strength"))]

    # Close the periodic images at 2π with the row and column at zero.
    function periodic_frame(data, i)
        a = view(data, :, :, i)
        return [a a[:, 1]; transpose(a[1, :]) a[1, 1]]
    end
    xp, yp = [x; 2π], [y; 2π]
    buoyancy_limit = ceil(maximum(abs, buoyancy); sigdigits=2)
    front_limit = ceil(maximum(front_strength); sigdigits=2)
    field = heatmap!(axes[1], xp, yp, lift(i -> periodic_frame(buoyancy, i), frame);
                     colorrange=(-buoyancy_limit, buoyancy_limit), colormap=:balance)
    fronts = heatmap!(axes[2], xp, yp, lift(i -> periodic_frame(front_strength, i), frame);
                      colorrange=(0, front_limit), colorscale=Makie.pseudolog10, colormap=:inferno)
    for ax in axes
        limits!(ax, 0, 2π, 0, 2π)
    end
    Colorbar(fig[2, 1], field; vertical=false, height=12, label="θ", flipaxis=false)
    front_ticks = filter(<=(front_limit), [0, 1, 3, 10, 30, 100, 300, 1000])
    Colorbar(fig[2, 2], fronts; vertical=false, height=12, label="|∇θ|", ticks=front_ticks,
             flipaxis=false)
    colgap!(fig.layout, 30)
    rowgap!(fig.layout, 9)
    mkpath(dirname(abspath(movie)))
    record(fig, movie, eachindex(time); framerate=15, compression=19, px_per_unit=1.2) do i
        frame[] = i
    end
    return movie
end

if abspath(PROGRAM_FILE) == @__FILE__
    1 <= length(ARGS) <= 2 || error("Usage: sqg_turbulence.jl SNAPSHOTS [MOVIE]")
    movie = length(ARGS) == 2 ? ARGS[2] : joinpath(@__DIR__, "../src/assets/figures/sqg/decaying.mp4")
    render_sqg_movie(ARGS[1], movie)
end

# julia --project=docs/figures docs/figures/stochastic_forcing.jl
using CairoMakie
import Tarang

# Match "A first forced step". Keep the grid, metric and target fixed so only
# the distribution of power changes between the four panels.
const CONFIG = (; field_size=(32, 32), domain_size=(2π, 2π),
                energy_injection_rate=0.1, injection_metric=:direct,
                k_forcing=6.0, dk_forcing=1.0)
const SPECTRA = (:ring, :band, :lowk, :kolmogorov)

function spectrum(kind)
    forcing = Tarang.StochasticForcing(; CONFIG..., spectrum_type=kind)
    amplitude = Tarang.get_forcing_spectrum(forcing)
    rate = abs2.(amplitude) ./ (2 * length(amplitude)^2)
    @assert iszero(rate[1, 1])
    @assert sum(rate) ≈ CONFIG.energy_injection_rate
    return 100 .* rate ./ CONFIG.energy_injection_rate
end

# Sample the same spectrum between grid radii, including both sides of
# sharp cutoffs. Match the 2D normalization and check every sampled mode.
function profile(kind, k, power)
    kf, width = CONFIG.k_forcing, CONFIG.dk_forcing
    edges = [0.0, kf - width, kf, kf + width]
    x = sort!(unique!(vcat(k, 0.0:0.04:12.0, prevfloat.(edges[2:end]),
                           nextfloat.(edges))))
    amplitude = Tarang.compute_forcing_spectrum(
        (x,), kf, width, CONFIG.energy_injection_rate,
        (CONFIG.domain_size[1],), kind, Float64; injection_metric=CONFIG.injection_metric)
    samples = searchsortedfirst.(Ref(x), k)
    y = abs2.(amplitude)
    y .*= maximum(power) / maximum(y[samples])
    @assert y[samples] ≈ power
    return x, y
end

function main()
    output = normpath(joinpath(@__DIR__, "../src/assets/figures/forcing"))
    mkpath(output)
    kx, ky = Tarang.build_wavenumbers(CONFIG.field_size, CONFIG.domain_size, Float64)
    radius = sqrt.(kx.^2 .+ ky'.^2)
    shares = map(spectrum, SPECTRA)
    @assert (shares[2] .> 0) == (abs.(radius .- CONFIG.k_forcing) .< CONFIG.dk_forcing)
    @assert count(>(0), shares[2]) == 64

    open(joinpath(output, "forcing_spectra.csv"), "w") do io
        println(io, "kx,ky,k,ring_pct,band_pct,lowk_pct,kolmogorov_pct")
        for j in eachindex(ky), i in eachindex(kx)
            row = (kx[i], ky[j], radius[i, j], (s[i, j] for s in shares)...)
            println(io, join(row, ','))
        end
    end

    # All modes at a given radius have identical power. Plot one sample per
    # distinct radius, keeping every mode in the Fourier maps and CSV.
    indices = unique(i -> radius[i], sortperm(vec(radius)))
    k = radius[indices]
    ix, iy = sortperm(kx), sortperm(ky)
    colors = ("#1765AF", "#BA561A", "#087C72", "#7652A5")
    titles = ("Gaussian ring", "Sharp band", "Low wavenumbers", "Kolmogorov")
    ink, gray = "#172B42", "#536477"
    CairoMakie.activate!()
    fig = Figure(size=(1000, 650), figure_padding=25, backgroundcolor=:white,
                 fontsize=18, textcolor=ink)
    for (i, share) in enumerate(shares)
        row, col = fldmod(i - 1, 2) .+ (1, 1)
        cell = fig[row, col]
        color = colors[i]
        ax = Axis(cell; title=titles[i], titlealign=:left, titlecolor=color,
                  titlesize=22, titlefont=:bold, titlegap=12,
                  xticks=0:2:12, yticks=0:0.4:1.6,
                  xticklabelcolor=gray, yticklabelcolor=gray,
                  xticklabelsize=16, yticklabelsize=16, xgridvisible=false,
                  ygridcolor=(:black, 0.09), bottomspinecolor=gray,
                  topspinevisible=false, rightspinevisible=false, leftspinevisible=false,
                  yticksize=0, xticksize=4, xtickcolor=gray)
        limits!(ax, 0, 12, 0, 1.75)
        vlines!(ax, [CONFIG.k_forcing]; linestyle=:dash, color=(gray, 0.65), linewidth=1.5)
        power = share[indices]
        x, y = profile(SPECTRA[i], k, power)
        band!(ax, x, zero.(y), y; color=(color, 0.13))
        lines!(ax, x, y; color, linewidth=3)
        visible = (k .<= 12) .& (power .> 0.005)
        scatter!(ax, k[visible], power[visible]; color, markersize=6,
                 strokewidth=0.8, strokecolor=:white)

        # Center k = 0 in the inset and retain the discrete Fourier pixels.
        inset = Axis(cell; width=112, height=112, halign=:right, valign=:top,
                     tellwidth=false, tellheight=false, spinewidth=1,
                     topspinecolor="#DFE6EF", bottomspinecolor="#DFE6EF",
                     leftspinecolor="#DFE6EF", rightspinecolor="#DFE6EF")
        hidedecorations!(inset)
        heatmap!(inset, kx[ix], ky[iy], share[ix, iy]; colormap=[:white, color],
                 colorrange=(0, 1.6), interpolate=false, rasterize=3)
        limits!(inset, -10.5, 10.5, -10.5, 10.5)
    end
    Label(fig[1:2, 0], "Share of total input per mode (%)"; rotation=π/2, fontsize=20)
    Label(fig[3, 1:2], "Wavenumber |k|"; fontsize=20)
    rowgap!(fig.layout, 1, 32)
    rowgap!(fig.layout, 2, 12)
    colgap!(fig.layout, 0, 12)
    colgap!(fig.layout, 1, 38)
    save(joinpath(output, "forcing_spectra.svg"), fig)
    save(joinpath(output, "forcing_spectra.png"), fig; px_per_unit=2)
end

main()

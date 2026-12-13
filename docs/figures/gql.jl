# julia --project=docs/figures docs/figures/gql.jl
using CairoMakie
using FFTW: rfft, irfft
import Tarang

const LOW, HIGH = "#1765AF", "#B54B14"
const INK, RULE = "#182F47", "#D9E2EB"
const CUTOFF = 2
const OUTPUT = normpath(joinpath(@__DIR__, "../src/assets/figures/gql"))

function mode_key(pos)
    Legend(pos, [MarkerElement(marker=:circle, color=LOW, markersize=15),
                 MarkerElement(marker=:rect, color=HIGH, markersize=13)],
           ["Low zonal wavenumber (L)", "High zonal wavenumber (H)"];
           orientation=:horizontal, framevisible=false, colgap=36, labelsize=18)
end

function cutoff_figure()
    # An odd grid has no Nyquist endpoint. Mirror the rfft mask so both
    # members of every conjugate pair appear in the signed Fourier plane.
    m = 6
    n = 2m + 1
    gql = Tarang.GQLDecomposition((n, n), (2π, 2π); Λ=0)
    fig = Figure(size=(1000, 418), figure_padding=22)
    for (j, (Λ, title)) in enumerate(((0, "QL"), (CUTOFF, "GQL"), (m, "Full")))
        Tarang.set_cutoff!(gql, Λ)
        mask = Tarang.project_large!(gql, ones(ComplexF64, n ÷ 2 + 1, n))
        @assert count(!iszero, mask) == Tarang.count_large_modes(gql) == (Λ + 1) * n
        ax = Axis(fig[1, j]; title="$title    Λ = $Λ", aspect=DataAspect(),
                  xticks=-m:2:m, yticks=-m:2:m, xlabel=L"k_x", xlabelsize=23, ylabelsize=23,
                  ylabel=j == 1 ? L"k_y" : "", ylabelrotation=0)
        j == 1 || hideydecorations!(ax)
        limits!(ax, -m-0.5, m+0.5, -m-0.5, m+0.5)
        vspan!(ax, -Λ-0.5, Λ+0.5; color=(LOW, 0.08))
        low, high = Point2f[], Point2f[]
        for ky in -m:m, kx in -m:m
            stored_ky = kx < 0 ? -ky : ky
            large = !iszero(mask[abs(kx)+1, mod(stored_ky, n)+1])
            @assert large == (abs(kx) <= Λ)
            push!(large ? low : high, Point2f(kx, ky))
        end
        scatter!(ax, low; color=LOW, marker=:circle, markersize=12)
        scatter!(ax, high; color=HIGH, marker=:rect, markersize=10)
    end
    mode_key(fig[2, 1:3])
    colgap!(fig.layout, 18)
    rowgap!(fig.layout, 6)
    return fig
end

function split_figure()
    # The two waves have the same total wavenumber but different kx.
    n = 64
    x = 2π .* (0:n-1) ./ n
    a = [cos(2xi + 5yj) for xi in x, yj in x]
    b = [0.5cos(5xi + 2yj) for xi in x, yj in x]
    f = a .+ b
    gql = Tarang.GQLDecomposition(size(f), (2π, 2π); Λ=CUTOFF)
    lo, hi = Tarang.decompose!(gql, rfft(f))
    fL, fH = irfft(lo, n), irfft(hi, n)
    @assert fL ≈ a && fH ≈ b && fL + fH ≈ f

    fig = Figure(size=(1000, 360), figure_padding=22)
    ticks = ([0, π, 2π], ["0", "π", "2π"])
    closed = [1:n; 1]
    grid = range(0, 2π; length=n+1)
    panels = (("Original field", f, INK), ("Low   (2, 5)", fL, LOW), ("High   (5, 2)", fH, HIGH))
    for (j, (title, field, color)) in enumerate(panels)
        col = 2j - 1
        ax = Axis(fig[1, col]; title, titlecolor=color, aspect=DataAspect(),
                  xticks=ticks, yticks=ticks, xlabel="x",
                  ylabel=j == 1 ? "y" : "", ylabelrotation=0)
        j == 1 || hideydecorations!(ax)
        hm = heatmap!(ax, grid, grid, field[closed, closed]; colormap=:balance,
                      colorrange=(-1.5, 1.5), interpolate=true, rasterize=2)
        limits!(ax, 0, 2π, 0, 2π)
        if j < 3
            Label(fig[1, col+1], j == 1 ? "=" : "+"; fontsize=32, tellheight=false)
        end
        j == 3 && Colorbar(fig[1, 6], hm; ticks=-1.5:0.5:1.5, width=13)
    end
    colgap!(fig.layout, 10)
    return fig
end

function triad!(ax, x, y, p, q, low; keep)
    # The sum survives when equal input groups feed L or mixed groups feed H.
    wanted_low = low(p) == low(q)
    @assert (low(p + q) == wanted_low) == keep
    for (dx, k, omitted) in ((-113, p, false), (-16, q, false), (112, p + q, !keep))
        color = low(k) ? LOW : HIGH
        scatter!(ax, [Point2f(x+dx, y)]; marker=low(k) ? :circle : :rect,
                 markersize=51, color=omitted ? :white : color,
                 strokecolor=color, strokewidth=2)
        text!(ax, x+dx, y; text=replace(string(k), "-" => "−"), font=:bold,
              align=(:center, :center), color=omitted ? color : :white, fontsize=22)
    end
    text!(ax, x-64, y; text="+", fontsize=26, align=(:center, :center))
    text!(ax, x+48, y; text="→", fontsize=35, align=(:center, :center))
end

function interaction_figure()
    gql = Tarang.GQLDecomposition((32,), (2π,); Λ=CUTOFF)
    mask = Tarang.project_large!(gql, ones(ComplexF64, 32 ÷ 2 + 1))
    low(k) = !iszero(mask[abs(k)+1])
    fig = Figure(size=(1000, 406), figure_padding=20)
    ax = Axis(fig[1, 1])
    hidedecorations!(ax)
    hidespines!(ax)
    limits!(ax, 0, 960, 0, 310)
    for (x, title) in ((95, "Inputs (Λ = $CUTOFF)"), (377, "Kept by GQL"),
                       (760, "Omitted by GQL"))
        text!(ax, x, 284; text=title, align=(:center, :center), font=:bold, fontsize=21)
    end
    hlines!(ax, [85, 170, 255]; color=RULE)
    vlines!(ax, [190, 570]; color=RULE)
    for (label, y, p, q) in (("Low + low", 212, 2, -1),
                              ("High + high", 127, 4, -3),
                              ("High + low", 42, 3, 2))
        text!(ax, 95, y; text=label, align=(:center, :center), fontsize=20)
        triad!(ax, 377, y, p, q, low; keep=true)
        triad!(ax, 760, y, p, -q, low; keep=false)
    end
    mode_key(fig[2, 1])
    rowgap!(fig.layout, 9)
    return fig
end

function main()
    CairoMakie.activate!()
    mkpath(OUTPUT)
    theme = Theme(fontsize=18, textcolor=INK, backgroundcolor=:white,
                  Axis=(; titlefont=:bold, titlesize=21, titlegap=12,
                        xgridvisible=false, ygridvisible=false,
                        xticklabelsize=16, yticklabelsize=16, spinewidth=1,
                        topspinecolor=RULE, bottomspinecolor=RULE,
                        leftspinecolor=RULE, rightspinecolor=RULE))
    with_theme(theme) do
        for (name, plot) in (("cutoff", cutoff_figure), ("split", split_figure),
                             ("interactions", interaction_figure))
            fig = plot()
            save(joinpath(OUTPUT, "$name.svg"), fig)
            save(joinpath(OUTPUT, "$name.png"), fig; px_per_unit=2)
        end
    end
end

main()

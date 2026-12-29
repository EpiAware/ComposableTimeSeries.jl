# # [Latent series in Turing using Bijectors](@id extension-bijectors)
#
# In a [Turing.jl](https://turinglang.org) model, `x ~ model(θ; length)` samples a series as a latent process.
# Turing loads [Bijectors.jl](https://github.com/TuringLang/Bijectors.jl), which maps the series to the scale that the sampler moves on.
# [Set up](@ref setup) shows how to get the packages, which for this page are in `docs/environments/turing`.
#
# Here the expected number of cases each day is a positive random walk, and the reported cases are Poisson around it.
# The walk starts from 1, and `scale` sets the number of cases there.

using ComposableTimeSeries: RandomWalk, link
using Turing
using Random: Xoshiro

walk = link(RandomWalk(), exp)
@model function outbreak(cases)
    σ ~ Exponential(0.2)
    scale ~ LogNormal(3, 1)
    growth ~ walk((; σ); length = length(cases))
    return cases ~ product_distribution(Poisson.(scale .* growth))
end

truth = 20 .* rand(Xoshiro(5), walk((; σ = 0.1); length = 80))
cases = rand.(Xoshiro(2), Poisson.(truth))
chain = sample(
    Xoshiro(3), outbreak(cases), NUTS(500, 0.9), 500;
    progress = false, verbose = false
);

# The band is a 90% interval for the expected cases, and the line is the walk that drew them.

using AlgebraOfGraphics, CairoMakie
using Statistics: quantile

expected = vec(chain[:scale] .* chain[:growth])
at(p) = [quantile(getindex.(expected, t), p) for t in eachindex(cases)]
table = (; t = 1:80, lower = at(0.05), upper = at(0.95), truth, cases)
draw(
    data(table) * (
        mapping(:t, :lower, :upper) * visual(Band; alpha = 0.3) +
            mapping(:t, :truth) * visual(Lines) +
            mapping(:t, :cases) * visual(Scatter; markersize = 6)
    );
    axis = (xlabel = "Day", ylabel = "Cases")
)

# The model can end in [`link`](@ref ComposableTimeSeries.link)s, as here, and the sampler then moves on the scale before them.

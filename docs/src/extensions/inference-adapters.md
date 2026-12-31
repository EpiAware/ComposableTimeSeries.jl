# [Fit with priors using InferenceAdapters](@id extension-inference-adapters)

Give a model priors, and [InferenceAdapters.jl](https://github.com/EpiAware/DistributionsInference.jl) turns it and a series into something a sampler can fit.
This page also uses InferenceAdapters, Wren, Distributions, ADTypes, ForwardDiff, AlgebraOfGraphics and CairoMakie.

Here an autoregression of order 2 is fitted to 400 steps with Wren.
With `stationary = true` the priors are on the partial autocorrelations, which lie in (-1, 1).
The factor `U` of a [`correlate`](@ref ComposableTimeSeries.correlate) model takes an `LKJCholesky` prior.
`FindFiniteDensity` draws the starting point from the prior again when the model has no density there, as a filtered model has none outside its stationary region.

```@example di
using ComposableTimeSeries
using Distributions: Exponential, Uniform
using InferenceAdapters: to_wren, from_inference
using Wren: Wren
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff
using Random: Xoshiro

model = ARIMA(2, 0, 0; stationary = true)
truth = (σ = 1.0, φ = [0.6, 0.3])
y = rand(Xoshiro(4), model(truth; length = 400))

priors = (σ = Exponential(1), φ = Uniform(-1, 1))
prior_model = model((σ = 1.0, φ = zeros(2)); priors)
chain = Wren.nuts(
    Xoshiro(2), to_wren(prior_model, [y]), 500, 1;
    init = Wren.FindFiniteDensity(Wren.FromPrior()),
    adtype = AutoForwardDiff(), progress = false
)
nothing # hide
```

`from_inference` rebuilds the model at each posterior draw, with its coefficients.
The lines mark the values that drew the series.

```@example di
using AlgebraOfGraphics, CairoMakie

fits = from_inference(prior_model, chain; each = true)
names = ["φ₁", "φ₂", "σ"]
draws = (
    value = vcat(
        [f.θ.φ[1] for f in fits], [f.θ.φ[2] for f in fits],
        [f.θ.σ for f in fits]
    ),
    name = repeat(names; inner = length(fits)),
)
draw(
    data(draws) * mapping(:value => "Value"; col = :name) *
        histogram(; bins = 25) +
        data((value = [0.6, 0.3, 1.0], name = names)) *
        mapping(:value; col = :name) *
        visual(VLines; color = :black, linewidth = 2);
    facet = (; linkxaxes = :none)
)
```

`to_turing` gives a Turing model in the same way, and `to_logdensity` a log density for any other sampler or optimiser.

## A series inside a larger model

With a length in place of the data, `to_wren` gives a part of a larger model.
It draws the parameters from their priors, and the steps, and returns the path.
Here daily counts vary from day to day, and their expected value follows a random walk.

```@example di
using ComposableTimeSeries: RandomWalk
using Distributions: LogNormal, Normal
using Wren: @observe, @track, @wren, Dists

@wren function outbreak(cases, growth)
    walk = trend ~ growth
    start ~ Normal(3.0, 1.0)
    @track expected = exp.(start .+ walk)
    for t in eachindex(cases)
        @observe cases[t] ~ Dists.Poisson(expected[t])
    end
end

days = 60
growth = to_wren(RandomWalk(); length = days, priors = (; σ = Exponential(0.2)))
truth = 20 .* exp.(0.1 .* cumsum([0; randn(Xoshiro(5), days - 1)]))
cases = rand.(Xoshiro(2), Dists.Poisson.(truth))
larger = Wren.nuts(
    Xoshiro(3), outbreak(cases, growth), 500, 1;
    adtype = AutoForwardDiff(), progress = false
)
nothing # hide
```

- Build the part once, outside the model, and pass it in.
- The parameters are named after the part, here `trend.σ`, and the standard draws are `trend.z`.
- The path starts from its `history`, zero unless given, so the walk does not compete with `start` for the level.
  `history = [2.0]` starts it from 2, `history = [Normal(2, 1)]` draws the start, and `history = :stationary` starts an `AR` from its own spread.
- A number in `priors` holds a parameter fixed, as in `priors = (; σ = 0.1)`.
- `centred = true` has the sampler draw the steps themselves, not standard draws that are scaled afterwards.
  It is faster where the data say much about each step, and slower where they say little.
- Any model of one series works, and so does a sum, whose priors are named tuples under the names of its blocks.

```@example di
using Statistics: quantile

expected = reduce(hcat, vec(larger[:expected]))
band = (
    day = 1:days, cases, truth,
    lower = [quantile(row, 0.05) for row in eachrow(expected)],
    upper = [quantile(row, 0.95) for row in eachrow(expected)],
)
draw(
    data(band) * (
        mapping(:day, :lower, :upper) * visual(Band; alpha = 0.3) +
            mapping(:day, :truth) * visual(Lines) +
            mapping(:day, :cases) * visual(Scatter; markersize = 6)
    );
    axis = (xlabel = "Day", ylabel = "Cases")
)
```

In Turing, `walk ~ to_submodel(growth)` does the same, with `growth = to_turing(RandomWalk(); length, priors)`.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesInferenceAdaptersExt)]
```

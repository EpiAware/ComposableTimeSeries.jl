# [Fit with priors using DistributionsInference](@id extension-distributions-inference)

Give a model priors, and [DistributionsInference.jl](https://github.com/EpiAware/DistributionsInference.jl) turns it and a series into something a sampler can fit.
Install it from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/EpiAware/DistributionsInference.jl")
```

Here an autoregression of order 2 is fitted to 400 steps with Wren.
With `stationary = true` the priors are on the partial autocorrelations, which lie in (-1, 1).
`FindFiniteDensity` draws the starting point from the prior again when the model has no density there, as a filtered model has none outside its stationary region.

```@example di
using ComposableTimeSeries
using Distributions: Exponential, Uniform
using DistributionsInference: distribution_to_wren, inference_to_distribution
using Wren: Wren
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff
using Random: Xoshiro

model = ARIMA(2, 0, 0; stationary = true)
truth = (θ = Float64[], σ = 1.0, φ = [0.6, 0.3])
y = rand(Xoshiro(4), model(truth; length = 400))

priors = (σ = Exponential(1), φ = Uniform(-1, 1))
prior_model = model((θ = Float64[], σ = 1.0, φ = zeros(2)); priors)
chain = Wren.nuts(
    Xoshiro(2), distribution_to_wren(prior_model, [y]), 500, 1;
    init = Wren.FindFiniteDensity(Wren.FromPrior()),
    adtype = AutoForwardDiff(), progress = false
)
nothing # hide
```

`inference_to_distribution` rebuilds the model at each posterior draw, with its coefficients.
The lines mark the values that drew the series.

```@example di
using AlgebraOfGraphics, CairoMakie

fits = inference_to_distribution(prior_model, chain; each = true)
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

`distribution_to_turing` gives a Turing model in the same way, and `distribution_to_logdensity` a log density for any other sampler or optimiser.

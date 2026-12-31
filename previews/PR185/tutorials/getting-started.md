# Getting started

Build an ARIMA model, simulate a series, score it, then fit the model and forecast.

## Load the package

`ARIMA`, `SARIMA`, `ARIMAX`, `ETS` and the structural models are exported. Import everything else by name.

This page also uses Distributions for the priors, InferenceAdapters, Wren, ADTypes and ForwardDiff to fit the model, and AlgebraOfGraphics and CairoMakie for the plots.

```julia
using ComposableTimeSeries
using ComposableTimeSeries: parameter_space, forecast
using Distributions: Exponential, Uniform, logpdf
using AlgebraOfGraphics, CairoMakie
using Random: Xoshiro
```

## Build a model

A model holds structure only, here the orders of an ARIMA(1, 1, 1) model. `stationary` and `invertible` keep its coefficients where the changes in the series settle around a mean and the noise can be recovered.

```julia
model = ARIMA(1, 1, 1; stationary = true, invertible = true)
keys(parameter_space(model))
```

```ansi
(:θ, :σ, :φ)
```

## Simulate

Parameter values are a named tuple with those keys. The model with its values is a distribution over series, so `rand` draws one.

```julia
θ = (θ = [0.3], σ = 1.0, φ = [0.6])
y = rand(Xoshiro(1), model(θ; length = 140))
draw(
    data((t = eachindex(y), y = y)) * mapping(:t, :y) * visual(Lines);
    axis = (xlabel = "Time", ylabel = "y")
)
```

![](aswiwhg.png){width=600px height=450px}

## Score the series

`logpdf(model(θ), y)` is the log likelihood. Over a grid of values for `φ` it peaks near the value that drew the series, 0.6.

```julia
φs = range(0.0, 0.95; length = 60)
loglik = [logpdf(model(merge(θ, (; φ = [φ]))), y) for φ in φs]
draw(
    data((φ = φs, loglik = loglik)) * mapping(:φ, :loglik) * visual(Lines);
    axis = (xlabel = "φ", ylabel = "Log likelihood")
)
```

![](xhljjcr.png){width=600px height=450px}

## Fit

Priors mark the parameters to estimate. [InferenceAdapters](/extensions/inference-adapters#extension-inference-adapters) turns the model and the first 120 steps into a Wren model, and Wren samples it.

```julia
using InferenceAdapters: to_wren, from_inference
using Wren: Wren
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff

seen = y[1:120]
priors = (θ = Uniform(-1, 1), σ = Exponential(1), φ = Uniform(-1, 1))
prior_model = model((θ = [0.0], σ = 1.0, φ = [0.0]); priors)
chain = Wren.nuts(
    Xoshiro(2), to_wren(prior_model, [seen]), 500, 1;
    adtype = AutoForwardDiff(), progress = false
);
```

## Forecast

`from_inference` gives the fitted model at each posterior draw, and `forecast` draws a path from each. The band holds 90% of the paths, and the dashed line is the rest of the series.

```julia
using Statistics: quantile

fits = from_inference(prior_model, chain; each = true)
paths = [forecast(Xoshiro(i), fit, seen, 20) for (i, fit) in enumerate(fits)]
interval(p) = [quantile(getindex.(paths, t), p) for t in 1:20]
band = (t = 121:140, lower = interval(0.05), upper = interval(0.95))
draw(
    data(band) * mapping(:t, :lower, :upper) * visual(Band; alpha = 0.3) +
        data((t = 1:120, y = seen)) * mapping(:t, :y) * visual(Lines) +
        data((t = 121:140, y = y[121:140])) * mapping(:t, :y) *
        visual(Lines; linestyle = :dash);
    axis = (xlabel = "Time", ylabel = "y")
)
```

![](ffdvjdk.png){width=600px height=450px}

## Next steps

[Composing models](/tutorials/composing-models#composing-models) builds new models from blocks. [Using other packages](/tutorials/using-other-packages#using-other-packages) lists the other ways to filter and fit a model.

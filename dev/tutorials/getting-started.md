# Getting started

Build an ARIMA model, choose its parameters, simulate a series, recover the noise, score the series, then fit and forecast it.

## Load the package

`ARIMA`, `SARIMA`, `ARIMAX`, `ETS` and the structural models are exported. Import everything else by name.

```julia
using ComposableTimeSeries
using ComposableTimeSeries: parameter_space, simulate, innovations, forecast
using Distributions: logpdf
using AlgebraOfGraphics, CairoMakie
using Random: Xoshiro
```

## Build a model

A model is a value that holds structure only, here the orders of an ARIMA(1, 1, 1) model.

```julia
model = ARIMA(1, 1, 1)
```

```ansi
ComposableTimeSeries.Chain{Tuple{ComposableTimeSeries.MA{true, false}, ComposableTimeSeries.AR{false, false}, ComposableTimeSeries.Differencing}}((ComposableTimeSeries.MA{true, false}(1), ComposableTimeSeries.AR{false, false}(1), ComposableTimeSeries.Differencing(1, 1)))
```

Its parameters are a named tuple of TransformVariables.jl transformations, one per parameter.

```julia
parameter_space(model)
```

```ansi
(θ = TransformVariables.ArrayTransformation{TransformVariables.Identity, 1}(asℝ, (1,)), σ = asℝ₊, φ = TransformVariables.ArrayTransformation{TransformVariables.Identity, 1}(asℝ, (1,)))
```

## Choose parameter values

Parameter values are a named tuple with the same keys.

```julia
θ = (θ = [0.3], σ = 1.0, φ = [0.6])
```

```ansi
(θ = [0.3], σ = 1.0, φ = [0.6])
```

## Simulate

`simulate` takes standard normal draws, one per step, and returns the series.

```julia
ε = randn(Xoshiro(1), 120)
y = simulate(model, θ, ε)
```

```ansi
120-element Vector{Float64}:
  0.06193274031408013
  0.39607802076075244
  0.08426251791390366
 -0.2349147188300395
  0.6733707775388853
 -0.032484640762761086
 -0.7530273772184695
 -0.2671902162922469
 -2.506354683663023
 -6.578953223976193
  ⋮
 16.786066639438147
 19.21355197665106
 19.890259256058286
 20.846046823783634
 21.646483521313737
 22.655398589692787
 22.827932264716697
 22.285593076517973
 20.475260338138625
```

`rand(model(θ; length = 120))` draws a series with fresh draws instead.

```julia
draw(
    data((t = eachindex(y), y = y)) * mapping(:t, :y) * visual(Lines);
    axis = (xlabel = "Time", ylabel = "y")
)
```

![](rjrapss.png){width=600px height=450px}

## Recover the noise

`innovations` runs the model backwards and returns the noise, `σ` times the draws.

```julia
innovations(model, θ, y) ≈ θ.σ .* ε
```

```ansi
true
```

## Score the series

The model with parameter values, `model(θ)`, is a distribution over series, and `logpdf` gives the log likelihood of the series. The noise is normal by default.

```julia
logpdf(model(θ), y)
```

```ansi
-165.0202821945135
```

The log likelihood over a grid of values for `φ`, with the other parameters fixed, peaks near the value that generated the series.

```julia
φs = range(0.0, 0.95; length = 60)
loglik_φ = [logpdf(model(merge(θ, (; φ = [φ]))), y) for φ in φs]
draw(
    data((φ = φs, loglik = loglik_φ)) * mapping(:φ, :loglik) * visual(Lines);
    axis = (xlabel = "φ", ylabel = "Log likelihood")
)
```

![](rvoekmj.png){width=600px height=450px}

## Fit

Optimisers work on unconstrained values. The parameter transformations map such a vector to parameter values, so an optimiser can search over the real line.

```julia
using TransformVariables: as, transform
using Optim: Optim, LBFGS
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff

t = as(parameter_space(model))
res = Optim.optimize(
    x -> -logpdf(model(transform(t, x)), y), zeros(3), LBFGS();
    autodiff = AutoForwardDiff()
)
fitted = transform(t, Optim.minimizer(res))
```

```ansi
(θ = [0.5390482432855602], σ = 0.9359650186476227, φ = [0.4997437001461378])
```

The noise scale is close to its true value of 1. The two coefficients trade off against each other, so 120 steps only roughly pin each one down. `AR(p; stationary = true)` and `MA(q; invertible = true)` map unconstrained values through partial autocorrelations instead, so any value gives a stationary autoregression or an invertible moving average.

## Forecast

`forecast` continues the series from the fitted model's state at its end. Given a number of steps it draws one path, and given draws of zero it gives the forecast without further noise.

```julia
point = forecast(model(fitted), y, zeros(20))
paths = [forecast(Xoshiro(i), model(fitted), y, 20) for i in 1:50]
ahead = 121:140
sampled = (
    t = repeat(ahead, 50), y = reduce(vcat, paths),
    path = repeat(1:50; inner = 20),
)
draw(
    data((t = 81:120, y = y[81:120])) * mapping(:t, :y) * visual(Lines) +
        data(sampled) * mapping(:t, :y; group = :path => nonnumeric) *
        visual(Lines; alpha = 0.2) +
        data((t = ahead, y = point)) * mapping(:t, :y) *
        visual(Lines; color = :black);
    axis = (xlabel = "Time", ylabel = "y")
)
```

![](xgdxerc.png){width=600px height=450px}

## Next steps

[Composing models](/tutorials/composing-models#composing-models) builds models from blocks with the verbs, and uses one as a latent process in a larger model. [Using other packages](/tutorials/using-other-packages#using-other-packages) fits models with priors and with samplers.

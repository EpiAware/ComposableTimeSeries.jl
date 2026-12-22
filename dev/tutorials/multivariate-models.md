# Multivariate models

Vector autoregressions, seasonal vector ARIMA models and dynamic factor models describe several series together. The steps are those of [Getting started](/tutorials/getting-started#getting-started).

```julia
using ComposableTimeSeries: VAR, VSARIMA, DynamicFactorModel, Differencing,
    chain, parameter_space, simulate, innovations
using Distributions: MvNormal, logpdf
using GeneralisedFilters: KalmanFilter
using AlgebraOfGraphics, CairoMakie
using Random: Xoshiro
```

## Build a model

`VAR(m, p)` is a vector autoregression over `m` series of order `p`. Each series depends on the past `p` values of every series.

```julia
model = VAR(2, 1)
parameter_space(model)
```

```ansi
(φ = TransformVariables.ArrayTransformation{TransformVariables.Identity, 3}(asℝ, (2, 2, 1)), σ = TransformVariables.ArrayTransformation{TransformVariables.TVExp, 1}(asℝ₊, (2,)))
```

`φ[i, j, l]` is the effect of series `j` at lag `l` on series `i`, and `σ` holds one noise scale per series. Here the first series drives the second, but not the other way round.

```julia
φ = reshape([0.6 0.0; 0.4 0.5], 2, 2, 1)
θ = (; φ, σ = [1.0, 0.5])
```

```ansi
(φ = [0.6 0.0; 0.4 0.5;;;], σ = [1.0, 0.5])
```

## Simulate

Series, draws and history are matrices with one row per series.

```julia
ε = randn(Xoshiro(1), 2, 150)
y = simulate(model, θ, ε)
```

```ansi
2×150 Matrix{Float64}:
 0.0619327  -0.558665   0.750595  0.626297  …   1.93973   2.13586  0.697319
 0.139203    0.117704  -0.952896  0.25648      -0.310688  1.39375  1.7851
```

A long table with one row per series and step suits AlgebraOfGraphics.

```julia
series_table(y) = (
    t = repeat(axes(y, 2); inner = size(y, 1)),
    y = vec(y),
    series = repeat(string.("Series ", axes(y, 1)); outer = size(y, 2)),
)
draw(
    data(series_table(y)) * mapping(:t, :y; color = :series) *
        visual(Lines);
    axis = (xlabel = "Time", ylabel = "y")
)
```

![](gajmada.png){width=600px height=450px}

## Recover the noise

`innovations` subtracts the lagged values mixed by `φ` and returns the noise, `σ` times the draws in each row.

```julia
innovations(model, θ, y) ≈ θ.σ .* ε
```

```ansi
true
```

## Score the series

`model(θ)` is a distribution over matrices of series. The default noise model is a multivariate normal with independent terms, so `logpdf` gives the log likelihood.

```julia
logpdf(model(θ), y)
```

```ansi
-338.98772972957096
```

The log likelihood over a grid of values for the effect of the first series on the second peaks near the value that generated the series.

```julia
coupling(c) = (φ = reshape([0.6 0.0; c 0.5], 2, 2, 1), σ = θ.σ)
effects = range(-0.2, 1.0; length = 60)
loglik = [logpdf(model(coupling(c)), y) for c in effects]
draw(
    data((effect = effects, loglik = loglik)) *
        mapping(:effect, :loglik) * visual(Lines);
    axis = (xlabel = "φ[2, 1, 1]", ylabel = "Log likelihood")
)
```

![](viymgnc.png){width=600px height=450px}

## Correlated noise

The noise model is any distribution over the noise vector at each step. A multivariate normal with a full covariance gives noise that is correlated across series.

```julia
Σ = [1.0 0.3; 0.3 0.25]
correlated = model(θ; noise = θ -> MvNormal(Σ))
logpdf(correlated, y)
```

```ansi
-392.07880091460754
```

## Compose with other blocks

A VAR can be the first block in a `chain`. Here it describes the changes in two series, and `Differencing(1)` sums them.

```julia
integrated = chain(VAR(2, 1), Differencing(1))
levels = rand(Xoshiro(2), integrated(θ; length = 150))
draw(
    data(series_table(levels)) * mapping(:t, :y; color = :series) *
        visual(Lines);
    axis = (xlabel = "Time", ylabel = "Level")
)
```

![](dficaki.png){width=600px height=450px}

The log likelihood of the levels is that of their changes.

```julia
logpdf(integrated(θ), levels) ≈
    logpdf(model(θ), diff(hcat(zeros(2), levels); dims = 2))
```

```ansi
true
```

## Vector SARIMA

`VSARIMA` chains vector moving averages and autoregressions, ordinary and seasonal, with differencing of each series. Its parameters have the keys of `SARIMA`, with an `m × m` coupling per lag in place of each coefficient.

```julia
seasonal = VSARIMA(2, (1, 0, 0), (1, 1, 0), 12)
parameter_space(seasonal)
```

```ansi
(θ = TransformVariables.ArrayTransformation{TransformVariables.Identity, 3}(asℝ, (2, 2, 0)), σ = TransformVariables.ArrayTransformation{TransformVariables.TVExp, 1}(asℝ₊, (2,)), Θ = TransformVariables.ArrayTransformation{TransformVariables.Identity, 3}(asℝ, (2, 2, 0)), φ = TransformVariables.ArrayTransformation{TransformVariables.Identity, 3}(asℝ, (2, 2, 1)), Φ = TransformVariables.ArrayTransformation{TransformVariables.Identity, 3}(asℝ, (2, 2, 1)))
```

Here each series follows its own past month and the same month a year earlier, and the first series drives the second.

```julia
θ_seasonal = (
    θ = zeros(2, 2, 0), σ = [1.0, 0.5], Θ = zeros(2, 2, 0),
    φ = reshape([0.5 0.0; 0.3 0.4], 2, 2, 1),
    Φ = reshape([0.4 0.0; 0.0 0.4], 2, 2, 1),
)
monthly = simulate(seasonal, θ_seasonal, randn(Xoshiro(3), 2, 96))
draw(
    data(series_table(monthly)) * mapping(:t, :y; color = :series) *
        visual(Lines);
    axis = (xlabel = "Month", ylabel = "y")
)
```

![](xrafgwm.png){width=600px height=450px}

The log likelihood is that of the noise, as for the other models.

```julia
logpdf(seasonal(θ_seasonal), monthly)
```

```ansi
-214.2671839314911
```

## Dynamic factor models

A dynamic factor model explains many series with a few latent factors. `DynamicFactorModel(m, k)` loads `k` factors that follow a VAR onto `m` series, each with noise of its own.

```julia
factor_model = DynamicFactorModel(6, 1)
keys(parameter_space(factor_model))
```

```ansi
(:factors, :irregular)
```

Here one persistent factor drives six series, with loadings from 0.5 to 2. The factor's noise scale is fixed at one, as the loadings already set the scale.

```julia
θ_factor = (
    factors = (
        φ = fill(0.9, 1, 1, 1), σ = [1.0],
        Λ = reshape(collect(range(0.5, 2.0; length = 6)), 6, 1),
    ),
    irregular = (φ = zeros(6, 6, 0), σ = fill(0.5, 6)),
)
draws = (
    factors = randn(Xoshiro(4), 1, 100),
    irregular = randn(Xoshiro(5), 6, 100),
)
panel = simulate(factor_model, θ_factor, draws)
draw(
    data(series_table(panel)) * mapping(:t, :y; color = :series) *
        visual(Lines);
    axis = (xlabel = "Time", ylabel = "y")
)
```

![](olgsqur.png){width=600px height=450px}

The model has more noise terms than series, so the noise cannot be recovered from the series. The Kalman filter from GeneralisedFilters.jl gives the log likelihood instead, from the covariance of the initial state, one factor and six irregular terms.

```julia
cov = [i == j ? 1.0 : 0.0 for i in 1:7, j in 1:7]
logpdf(factor_model(θ_factor; filter = KalmanFilter(), cov), panel)
```

```ansi
-677.6090658910542
```

## Next steps

[Using other packages](/tutorials/using-other-packages#using-other-packages) filters and fits models with other packages.

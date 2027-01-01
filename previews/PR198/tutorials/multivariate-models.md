# Multivariate models

Vector autoregressions, seasonal vector ARIMA models and dynamic factor models describe several series together. They are simulated, scored, fitted and forecast as in [Getting started](/tutorials/getting-started#getting-started). This page also uses Distributions, AlgebraOfGraphics and CairoMakie.

```julia
using ComposableTimeSeries: AR, VAR, VSARIMA, DynamicFactorModel, Differencing,
    chain, correlate, simulate, innovations
using Distributions: logpdf
using AlgebraOfGraphics, CairoMakie
using LinearAlgebra: cholesky
using Random: Xoshiro
```

## Vector autoregression

`VAR(m, p)` is a vector autoregression over `m` series of order `p`. `φ[i, j, l]` is the effect of series `j` at lag `l` on series `i`, and `σ` holds one noise scale per series. Here the first series drives the second, but not the other way round.

```julia
model = VAR(2, 1)
θ = (φ = reshape([0.8 0.0; 0.7 0.5], 2, 2, 1), σ = [1.0, 0.3])
y = rand(Xoshiro(1), model(θ; length = 100))

table(y) = (
    t = repeat(axes(y, 2); inner = size(y, 1)), y = vec(y),
    series = repeat(string.(axes(y, 1)); outer = size(y, 2)),
)
lines(y) = data(table(y)) * mapping(:t => "Time", :y; color = :series) *
    visual(Lines)
draw(lines(y))
```

![](lqjrilc.png){width=600px height=450px}

## Score the series

The log likelihood over a grid of values for the effect of the first series on the second peaks near the value that drew them, 0.7.

```julia
effects = range(0.4, 1.0; length = 60)
loglik = map(effects) do c
    logpdf(model((φ = reshape([0.8 0.0; c 0.5], 2, 2, 1), σ = θ.σ)), y)
end
draw(
    data((effect = effects, loglik = loglik)) * visual(Lines) *
        mapping(:effect, :loglik);
    axis = (xlabel = "Effect of series 1 on 2", ylabel = "Log likelihood")
)
```

![](quuywnc.png){width=600px height=450px}

## Correlated noise

`correlate` makes the noise of the series correlated, with a parameter `U` for the correlation. It is the upper triangular factor of the correlation matrix, here for a correlation of 0.9. `innovations` recovers the noise from a series, which shows the correlation.

```julia
together = correlate(model)
θ_together = (; θ..., U = cholesky([1.0 0.9; 0.9 1.0]).U)
z = rand(Xoshiro(2), together(θ_together; length = 200))
e = innovations(together, θ_together, z)
draw(
    data((first = e[1, :], second = e[2, :])) * visual(Scatter) *
        mapping(:first => "Noise in series 1", :second => "Noise in series 2")
)
```

![](hcuwngf.png){width=600px height=450px}

`correlate` also takes a function that gives the correlation matrix, for series related in a known way, such as by distance. To fit the correlations, give `U` a prior such as `LKJCholesky(2, 2.0)`. For noise that is not normal, pass a distribution over the vector of noise at each step, as in `model(θ; noise = θ -> MvTDist(4, Σ))`.

## Compose with other blocks

A VAR can be the first block in a `chain`. Here it describes the changes in two series, and `Differencing(1)` sums them.

```julia
integrated = chain(VAR(2, 1), Differencing(1))
draw(lines(rand(Xoshiro(1), integrated(θ; length = 100))))
```

![](wfnrihy.png){width=600px height=450px}

## Vector SARIMA

`VSARIMA` has the parameters of `SARIMA`, with a matrix of couplings per lag in place of each coefficient. Here each series follows the same month a year earlier, and the first series drives the second. The plot shows the last five of 20 years.

```julia
seasonal = VSARIMA(2, (1, 0, 0), (1, 0, 0), 12)
θ_seasonal = (
    θ = zeros(2, 2, 0), σ = [1.0, 0.3], Θ = zeros(2, 2, 0),
    φ = reshape([0.7 0.0; 0.4 0.5], 2, 2, 1),
    Φ = reshape([0.98 0.0; 0.0 0.98], 2, 2, 1),
)
monthly = rand(Xoshiro(3), seasonal(θ_seasonal; length = 240))
draw(lines(monthly[:, 181:240]))
```

![](hkmpkwi.png){width=600px height=450px}

## Dynamic factor models

`DynamicFactorModel(m, k)` explains `m` series with `k` latent factors that follow a VAR, plus noise of each series' own. Here one factor, in black, drives six series, each with its own loading. The factor's noise scale is one, as the loadings already set the scale.

```julia
factor_model = DynamicFactorModel(6, 1)
θ_factor = (
    factors = (
        φ = fill(0.9, 1, 1, 1), σ = [1.0],
        Λ = reshape(collect(range(0.5, 2.0; length = 6)), 6, 1),
    ),
    irregular = (φ = zeros(6, 6, 0), σ = fill(0.5, 6)),
)
draws = (
    factors = randn(Xoshiro(4), 1, 100), irregular = randn(Xoshiro(5), 6, 100),
)
panel = simulate(factor_model, θ_factor, draws)
factor = simulate(AR(1), (φ = [0.9], σ = 1.0), vec(draws.factors))
draw(
    lines(panel) + data((t = 1:100, y = factor)) *
        mapping(:t => "Time", :y) *
        visual(Lines; color = :black, linewidth = 3)
)
```

![](kmhcdnk.png){width=600px height=450px}

The model has more noise terms than series, so its likelihood comes from the [Kalman filter](/extensions/generalised-filters#extension-generalised-filters).

## Next steps

[Using other packages](/tutorials/using-other-packages#using-other-packages) lists the ways to filter and fit a model.

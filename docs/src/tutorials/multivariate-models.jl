# # [Multivariate models](@id multivariate-models)
#
# This page builds a vector autoregression, a model for several series that affect each other, then a seasonal vector ARIMA model and a dynamic factor model.
# It simulates the series, recovers the noise and scores the series, as [Getting started](@ref getting-started) does for one series.
#
# ## Packages
#
# This page uses ComposableTimeSeries, Distributions, GeneralisedFilters, AlgebraOfGraphics and CairoMakie.

using ComposableTimeSeries: VAR, VSARIMA, DynamicFactorModel, Differencing,
    chain, parameter_space, simulate, innovations
using Distributions: MvNormal, logpdf
using GeneralisedFilters: KalmanFilter
using AlgebraOfGraphics, CairoMakie
using Random: Xoshiro

# ## Build a model
#
# `VAR(m, p)` is a vector autoregression over `m` series of order `p`.
# Each series depends on the past `p` values of every series.

model = VAR(2, 1)
parameter_space(model)

# `φ[i, j, l]` is the effect of series `j` at lag `l` on series `i`, and `σ` holds one noise scale per series.
# Here the first series drives the second, but not the other way round.

φ = reshape([0.6 0.0; 0.4 0.5], 2, 2, 1)
θ = (; φ, σ = [1.0, 0.5])

# ## Simulate
#
# Series, draws and history are matrices with one row per series.

ε = randn(Xoshiro(1), 2, 150)
y = simulate(model, θ, ε)

# A long table with one row per series and step suits AlgebraOfGraphics.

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

# ## Recover the noise
#
# `innovations` subtracts the lagged values mixed by `φ` and returns the noise, `σ` times the draws in each row.

innovations(model, θ, y) ≈ θ.σ .* ε

# ## Score the series
#
# `model(θ)` is a distribution over matrices of series.
# The default noise model is a multivariate normal with independent terms, so `logpdf` gives the log likelihood.

logpdf(model(θ), y)

# The log likelihood over a grid of values for the effect of the first series on the second peaks near the value that generated the series.

coupling(c) = (φ = reshape([0.6 0.0; c 0.5], 2, 2, 1), σ = θ.σ)
effects = range(-0.2, 1.0; length = 60)
loglik = [logpdf(model(coupling(c)), y) for c in effects]
draw(
    data((effect = effects, loglik = loglik)) *
        mapping(:effect, :loglik) * visual(Lines);
    axis = (xlabel = "φ[2, 1, 1]", ylabel = "Log likelihood")
)

# ## Correlated noise
#
# The noise model is any distribution over the noise vector at each step.
# A multivariate normal with a full covariance gives noise that is correlated across series.

Σ = [1.0 0.3; 0.3 0.25]
correlated = model(θ; noise = θ -> MvNormal(Σ))
logpdf(correlated, y)

# ## Compose with other blocks
#
# A VAR leads a chain like any block with noise.
# Here it describes the changes in two series, and `Differencing(1)` sums them.

integrated = chain(VAR(2, 1), Differencing(1))
levels = rand(Xoshiro(2), integrated(θ; length = 150))
draw(
    data(series_table(levels)) * mapping(:t, :y; color = :series) *
        visual(Lines);
    axis = (xlabel = "Time", ylabel = "Level")
)

# The log likelihood of the levels is that of their changes.

logpdf(integrated(θ), levels) ≈
    logpdf(model(θ), diff(hcat(zeros(2), levels); dims = 2))

# ## Vector SARIMA
#
# `VSARIMA` chains vector moving averages and autoregressions, ordinary and seasonal, with differencing of each series.
# Its parameters have the keys of `SARIMA`, with an `m × m` coupling per lag in place of each coefficient.

seasonal = VSARIMA(2, (1, 0, 0), (1, 1, 0), 12)
parameter_space(seasonal)

# Here each series follows its own past month and the same month a year earlier, and the first series drives the second.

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

# The log likelihood is that of the noise, as for the other models.

logpdf(seasonal(θ_seasonal), monthly)

# ## Dynamic factor models
#
# A dynamic factor model explains many series with a few latent factors.
# `DynamicFactorModel(m, k)` loads `k` factors that follow a VAR onto `m` series, each with noise of its own.

factor_model = DynamicFactorModel(6, 1)
keys(parameter_space(factor_model))

# Here one persistent factor drives six series, with loadings from 0.5 to 2.
# The factor's noise scale is fixed at one, as the loadings already set the scale.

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

# The model has more noise terms than series, so the noise cannot be recovered from the series.
# The Kalman filter from GeneralisedFilters.jl gives the log likelihood instead, from the covariance of the initial state, one factor and six irregular terms.

cov = [i == j ? 1.0 : 0.0 for i in 1:7, j in 1:7]
logpdf(factor_model(θ_factor; filter = KalmanFilter(), cov), panel)

# ## Next steps
#
# [Using other packages](@ref using-other-packages) filters and fits models with other packages.

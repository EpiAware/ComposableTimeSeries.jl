# # [Multivariate models](@id multivariate-models)
#
# This page builds a vector autoregression, a model for several series that affect each other, then a seasonal vector ARIMA model.
# It simulates the series, recovers the noise and scores the series, as [Getting started](@ref getting-started) does for one series.
#
# ## Packages
#
# This page uses ComposableTimeSeries, Distributions, AlgebraOfGraphics and CairoMakie.

using ComposableTimeSeries: VAR, VSARIMA, Difference, chain, parameters,
    simulate, innovations
using Distributions: MvNormal, logpdf
using AlgebraOfGraphics, CairoMakie
using Random: Xoshiro

# ## Build a model
#
# `VAR(m, p)` is a vector autoregression over `m` series of order `p`.
# Each series depends on the past `p` values of every series.

model = VAR(2, 1)
parameters(model)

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
# Here it describes the changes in two series, and `Difference(1)` sums them.

integrated = chain(VAR(2, 1), Difference(1))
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
parameters(seasonal)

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

# # [Composing models](@id composing-models)
#
# This page builds models from blocks with the verbs, one section per verb.
# Each verb returns something that behaves as a block, so verbs nest.
# The package is at an early stage, and these names may change.

using ComposableTimeSeries: AR, MA, SeasonalAR, SeasonalMA, Difference,
    RandomWalk, ARIMA, SARIMA, chain, link, observe, simulate, innovations,
    loglik, parameters
using Distributions: Normal, Poisson
using Random: Xoshiro

# ## `chain`
#
# `chain` runs blocks in series: each block's output is the next block's
# input.
# Only the first block may have noise.
# A moving average, then an autoregression without noise of its own, then
# one sum, is an ARIMA(1, 1, 1) model.

model = chain(MA(1), AR(1; noise = false), Difference(1))
keys(parameters(model))

# `ARIMA` builds the same chain and adds a normal noise model as the default
# for `loglik`.

θ = (θ = [0.3], σ = 1.0, φ = [0.6])
ε = randn(Xoshiro(1), 100)
y = simulate(ARIMA(1, 1, 1), θ, ε)
y == simulate(model, θ, ε)

# `innovations` runs the chain backwards and recovers the noise.

innovations(ARIMA(1, 1, 1), θ, y) ≈ θ.σ .* ε

# The log likelihood uses the default noise model of `ARIMA`.
# For the hand-built chain, pass the noise model.

loglik(ARIMA(1, 1, 1), θ, y) ≈ loglik(model, θ, y, θ -> Normal(0, θ.σ))

# Seasonal blocks act at a lag of one period.
# Chaining them with the other blocks multiplies the lag polynomials, which
# is how `SARIMA` is defined.

seasonal = SARIMA((1, 0, 1), (1, 1, 0), 12)
keys(parameters(seasonal))

# ## `link`
#
# `link` passes each output through a function, here `exp` to give a
# positive series.

positive = link(RandomWalk(), exp)
simulate(positive, (; σ = 0.1), randn(Xoshiro(2), 5))

# ## `observe`
#
# `observe` adds an observation model on top of a block.
# Here counts are Poisson with a mean that follows a log-scale random walk.
# Simulation takes uniform draws through the observation quantile.

counts = observe(positive, (μ, θ) -> Poisson(10μ))
ε, u = randn(Xoshiro(3), 30), rand(Xoshiro(4), 30)
cases = simulate(counts, (; σ = 0.1), ε, u)

# `loglik` scores observed counts given the draws of the latent path.

loglik(counts, (; σ = 0.1), cases, ε)

# The API reference lists every block and verb.

# # [Getting started](@id getting-started)
#
# This page takes one model from start to end: build it, choose its parameters, simulate a series, recover the noise and score the series.
#
# ## Packages
#
# This page uses ComposableTimeSeries, Distributions, AlgebraOfGraphics, CairoMakie, TransformVariables, DistributionsInference and LogDensityProblems.
# DistributionsInference installs from GitHub, as `Pkg.add(url = "https://github.com/EpiAware/DistributionsInference.jl")`.
# The [README](https://github.com/EpiAware/ComposableTimeSeries.jl#installation) shows how to install ComposableTimeSeries.
#
# ## Load the package
#
# The named models, such as `ARIMA`, are exported.
# The other functions have generic names, so import them by name.

using ComposableTimeSeries
using ComposableTimeSeries: AR, parameters, simulate, innovations
using Distributions: logpdf
using AlgebraOfGraphics, CairoMakie
using Random: Xoshiro

# ## Build a model
#
# A model is a value that holds structure only, here the orders of an ARIMA(1, 1, 1) model.

model = ARIMA(1, 1, 1)

# Its parameters are a named tuple of TransformVariables.jl transformations, one per parameter.

parameters(model)

# ## Choose parameter values
#
# Parameter values are a named tuple with the same keys.

θ = (θ = [0.3], σ = 1.0, φ = [0.6])

# ## Simulate
#
# `simulate` takes standard normal draws, one per step, and returns the series.

ε = randn(Xoshiro(1), 120)
y = simulate(model, θ, ε)

# `rand(model(θ; length = 120))` draws a series with fresh draws instead.

draw(
    data((t = eachindex(y), y = y)) * mapping(:t, :y) * visual(Lines);
    axis = (xlabel = "Time", ylabel = "y")
)

# ## Recover the noise
#
# `innovations` runs the model backwards and returns the noise, `σ` times the draws.

innovations(model, θ, y) ≈ θ.σ .* ε

# ## Score the series
#
# The model with parameter values, `model(θ)`, is a distribution over series, and `logpdf` gives the log likelihood of the series.
# `ARIMA` has a normal noise model by default.

logpdf(model(θ), y)

# The log likelihood over a grid of values for `φ`, with the other parameters fixed, peaks near the value that generated the series.

φs = range(0.0, 0.95; length = 60)
loglik_φ = [logpdf(model(merge(θ, (; φ = [φ]))), y) for φ in φs]
draw(
    data((φ = φs, loglik = loglik_φ)) * mapping(:φ, :loglik) * visual(Lines);
    axis = (xlabel = "φ", ylabel = "Log likelihood")
)

# ## Work on the unconstrained scale
#
# Samplers and optimisers work on unconstrained values.
# The parameter transformations map such a vector to parameter values, with the log Jacobian of the map.

using TransformVariables: as, transform, transform_and_logjac
t = as(parameters(model))
θ_x, logjac = transform_and_logjac(t, [0.3, 0.0, 0.6])
logpdf(model(θ_x), y) + logjac

# The coefficients of `ARIMA` are unbounded on this scale.
# `AR(p; stationary = true)` maps its unconstrained values through partial autocorrelations instead, so any value gives a stationary autoregression, and `MA(q; invertible = true)` does the same for an invertible moving average.

stationary = as(parameters(AR(2; stationary = true, noise = false)))
transform(stationary, [3.0, -3.0])

# ## Fit with DistributionsInference
#
# Priors given when the model is bound mark the parameters to estimate; the others stay at their values.
# `distribution_to_logdensity` turns the model and the series into a LogDensityProblems.jl log density over those parameters, for any sampler or optimiser that takes one.
# Here a grid finds the posterior mode of `φ`.

using DistributionsInference: distribution_to_logdensity
using LogDensityProblems: logdensity
using Distributions: Normal

prob = distribution_to_logdensity(model(θ; priors = (; φ = Normal(0, 0.5))), [y])
φs[argmax([logdensity(prob, [φ]) for φ in φs])]

# ## Next steps
#
# [Composing models](@ref composing-models) builds models from blocks with the verbs, one section per verb.

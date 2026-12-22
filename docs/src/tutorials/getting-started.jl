# # [Getting started](@id getting-started)
#
# Build an ARIMA model, choose its parameters, simulate a series, recover the noise, score the series, then fit and forecast it.
#
# ## Load the package
#
# `ARIMA`, `SARIMA`, `ARIMAX`, `ETS` and the structural models are exported.
# Import everything else by name.

using ComposableTimeSeries
using ComposableTimeSeries: parameter_space, simulate, innovations, forecast
using Distributions: logpdf
using AlgebraOfGraphics, CairoMakie
using Random: Xoshiro

# ## Build a model
#
# A model is a value that holds structure only, here the orders of an ARIMA(1, 1, 1) model.

model = ARIMA(1, 1, 1)

# Its parameters are a named tuple of TransformVariables.jl transformations, one per parameter.

parameter_space(model)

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
# The noise is normal by default.

logpdf(model(θ), y)

# The log likelihood over a grid of values for `φ`, with the other parameters fixed, peaks near the value that generated the series.

φs = range(0.0, 0.95; length = 60)
loglik_φ = [logpdf(model(merge(θ, (; φ = [φ]))), y) for φ in φs]
draw(
    data((φ = φs, loglik = loglik_φ)) * mapping(:φ, :loglik) * visual(Lines);
    axis = (xlabel = "φ", ylabel = "Log likelihood")
)

# ## Fit
#
# Priors given with the parameter values mark the parameters to estimate.
# DistributionsInference turns the model and the series into a Wren model, and Wren samples it.

using DistributionsInference: distribution_to_wren, inference_to_distribution
using Distributions: Exponential, Normal
using Wren: Wren
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff
using Statistics: mean

priors = (θ = Normal(0, 0.5), σ = Exponential(1), φ = Normal(0, 0.5))
prior_model = model((θ = [0.0], σ = 1.0, φ = [0.0]); priors)
chain = Wren.nuts(
    Xoshiro(2), distribution_to_wren(prior_model, [y]), 500, 1;
    adtype = AutoForwardDiff(), progress = false
)

# `inference_to_distribution` puts the draws back into the model, here at their mean.

fitted = inference_to_distribution(prior_model, chain, mean)
fitted.θ

# The noise scale is close to its true value of 1.
# The two coefficients trade off against each other, so 120 steps only roughly pin each one down.
# [Using other packages](@ref using-other-packages) also fits by maximum likelihood.

# ## Forecast
#
# `forecast` continues the series from the fitted model's state at its end.
# Given a number of steps it draws one path, and given draws of zero it gives the forecast without further noise.

point = forecast(fitted, y, zeros(20))
paths = [forecast(Xoshiro(i), fitted, y, 20) for i in 1:50]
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

# ## Next steps
#
# [Composing models](@ref composing-models) builds models from blocks with the verbs, and uses one as a latent process in a larger model.
# [Using other packages](@ref using-other-packages) filters and fits models in more ways.

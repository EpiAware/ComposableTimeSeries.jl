# # [Getting started](@id getting-started)
#
# This page takes one model from start to end: build it, choose its parameters, simulate a series, recover the noise, score the series, fit it and forecast it.
#
# ## Packages
#
# This page uses ComposableTimeSeries, Distributions, AlgebraOfGraphics, CairoMakie, TransformVariables, Optim, ADTypes and ForwardDiff.
# The [README](https://github.com/EpiAware/ComposableTimeSeries.jl#installation) shows how to install ComposableTimeSeries.
#
# ## Load the package
#
# The named models, such as `ARIMA`, are exported.
# The other functions have generic names, so import them by name.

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
# `ARIMA` has a normal noise model by default.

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
# Optimisers work on unconstrained values.
# The parameter transformations map such a vector to parameter values, so an optimiser can search over the real line.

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

# The noise scale is close to its true value of 1.
# The two coefficients trade off against each other, so 120 steps only roughly pin each one down.
# `AR(p; stationary = true)` and `MA(q; invertible = true)` map unconstrained values through partial autocorrelations instead, so any value gives a stationary autoregression or an invertible moving average.

# ## Forecast
#
# `forecast` continues the series from the fitted model's state at its end, driven by standard draws for the steps ahead.
# Draws of zero give the forecast without further noise, and standard normal draws give sample paths.

point = forecast(model(fitted), y, zeros(20))
paths = [forecast(model(fitted), y, randn(Xoshiro(i), 20)) for i in 1:50]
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
# [Using other packages](@ref using-other-packages) fits models with priors and with samplers.

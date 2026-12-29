# # [Using other packages](@id using-other-packages)
#
# A model with parameter values is a distribution with a log density, which other packages filter and fit.
# Each of these has a page with an example.
#
# - [InferenceAdapters](@ref extension-inference-adapters) fits a model with priors, through Wren or Turing.
# - [Bijectors](@ref extension-bijectors) lets a Turing model sample a series as a latent process.
# - [GeneralisedFilters](@ref extension-generalised-filters) gives the Kalman filter and smoother.
# - [KernelFunctions](@ref extension-kernel-functions) gives the kernels of a Gaussian process for counts.
# - [ComposableFormulas](@ref extension-composable-formulas) takes a series as a term of a formula.
# - [TemporalGPs](@ref extension-temporal-gps) gives an exact Gaussian process for normal noise.
# - [GPU arrays](@ref extension-gpuarrays-core) run many series at once.
#
# Other packages need no extension, as below.
# This page also uses Optim, Distributions, TransformVariables, ADTypes, ForwardDiff, AlgebraOfGraphics and CairoMakie.
#
# ## Maximum likelihood with Optim
#
# TransformVariables maps the parameters to unconstrained values, and Optim maximises the log likelihood over them.

using ComposableTimeSeries
using ComposableTimeSeries: innovations, parameter_space
using Distributions: logpdf
using TransformVariables: as, dimension, transform
using Optim: Optim, LBFGS
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff
using Random: Xoshiro

model = ARIMA(1, 0, 0; stationary = true)
truth = (σ = 0.5, φ = [0.8])
y = rand(Xoshiro(1), model(truth; length = 200))

t = as(parameter_space(model))
fit = Optim.optimize(
    x -> -logpdf(model(transform(t, x)), y), zeros(dimension(t)), LBFGS();
    autodiff = AutoForwardDiff()
)
θ = transform(t, Optim.minimizer(fit))

# ## Check the fit
#
# `innovations` gives the noise that the fitted model leaves.
# It has no pattern over time when the model describes the series.

using AlgebraOfGraphics, CairoMakie

residuals = innovations(model, θ, y)
draw(
    data((t = 1:200, residual = residuals)) * visual(Scatter) *
        mapping(:t => "Time", :residual => "Residual")
)

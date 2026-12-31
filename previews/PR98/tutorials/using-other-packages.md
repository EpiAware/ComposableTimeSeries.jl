# Using other packages

A model with parameter values is a distribution with a log density, which other packages filter and fit. Each of these has a page with an example.
- [InferenceAdapters](/extensions/inference-adapters#extension-inference-adapters) fits a model with priors, through Wren or Turing.

- [Bijectors](/extensions/bijectors#extension-bijectors) lets a Turing model sample a series as a latent process.

- [GeneralisedFilters](/extensions/generalised-filters#extension-generalised-filters) gives the Kalman filter and smoother.

- [KernelFunctions](/extensions/kernel-functions#extension-kernel-functions) gives the kernels of a Gaussian process for counts.

- [ComposableFormulas](/extensions/composable-formulas#extension-composable-formulas) takes a series as a term of a formula.

- [TemporalGPs](/extensions/temporal-gps#extension-temporal-gps) gives an exact Gaussian process for normal noise.

- [GPU arrays](/extensions/gpuarrays-core#extension-gpuarrays-core) run many series at once.

Other packages need no extension, as below. This page also uses Optim, Distributions, TransformVariables, ADTypes, ForwardDiff, AlgebraOfGraphics and CairoMakie.

## Maximum likelihood with Optim

TransformVariables maps the parameters to unconstrained values, and Optim maximises the log likelihood over them.

```julia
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
```

```ansi
(θ = Float64[], σ = 0.5329802595724669, φ = [0.8341574214674933])
```

## Check the fit

`innovations` gives the noise that the fitted model leaves. It has no pattern over time when the model describes the series.

```julia
using AlgebraOfGraphics, CairoMakie

residuals = innovations(model, θ, y)
draw(
    data((t = 1:200, residual = residuals)) * visual(Scatter) *
        mapping(:t => "Time", :residual => "Residual")
)
```

![](jibxrtd.png){width=600px height=450px}

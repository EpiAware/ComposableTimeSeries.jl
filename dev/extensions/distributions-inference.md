# DistributionsInference extension

`ComposableTimeSeriesDistributionsInferenceExt` is loaded automatically when DistributionsInference is available alongside ComposableTimeSeries.

## Scope

`distribution_to_logdensity`, `distribution_to_turing` and `distribution_to_wren` take a model bound to priors. [Using other packages](/tutorials/using-other-packages#using-other-packages) shows each route.

## Public API

ComposableTimeSeriesDistributionsInferenceExt.ComposableTimeSeriesDistributionsInferenceExt

```julia
ComposableTimeSeriesDistributionsInferenceExt
```

The DistributionsInference.jl fit protocol for models with parameter values: one row per scalar parameter, with the priors given when the model is bound, so `distribution_to_logdensity` gives a LogDensityProblems.jl object.

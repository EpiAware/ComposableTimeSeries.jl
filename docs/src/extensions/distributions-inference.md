# [DistributionsInference extension](@id extension-distributions-inference)

`ComposableTimeSeriesDistributionsInferenceExt` is loaded automatically when DistributionsInference is available alongside ComposableTimeSeries.

## Scope

The DistributionsInference.jl fit protocol for models with parameter values: one row per scalar parameter, with the priors given when the model is bound, so `distribution_to_logdensity` gives a LogDensityProblems.jl object.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesDistributionsInferenceExt)]
```

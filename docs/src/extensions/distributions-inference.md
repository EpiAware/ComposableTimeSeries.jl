# [DistributionsInference extension](@id extension-distributions-inference)

`ComposableTimeSeriesDistributionsInferenceExt` is loaded automatically when DistributionsInference is available alongside ComposableTimeSeries.

## Scope

`distribution_to_logdensity`, `distribution_to_turing` and `distribution_to_wren` take a model bound to priors.
[Using other packages](@ref using-other-packages) shows each route.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesDistributionsInferenceExt)]
```

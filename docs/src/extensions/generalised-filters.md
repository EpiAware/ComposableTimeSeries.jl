# [GeneralisedFilters extension](@id extension-generalised-filters)

`ComposableTimeSeriesGeneralisedFiltersExt` is loaded automatically when GeneralisedFilters is available alongside ComposableTimeSeries.

## Scope

- [`linear_gaussian`](@ref ComposableTimeSeries.linear_gaussian) returns a GeneralisedFilters.jl model for its own [filters and smoothers](https://github.com/TuringLang/SSMProblems.jl).
- `logpdf(model(θ; filter = KalmanFilter(), cov), y)` gives the log likelihood.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesGeneralisedFiltersExt)]
```

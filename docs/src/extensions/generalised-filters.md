# [GeneralisedFilters extension](@id extension-generalised-filters)

`ComposableTimeSeriesGeneralisedFiltersExt` is loaded automatically when GeneralisedFilters is available alongside ComposableTimeSeries.

## Scope

Builds GeneralisedFilters.jl linear Gaussian models from the `statespace` arrays of a block, so that its filters and smoothers apply, and scores a series with its Kalman filter through `loglik`.

- [`linear_gaussian`](@ref ComposableTimeSeries.linear_gaussian) returns a plain GeneralisedFilters.jl model for its own [filters and smoothers](https://github.com/TuringLang/SSMProblems.jl).
- `loglik(block, θ, y, KalmanFilter(); cov)` gives the log likelihood.
- The filters do not run on GPU arrays.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesGeneralisedFiltersExt)]
```

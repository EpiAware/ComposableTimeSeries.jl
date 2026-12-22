# GeneralisedFilters extension

`ComposableTimeSeriesGeneralisedFiltersExt` is loaded automatically when GeneralisedFilters is available alongside ComposableTimeSeries.

## Scope
- [`linear_gaussian`](/lib/public#ComposableTimeSeries.linear_gaussian) returns a GeneralisedFilters.jl model for its own [filters and smoothers](https://github.com/TuringLang/SSMProblems.jl).

- `logpdf(model(θ; filter = KalmanFilter(), cov), y)` gives the log likelihood.

## Public API

ComposableTimeSeriesGeneralisedFiltersExt.ComposableTimeSeriesGeneralisedFiltersExt

```julia
ComposableTimeSeriesGeneralisedFiltersExt
```

Builds GeneralisedFilters.jl linear Gaussian models from the `statespace` arrays of a block, so that its filters and smoothers apply, and scores a series with its Kalman filter through `logpdf`.

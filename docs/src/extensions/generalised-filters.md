# [GeneralisedFilters extension](@id extension-generalised-filters)

`ComposableTimeSeriesGeneralisedFiltersExt` is loaded automatically when GeneralisedFilters is available alongside ComposableTimeSeries.

## Scope

Builds GeneralisedFilters.jl linear Gaussian models from the `statespace` arrays of a block, for exact log likelihoods by Kalman filtering.
It gives the methods of [`linear_gaussian`](@ref) and [`kalman_loglik`](@ref).

- `KalmanFilter`, the default, is tested on all seven AD backends.
- `SRKalmanFilter` can be passed as `filter`.
  It is not in the AD tests, and in an earlier comparison its gradients failed on Enzyme and on Mooncake forward mode.
- The model uses `Matrix` storage.
- GeneralisedFilters.jl's Kalman filters index arrays element by element, so they do not run on GPU arrays.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesGeneralisedFiltersExt)]
```

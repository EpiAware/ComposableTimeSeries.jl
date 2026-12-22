# KernelFunctions + TemporalGPs extension

`ComposableTimeSeriesTemporalGPsExt` is loaded automatically when KernelFunctions and TemporalGPs are available alongside ComposableTimeSeries.

## Scope
- [`StateSpaceGP(kernel)`](/lib/public#ComposableTimeSeries.StateSpaceGP) takes `Matern12Kernel()`, `Matern32Kernel()` or `Matern52Kernel()`, with the standard deviation `σ` and length scale `ℓ` as parameters.

- With GeneralisedFilters.jl loaded, the Kalman filter scores it exactly, with the latent path integrated out; `statespace(block, θ).P` is the stationary covariance for `cov`.

- For counts, where the latent path is sampled, use [`HSGP`](/lib/public#ComposableTimeSeries.HSGP).

## Public API

ComposableTimeSeriesTemporalGPsExt.ComposableTimeSeriesTemporalGPsExt

```julia
ComposableTimeSeriesTemporalGPsExt
```

Matérn Gaussian processes as state-space blocks, [`StateSpaceGP`](/lib/public#ComposableTimeSeries.StateSpaceGP), from the stochastic differential equations of TemporalGPs.jl.

# [KernelFunctions + TemporalGPs extension](@id extension-temporal-gps)

`ComposableTimeSeriesTemporalGPsExt` is loaded automatically when KernelFunctions + TemporalGPs is available alongside ComposableTimeSeries.

## Scope

Matérn Gaussian processes as state-space blocks, [`StateSpaceGP`](@ref ComposableTimeSeries.StateSpaceGP), from the stochastic differential equations of TemporalGPs.jl.

- `StateSpaceGP(kernel)` takes `Matern12Kernel()`, `Matern32Kernel()` or `Matern52Kernel()`, with the standard deviation `σ` and length scale `ℓ` as parameters.
- With GeneralisedFilters.jl loaded, the Kalman filter scores it exactly, with the latent path integrated out; `statespace(block, θ).P` is the stationary covariance for `cov`.
- For counts, where the latent path is sampled, use [`HSGP`](@ref ComposableTimeSeries.HSGP).

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesTemporalGPsExt)]
```

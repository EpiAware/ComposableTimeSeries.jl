# Internal Documentation

Documentation for `ComposableTimeSeries`'s internal interface.

## Contents
- [Internal Documentation](internals#Internal-Documentation)
    - [Contents](internals#contents)
    - [Index](internals#index)
    - [Internal API](internals#Internal-API)

## Index
- [`ComposableTimeSeries.Observed`](#ComposableTimeSeries.Observed)

## Internal API

ComposableTimeSeries.Observed

```julia
(observed::Observed)(θ; latent = nothing, length = nothing,
    input = nothing, history = nothing,
    operators = build(observed.block, θ), priors = nothing)
```

The distribution of the observations under an [`observe`](/lib/public#ComposableTimeSeries.observe) model, conditional on the latent draws `latent`.

`logpdf(d, y)` is the log density of `y` given the output from `latent`, and `rand(d)` draws observations through the observation quantile, with fresh latent draws when `latent` is `nothing`. The other keywords are as for a model without observations.

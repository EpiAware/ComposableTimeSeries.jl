# Bijectors extension

`ComposableTimeSeriesBijectorsExt` is loaded automatically when Bijectors is available alongside ComposableTimeSeries, as it is with Turing.

## Scope
- In a Turing model, `y ~ model(θ; length)` samples a series as a latent process.

- The model can end in [`link`](/lib/public#ComposableTimeSeries.link)s, as for a positive series, and the sampler then moves on the scale before them.

- An observed model, a link before the end of a model, and bounded noise are errors.

## Public API

ComposableTimeSeriesBijectorsExt.ComposableTimeSeriesBijectorsExt

```julia
ComposableTimeSeriesBijectorsExt
```

The Bijectors.jl maps between a series and an unconstrained vector, so that a Turing.jl model can sample a series with `y ~ model(θ; length)`. A series is unconstrained already, unless the model ends in a [`link`](/lib/public#ComposableTimeSeries.link), whose inverse is then the map.

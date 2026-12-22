# [Bijectors extension](@id extension-bijectors)

`ComposableTimeSeriesBijectorsExt` is loaded automatically when Bijectors is available alongside ComposableTimeSeries, as it is with Turing.

## Scope

- In a Turing model, `y ~ model(θ; length)` samples a series as a latent process.
- The model can end in [`link`](@ref ComposableTimeSeries.link)s, as for a positive series, and the sampler then moves on the scale before them.
- An observed model, a link before the end of a model, and bounded noise are errors.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesBijectorsExt)]
```

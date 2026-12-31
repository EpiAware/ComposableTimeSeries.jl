# Mooncake extension

`ComposableTimeSeriesMooncakeExt` is loaded automatically when Mooncake is available alongside ComposableTimeSeries.

## Scope

Marks the stored basis of an [`HSGP`](/lib/public#ComposableTimeSeries.HSGP) as constant for Mooncake.jl, so that a gradient does no work for it.

## Public API

The extension's docstrings render here.

ComposableTimeSeriesMooncakeExt.ComposableTimeSeriesMooncakeExt

```julia
ComposableTimeSeriesMooncakeExt
```

Marks the stored basis of an [`HSGP`](/lib/public#ComposableTimeSeries.HSGP), and the making of it, as constant for Mooncake.jl, so that a gradient does no work for either.

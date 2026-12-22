# GPUArraysCore extension

`ComposableTimeSeriesGPUArraysCoreExt` is loaded automatically when GPUArraysCore is available alongside ComposableTimeSeries, as it is with any GPU array package.

## Scope

It applies to an [`observe`](/lib/public#ComposableTimeSeries.observe) model. [GPUs and threads](/tutorials/gpus-and-threads#gpus-and-threads) shows models running on device arrays.

## Public API

ComposableTimeSeriesGPUArraysCoreExt.ComposableTimeSeriesGPUArraysCoreExt

```julia
ComposableTimeSeriesGPUArraysCoreExt
```

Scores observations held on a GPU device in one reduction.

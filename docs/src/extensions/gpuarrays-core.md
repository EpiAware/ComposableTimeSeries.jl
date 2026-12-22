# [GPUArraysCore extension](@id extension-gpuarrays-core)

`ComposableTimeSeriesGPUArraysCoreExt` is loaded automatically when GPUArraysCore is available alongside ComposableTimeSeries, as it is with any GPU array package.

## Scope

It applies to an [`observe`](@ref ComposableTimeSeries.observe) model.
[GPUs and threads](@ref gpus-and-threads) shows models running on device arrays.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesGPUArraysCoreExt)]
```

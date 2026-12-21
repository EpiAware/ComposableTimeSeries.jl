# [GPUArraysCore extension](@id extension-gpuarrays-core)

`ComposableTimeSeriesGPUArraysCoreExt` is loaded automatically when GPUArraysCore is available alongside ComposableTimeSeries, as it is with any GPU array package.

## Scope

Scores the observations of an [`observe`](@ref ComposableTimeSeries.observe) model held on a GPU device in one reduction, where the host method loops over the steps.
[GPUs and threads](@ref gpus-and-threads) shows models running on device arrays.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesGPUArraysCoreExt)]
```

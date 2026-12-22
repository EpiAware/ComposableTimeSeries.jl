# [KernelFunctions extension](@id extension-kernel-functions)

`ComposableTimeSeriesKernelFunctionsExt` is loaded automatically when KernelFunctions is available alongside ComposableTimeSeries.

## Scope

- [`HSGP(kernel; m, n)`](@ref ComposableTimeSeries.HSGP) takes `SqExponentialKernel()`, `ExponentialKernel()`, `Matern32Kernel()` or `Matern52Kernel()`, with the length scale `ℓ` in steps and the standard deviation `σ` as parameters.
- Its basis weights `β` are parameters too, so a sampler such as Wren draws the latent path; [Using other packages](@ref using-other-packages) fits counts this way.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesKernelFunctionsExt)]
```

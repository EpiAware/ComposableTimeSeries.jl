# [KernelFunctions extension](@id extension-kernel-functions)

`ComposableTimeSeriesKernelFunctionsExt` is loaded automatically when KernelFunctions is available alongside ComposableTimeSeries.

## Scope

Hilbert space Gaussian process blocks, [`HSGP`](@ref ComposableTimeSeries.HSGP), weighted by the spectral densities of KernelFunctions.jl kernels.

- `HSGP(kernel; m, n)` takes `SqExponentialKernel()`, `ExponentialKernel()`, `Matern32Kernel()` or `Matern52Kernel()`, with the length scale `ℓ` and standard deviation `σ` as parameters.
- Its basis weights `β` are parameters too, so a sampler such as Wren draws the latent path; [Using other packages](@ref using-other-packages) fits counts this way.
- Forecasting an HSGP is not supported yet.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesKernelFunctionsExt)]
```

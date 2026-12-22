# KernelFunctions extension

`ComposableTimeSeriesKernelFunctionsExt` is loaded automatically when KernelFunctions is available alongside ComposableTimeSeries.

## Scope
- [`HSGP(kernel; m, n)`](/lib/public#ComposableTimeSeries.HSGP) takes `SqExponentialKernel()`, `ExponentialKernel()`, `Matern32Kernel()` or `Matern52Kernel()`, with the length scale `ℓ` in steps and the standard deviation `σ` as parameters.

- Its basis weights `β` are parameters too, so a sampler such as Wren draws the latent path; [Using other packages](/tutorials/using-other-packages#using-other-packages) fits counts this way.

## Public API

ComposableTimeSeriesKernelFunctionsExt.ComposableTimeSeriesKernelFunctionsExt

```julia
ComposableTimeSeriesKernelFunctionsExt
```

The spectral densities of KernelFunctions.jl kernels, for [`HSGP`](/lib/public#ComposableTimeSeries.HSGP) blocks.

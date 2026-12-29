# [Tutorials](@id tutorials)

These pages build, simulate, fit and forecast time series models, for people who know some Julia.

Each page names the other packages that it uses, and you add them as you add this one:

```julia
using Pkg
Pkg.add("ComposableTimeSeries")
```

## Where to start

Start with [Getting started](@ref getting-started), which takes one model from a simulated series to a fit and a forecast.
Then, in any order:

- [Composing models](@ref composing-models) builds models from blocks.
- [Multivariate models](@ref multivariate-models) describes several series that affect each other.
- [GPUs and threads](@ref gpus-and-threads) runs many series at once.
- [Using other packages](@ref using-other-packages) lists the other ways to filter and fit a model, with a page for each.

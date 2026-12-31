# Tutorials

These pages build, simulate, fit and forecast time series models, for people who know some Julia.

Each page names the other packages that it uses, and you add them as you add this one:

```julia
using Pkg
Pkg.add("ComposableTimeSeries")
```

## Where to start

Start with [Getting started](/tutorials/getting-started#getting-started), which takes one model from a simulated series to a fit and a forecast. Then, in any order:
- [Composing models](/tutorials/composing-models#composing-models) builds models from blocks.

- [Multivariate models](/tutorials/multivariate-models#multivariate-models) describes several series that affect each other.

- [GPUs and threads](/tutorials/gpus-and-threads#gpus-and-threads) runs many series at once.

- [Using other packages](/tutorials/using-other-packages#using-other-packages) lists the other ways to filter and fit a model, with a page for each.

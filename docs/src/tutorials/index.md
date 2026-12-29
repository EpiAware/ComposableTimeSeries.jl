# [Tutorials](@id tutorials)

These pages build, simulate, fit and forecast time series models, for people who know some Julia.

## [Set up](@id setup)

Each page names the packages it loads.
The docs environment of the repository has them all, at versions that work together:

```sh
git clone https://github.com/EpiAware/ComposableTimeSeries.jl
cd ComposableTimeSeries.jl
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs
```

The [Turing page](@ref extension-bijectors) has an environment of its own, so use `docs/environments/turing` in place of `docs` for that one.

## Where to start

Start with [Getting started](@ref getting-started), which takes one model from a simulated series to a fit and a forecast.
Then, in any order:

- [Composing models](@ref composing-models) builds models from blocks.
- [Multivariate models](@ref multivariate-models) describes several series that affect each other.
- [GPUs and threads](@ref gpus-and-threads) runs many series at once.
- [Using other packages](@ref using-other-packages) lists the other ways to filter and fit a model, with a page for each.

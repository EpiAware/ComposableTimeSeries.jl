# ComposableTimeSeries.jl

Composable time series models in Julia. The package is at an early stage and under active development.

Each model will be usable in its own right, to fit to data and forecast. Each model will also be usable as part of a larger model, for example as the latent process in [ComposableTuringIDModels](https://github.com/EpiAware/ComposableTuringIDModels.jl).

## Why ComposableTimeSeries?
- Many time series models are built from a few shared parts: autoregression, moving averages, differencing, trends, seasonality and covariates.

- Instead of a separate implementation for each named model, the package will provide these parts as small blocks and a few verbs to combine them.

- Named models such as ARIMA and SARIMA will be constructors that combine blocks in this way.

- All computation will run through the operators in [ComposableRecurrences](https://github.com/EpiAware/ComposableRecurrences.jl), and every block and combination will be tested on all modern automatic differentiation backends.

- Distributions will be passed in rather than fixed, so any object that can be sampled from and scored can be used.

## Getting started

The package is not yet registered. Install it, and its unregistered dependency ComposableRecurrences, from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/EpiAware/ComposableTimeSeries.jl")
```

```ansi
[32m[1m     Cloning[22m[39m git-repo `https://github.com/EpiAware/ComposableTimeSeries.jl`
[32m[1m    Updating[22m[39m git-repo `https://github.com/EpiAware/ComposableTimeSeries.jl`
[32m[1m   Resolving[22m[39m package versions...
[32m[1m   Installed[22m[39m ChangesOfVariables ─ v0.1.11
[32m[1m    Updating[22m[39m `~/work/ComposableTimeSeries.jl/ComposableTimeSeries.jl/docs/Project.toml`
  [90m[c9820dea] [39m[93m~ ComposableTimeSeries v0.1.0 `~/work/ComposableTimeSeries.jl/ComposableTimeSeries.jl` ⇒ v0.1.0 `https://github.com/EpiAware/ComposableTimeSeries.jl#main`[39m[93m [loaded: `/home/runner/work/ComposableTimeSeries.jl/ComposableTimeSeries.jl/src/ComposableTimeSeries.jl` (v0.1.0) expected `/home/runner/.julia/packages/ComposableTimeSeries/4lIpE/src/ComposableTimeSeries.jl` (v0.1.0)][39m
[32m[1m    Updating[22m[39m `~/work/ComposableTimeSeries.jl/ComposableTimeSeries.jl/docs/Manifest.toml`
  [90m[9e997f8a] [39m[92m+ ChangesOfVariables v0.1.11[39m
  [90m[c9820dea] [39m[93m~ ComposableTimeSeries v0.1.0 `~/work/ComposableTimeSeries.jl/ComposableTimeSeries.jl` ⇒ v0.1.0 `https://github.com/EpiAware/ComposableTimeSeries.jl#main`[39m[93m [loaded: `/home/runner/work/ComposableTimeSeries.jl/ComposableTimeSeries.jl/src/ComposableTimeSeries.jl` (v0.1.0) expected `/home/runner/.julia/packages/ComposableTimeSeries/4lIpE/src/ComposableTimeSeries.jl` (v0.1.0)][39m
  [90m[b429d917] [39m[91m- DensityInterface v1.0.0[39m
[32m[1mPrecompiling[22m[39m packages...
   0.5 s[32m  ✓ [39m[90mChangesOfVariables[39m
   0.5 s[32m  ✓ [39m[90mChangesOfVariables → ChangesOfVariablesInverseFunctionsExt[39m
   0.4 s[32m  ✓ [39m[90mLogExpFunctions → LogExpFunctionsChangesOfVariablesExt[39m
   0.7 s[32m  ✓ [39mTransformVariables → ChangesOfVariablesExt
   1.2 s[32m  ✓ [39m[90mChangesOfVariables → ChangesOfVariablesTestExt[39m
   1.4 s[33m  ✓ [39mComposableTimeSeries
   1.1 s[32m  ✓ [39mComposableTimeSeries → ComposableTimeSeriesAdaptExt
   5.8 s[32m  ✓ [39mADFixtures
  8 dependencies successfully precompiled in 10 seconds. 272 already precompiled.
  [33m1[39m dependency precompiled but [33ma different version is currently loaded[39m (ComposableTimeSeries). Restart julia to access the new version. Otherwise, 2 dependents of this package may trigger further precompilation to work with the unexpected version.
```

## Related packages
- [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl) provides the recurrence and convolution operators that every block will run on.

- [ComposableTuringIDModels.jl](https://github.com/EpiAware/ComposableTuringIDModels.jl) builds infectious disease models that will be able to use these models as latent processes.

## Where to learn more

The [roadmap](https://github.com/EpiAware/ComposableTimeSeries.jl/issues/14) sets out what is planned.

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ComposableTimeSeries.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ComposableTimeSeries in your work, please cite it. Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ComposableTimeSeries.jl).

## Code of conduct

Please note that the ComposableTimeSeries project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.

# ComposableTimeSeries.jl

Composable time series models in Julia. The package is at an early stage and under active development.

Each model can be simulated and scored on its own, and fitting and forecasting will follow. Each model will also be usable as part of a larger model, for example as the latent process in [ComposableTuringIDModels](https://github.com/EpiAware/ComposableTuringIDModels.jl).

## Why ComposableTimeSeries?
- Many time series models are built from a few shared parts: autoregression, moving averages, differencing, trends, seasonality and covariates.

- Instead of a separate implementation for each named model, the package provides these parts as small blocks and a few verbs to combine them.

- Named models such as ARIMA and SARIMA are constructors that combine blocks in this way.

- All computation runs through the operators in [ComposableRecurrences](https://github.com/EpiAware/ComposableRecurrences.jl), and every block and combination is tested on all modern automatic differentiation backends.

- Distributions are passed in rather than fixed, so any object with a `Distributions.logpdf` method can be used.

## Getting started

The package is not yet registered. Install it, and its unregistered dependency ComposableRecurrences, from GitHub with the package manager:

```
pkg> add https://github.com/EpiAware/ComposableTimeSeries.jl
```

Simulate an ARIMA(1, 1, 1) series and score it:

```julia
using ComposableTimeSeries: ARIMA, simulate, loglik
θ = (θ = [0.3], σ = 1.0, φ = [0.6])
y = simulate(ARIMA(1, 1, 1), θ, randn(100))
loglik(ARIMA(1, 1, 1), θ, y)
```

```ansi
-139.85047237663173
```

## Related packages
- [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl) provides the recurrence and convolution operators that every block runs on.

- [ComposableTuringIDModels.jl](https://github.com/EpiAware/ComposableTuringIDModels.jl) builds infectious disease models that will be able to use these models as latent processes.

## Where to learn more

The [roadmap](https://github.com/EpiAware/ComposableTimeSeries.jl/issues/14) sets out what is planned.

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ComposableTimeSeries.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ComposableTimeSeries in your work, please cite it. Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ComposableTimeSeries.jl).

## Code of conduct

Please note that the ComposableTimeSeries project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.

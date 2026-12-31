# ComposableTimeSeries.jl

Build, fit and forecast time series models, such as ARIMA and exponential smoothing, from small blocks that also work inside a larger model.

## Why ComposableTimeSeries?
- Autoregression, moving averages, differencing, trends, seasonality and covariates are small blocks, and a few verbs combine them into new models.

- ARIMA, SARIMA, ARIMAX, exponential smoothing, structural, vector autoregressive, INGARCH and GARCH models are built from blocks, and each can be simulated and scored.

- The same models serve as latent processes, such as a growth rate or a seasonal pattern, inside a larger model.

- A model with parameter values is a distribution over series, so any optimiser or sampler that takes a log density can fit it.

- Blocks run on the recurrence and convolution operators of [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl), and gradients are tested on ForwardDiff, ReverseDiff, Enzyme and Mooncake.

- The same operators run many series at once on GPU arrays and across CPU threads.

## Installation

ComposableTimeSeries works on Julia 1.12, 1.13 and later.

```julia
using Pkg
Pkg.add("ComposableTimeSeries")
```

The example below also uses Distributions, AlgebraOfGraphics and CairoMakie.

## Getting started

Give a seasonal ARIMA model its parameter values, and it is a distribution over monthly series. Draw three from it and plot them:

```julia
using ComposableTimeSeries
using Distributions: logpdf
using AlgebraOfGraphics, CairoMakie
using Random: Xoshiro

model = SARIMA((1, 0, 1), (0, 1, 1), 12)
θ = (θ = [0.3], σ = 1.0, Θ = [-0.4], φ = [0.5])
d = model(θ; length = 72)
paths = [rand(Xoshiro(i), d) for i in 1:3]

draw(
    data((
        month = repeat(1:72, 3), y = reduce(vcat, paths),
        series = repeat(string.(1:3), inner = 72),
    )) * mapping(:month, :y, color = :series) * visual(Lines)
)
```

![](dgwtike.png){width=600px height=450px}

Each series repeats a yearly pattern of its own, which grows over the years.

Score the first series:

```julia
logpdf(d, paths[1])
```

```ansi
-105.50785815346642
```

This is the log likelihood of the parameter values, about -105.5. An optimiser or a sampler finds the values that make it large, as [Getting started](/tutorials/getting-started#getting-started) shows.

## Related packages
- [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl) provides the recurrence and convolution operators that blocks run on.

- [EpiAwareADTools.jl](https://github.com/EpiAware/EpiAwareADTools.jl) provides the differentiable matrix square root that filtered forecasts use.

- [GeneralisedFilters.jl](https://github.com/TuringLang/SSMProblems.jl) gives the Kalman filter and smoother for models without an inverse, such as structural models.

- [InferenceAdapters.jl](https://github.com/EpiAware/DistributionsInference.jl) turns a model with priors into a log density for fitting.

## Where to learn more
- [Tutorials](/tutorials/index#tutorials): where to start.

- [Getting started](/tutorials/getting-started#getting-started): a first model, step by step.

- [Composing models](/tutorials/composing-models#composing-models): building models from blocks with the verbs, and using one as a latent process.

- [Multivariate models](/tutorials/multivariate-models#multivariate-models): several series that affect each other.

- [GPUs and threads](/tutorials/gpus-and-threads#gpus-and-threads): many series at once on GPU arrays and across CPU threads.

- [Using other packages](/tutorials/using-other-packages#using-other-packages): filtering and fitting with other packages.
    - [InferenceAdapters](/extensions/inference-adapters#extension-inference-adapters): fit a model with priors.

    - [Turing and Bijectors](/extensions/bijectors#extension-bijectors): sample a series inside a Turing model.

    - [GeneralisedFilters](/extensions/generalised-filters#extension-generalised-filters): the Kalman filter and smoother.

    - [KernelFunctions](/extensions/kernel-functions#extension-kernel-functions): Gaussian processes for counts.

    - [ComposableFormulas](/extensions/composable-formulas#extension-composable-formulas): series as terms of a formula.

    - [TemporalGPs](/extensions/temporal-gps#extension-temporal-gps): exact Gaussian processes.

    - [GPU arrays](/extensions/gpuarrays-core#extension-gpuarrays-core): observation models on a GPU.

- [API reference](lib/public.md): every model, block and verb.

- [Developer documentation](/developer/index#developer-overview): how to contribute.

## Contributors

Thanks to everyone who has contributed.

      Sam Abbott💻

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ComposableTimeSeries.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ComposableTimeSeries in your work, please cite it. Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ComposableTimeSeries.jl).

## Code of conduct

Please note that the ComposableTimeSeries project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.

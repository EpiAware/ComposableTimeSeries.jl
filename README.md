# ComposableTimeSeries.jl <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/logo-dark.svg"><img src="docs/src/assets/logo.svg" width="150" alt="ComposableTimeSeries logo" align="right"></picture>

<!-- badges:start -->
| **Documentation** | **Build Status** | **Code Quality** | **License & DOI** | **Downloads** |
|:-----------------:|:----------------:|:----------------:|:-----------------:|:-------------:|
| [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://composabletimeseries.epiaware.org/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://composabletimeseries.epiaware.org/dev/) | [![Test](https://github.com/EpiAware/ComposableTimeSeries.jl/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ComposableTimeSeries.jl/actions/workflows/test.yaml) [![codecov](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg)](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl) [![AD](https://github.com/EpiAware/ComposableTimeSeries.jl/actions/workflows/ad.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ComposableTimeSeries.jl/actions/workflows/ad.yaml) | [![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl) [![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl) [![JET](https://img.shields.io/badge/%E2%9C%88%EF%B8%8F%20tested%20with%20-%20JET.jl%20-%20red)](https://github.com/aviatesk/JET.jl) | [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) | [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Ftotal_downloads%2FComposableTimeSeries&query=total_requests&label=Downloads)](https://juliapkgstats.com/pkg/ComposableTimeSeries) [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FComposableTimeSeries&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/ComposableTimeSeries) |

| ForwardDiff | ReverseDiff (tape) | ReverseDiff (compiled) | Enzyme forward | Enzyme reverse | Mooncake reverse | Mooncake forward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [![cov ForwardDiff](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-forwarddiff)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-forwarddiff) | [![cov ReverseDiff](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-reversediff)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-reversediff) | [![cov ReverseDiff compiled](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-reversediff-compiled)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-reversediff-compiled) | [![cov Enzyme forward](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-enzyme-forward)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-enzyme-forward) | [![cov Enzyme reverse](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-enzyme-reverse)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-enzyme-reverse) | [![cov Mooncake reverse](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-mooncake-reverse)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-mooncake-reverse) | [![cov Mooncake forward](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-mooncake-forward)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-mooncake-forward) |
<!-- badges:end -->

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
The example below also uses Distributions, and AlgebraOfGraphics and CairoMakie for the plot.
With Julia 1.13 or later:

```julia
using Pkg
Pkg.add(url = "https://github.com/EpiAware/ComposableTimeSeries.jl")
Pkg.add(["Distributions", "AlgebraOfGraphics", "CairoMakie"])
```

With Julia 1.12, or to run the tutorials, clone the repository and use its docs environment, which has the packages that they load:

```sh
git clone https://github.com/EpiAware/ComposableTimeSeries.jl
cd ComposableTimeSeries.jl
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs
```

## Getting started

Give a seasonal ARIMA model its parameter values, and it is a distribution over monthly series.
Draw three from it and plot them:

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

Each series repeats a yearly pattern of its own, which grows over the years.

Score the first series:

```julia
logpdf(d, paths[1])
```

This is the log likelihood of the parameter values, about -105.5.
An optimiser or a sampler finds the values that make it large, as [Getting started](https://composabletimeseries.epiaware.org/dev/tutorials/getting-started) shows.

## Related packages

- [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl) provides the recurrence and convolution operators that blocks run on.
- [EpiAwareADTools.jl](https://github.com/EpiAware/EpiAwareADTools.jl) provides the differentiable matrix square root that filtered forecasts use.
- [GeneralisedFilters.jl](https://github.com/TuringLang/SSMProblems.jl) gives the Kalman filter and smoother for models without an inverse, such as structural models.
- [DistributionsInference.jl](https://github.com/EpiAware/DistributionsInference.jl) turns a model with priors into a log density for fitting.

## Where to learn more

- [Tutorials](https://composabletimeseries.epiaware.org/dev/tutorials/): how to set up, and where to start.
- [Getting started](https://composabletimeseries.epiaware.org/dev/tutorials/getting-started): a first model, step by step.
- [Composing models](https://composabletimeseries.epiaware.org/dev/tutorials/composing-models): building models from blocks with the verbs, and using one as a latent process.
- [Multivariate models](https://composabletimeseries.epiaware.org/dev/tutorials/multivariate-models): several series that affect each other.
- [GPUs and threads](https://composabletimeseries.epiaware.org/dev/tutorials/gpus-and-threads): many series at once on GPU arrays and across CPU threads.
- [Using other packages](https://composabletimeseries.epiaware.org/dev/tutorials/using-other-packages): filtering and fitting with other packages.
  - [DistributionsInference](https://composabletimeseries.epiaware.org/dev/extensions/distributions-inference): fit a model with priors.
  - [Turing and Bijectors](https://composabletimeseries.epiaware.org/dev/extensions/bijectors): sample a series inside a Turing model.
  - [GeneralisedFilters](https://composabletimeseries.epiaware.org/dev/extensions/generalised-filters): the Kalman filter and smoother.
  - [KernelFunctions](https://composabletimeseries.epiaware.org/dev/extensions/kernel-functions): Gaussian processes for counts.
  - [ComposableFormulas](https://composabletimeseries.epiaware.org/dev/extensions/composable-formulas): series as terms of a formula.
  - [TemporalGPs](https://composabletimeseries.epiaware.org/dev/extensions/temporal-gps): exact Gaussian processes.
  - [GPU arrays](https://composabletimeseries.epiaware.org/dev/extensions/gpuarrays-core): observation models on a GPU.
- [API reference](https://composabletimeseries.epiaware.org/dev/lib/public): every model, block and verb.
- [Developer documentation](https://composabletimeseries.epiaware.org/dev/developer/): how to contribute.

## Contributors

Thanks to everyone who has contributed.

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/seabbs"><img src="https://avatars.githubusercontent.com/u/20317649?v=4" width="100px;" alt="Sam Abbott"/><br /><sub><b>Sam Abbott</b></sub></a><br /><a href="https://github.com/EpiAware/ComposableTimeSeries.jl/commits?author=seabbs" title="code">💻</a></td>
    </tr>
  </tbody>
</table>
<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

<!-- standard-sections:start -->
<!-- MANAGED by EpiAwarePackageTools.scaffold — do not edit between the
     markers. These standard sections are re-rendered on every update;
     edit the package-owned sections outside them, or CITATION.cff. -->

## Contributing

We welcome contributions and new contributors!
Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ComposableTimeSeries.jl).
This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ComposableTimeSeries in your work, please cite it.
Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ComposableTimeSeries.jl).

## Code of conduct

Please note that the ComposableTimeSeries project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md).
By contributing, you agree to abide by its terms.
<!-- standard-sections:end -->

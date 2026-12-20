<!-- badges:start -->
| **Documentation** | **Build Status** | **Code Quality** | **License & DOI** | **Downloads** |
|:-----------------:|:----------------:|:----------------:|:-----------------:|:-------------:|
| [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://composabletimeseries.epiaware.org/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://composabletimeseries.epiaware.org/dev/) | [![Test](https://github.com/EpiAware/ComposableTimeSeries.jl/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ComposableTimeSeries.jl/actions/workflows/test.yaml) [![codecov](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg)](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl) [![AD](https://github.com/EpiAware/ComposableTimeSeries.jl/actions/workflows/ad.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ComposableTimeSeries.jl/actions/workflows/ad.yaml) | [![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl) [![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl) [![JET](https://img.shields.io/badge/%E2%9C%88%EF%B8%8F%20tested%20with%20-%20JET.jl%20-%20red)](https://github.com/aviatesk/JET.jl) | [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) | [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Ftotal_downloads%2FComposableTimeSeries&query=total_requests&label=Downloads)](https://juliapkgstats.com/pkg/ComposableTimeSeries) [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FComposableTimeSeries&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/ComposableTimeSeries) |

| ForwardDiff | ReverseDiff (tape) | ReverseDiff (compiled) | Enzyme forward | Enzyme reverse | Mooncake reverse | Mooncake forward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [![cov ForwardDiff](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-forwarddiff)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-forwarddiff) | [![cov ReverseDiff](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-reversediff)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-reversediff) | [![cov ReverseDiff compiled](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-reversediff-compiled)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-reversediff-compiled) | [![cov Enzyme forward](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-enzyme-forward)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-enzyme-forward) | [![cov Enzyme reverse](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-enzyme-reverse)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-enzyme-reverse) | [![cov Mooncake reverse](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-mooncake-reverse)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-mooncake-reverse) | [![cov Mooncake forward](https://codecov.io/gh/EpiAware/ComposableTimeSeries.jl/graph/badge.svg?flag=ad-mooncake-forward)](https://app.codecov.io/gh/EpiAware/ComposableTimeSeries.jl?flags%5B0%5D=ad-mooncake-forward) |
<!-- badges:end -->

# ComposableTimeSeries.jl <img src="docs/src/assets/logo.svg" width="150" alt="ComposableTimeSeries logo" align="right">

Composable time series models in Julia.
The package is at an early stage and under active development.

Each model will be usable in its own right, to fit to data and forecast.
Each model will also be usable as part of a larger model, for example as the latent process in [ComposableTuringIDModels](https://github.com/EpiAware/ComposableTuringIDModels.jl).

## Why ComposableTimeSeries?

- Many time series models are built from a few shared parts: autoregression, moving averages, differencing, trends, seasonality and covariates.
- Instead of a separate implementation for each named model, the package will provide these parts as small blocks and a few verbs to combine them.
- Named models such as ARIMA and SARIMA will be constructors that combine blocks in this way.
- All computation will run through the operators in [ComposableRecurrences](https://github.com/EpiAware/ComposableRecurrences.jl), and every block and combination will be tested on all modern automatic differentiation backends.
- Distributions will be passed in rather than fixed, so any object that can be sampled from and scored can be used.

## Getting started

The package is not yet registered.
Install it, and its unregistered dependency ComposableRecurrences, from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/EpiAware/ComposableTimeSeries.jl")
```

## Related packages

- [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl) provides the recurrence and convolution operators that every block will run on.
- [ComposableTuringIDModels.jl](https://github.com/EpiAware/ComposableTuringIDModels.jl) builds infectious disease models that will be able to use these models as latent processes.

## Where to learn more

The [roadmap](https://github.com/EpiAware/ComposableTimeSeries.jl/issues/14) sets out what is planned.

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

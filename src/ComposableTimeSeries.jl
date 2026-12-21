@doc raw"""
    ComposableTimeSeries

Composable time series models built from small blocks.

Each block is a light specification of one part of a model, such as
autoregression or differencing. Verbs combine blocks into larger models, and
named models such as ARIMA are constructors over blocks and verbs. All
computation runs through the operators in ComposableRecurrences.

# Examples

```jldoctest
using ComposableTimeSeries: AR, simulate
simulate(AR(1), (φ = [0.5], σ = 1.0), [1.0, 0.0])

# output

2-element Vector{Float64}:
 1.0
 0.5
```
"""
module ComposableTimeSeries

# All genuine module-scope `using`/`import` statements live here, in
# the main module file, rather than scattered across included files.
using ComposableRecurrences: Convolution, Pairwise, PerStratum, Recurrence
using Distributions: Normal, logpdf, quantile
using ChangesOfVariables: with_logabsdet_jacobian
using InverseFunctions: NoInverse, inverse
using LinearAlgebra: Diagonal, I
using TransformVariables: as, asℝ, asℝ₊, as𝕀
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS,
    TYPEDEF, TYPEDFIELDS, TYPEDSIGNATURES

# Register the standard EpiAware docstring conventions before any
# docstrings are defined (see src/docstrings.jl).
include("docstrings.jl")

public AbstractBlock, parameters, nstate, nnoise, noise_scale, build, simulate,
    innovations, loglik, AR, MA, SeasonalAR, SeasonalMA, Difference,
    RandomWalk, chain, add, replicate, link, observe, ARIMA, SARIMA, custom,
    Covariates, regress, ARIMAX, statespace, WhiteNoise, DummySeasonal,
    LocalTrend, Cycle, TrigSeasonal, LocalLevelModel, LocalLinearTrendModel,
    BasicStructuralModel, ETS, linear_gaussian, kalman_loglik

include("interface.jl")
include("blocks.jl")
include("verbs.jl")
include("models.jl")
include("custom.jl")
include("covariates.jl")
include("structural.jl")
include("ets.jl")
include("kalman.jl")

end # module ComposableTimeSeries

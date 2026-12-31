@doc raw"""
    ComposableTimeSeries

Composable time series models built from small blocks.

Each block describes one part of a model, such as
autoregression or differencing.
Verbs combine blocks into larger models, and named models such as ARIMA are
constructors over blocks and verbs.

`ARIMA`, `SARIMA`, `ARIMAX`, `ETS` and the structural models are exported.
The other models, the blocks, the verbs and the interface functions are public
but not exported: import them by name, as in
`using ComposableTimeSeries: chain, simulate`.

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

using Adapt: Adapt, adapt
using ComposableRecurrences: ComposableRecurrences, Convolution, Lags,
    Pairwise, PerStratum, Recurrence, Resume, TimeVarying, pressure
using DensityInterface: logdensityof
using Distributions: Distributions, ArrayLikeVariate, Beta, Continuous,
    Dirichlet, Distribution, Matrixvariate, Multivariate, Normal, ccdf,
    product_distribution, quantile
using Random: AbstractRNG, default_rng
using ChangesOfVariables: NoLogAbsDetJacobian, with_logabsdet_jacobian
using InverseFunctions: NoInverse, inverse
using LinearAlgebra: Diagonal, I, LowerTriangular, diag
using LogExpFunctions: log1pexp, logit
using EpiAwareADTools: nondifferentiable, primal, psd_sqrt
using PrecompileTools: @compile_workload, @setup_workload
using TransformVariables: LogJacFlag, NoLogJac, TVScale, VectorTransform,
    as, asℝ, asℝ₊, as𝕀, transform
import TransformVariables: dimension, inverse_at!, inverse_eltype,
    transform_with
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS,
    TYPEDEF, TYPEDFIELDS, TYPEDSIGNATURES

# Register the standard EpiAware docstring conventions before any
# docstrings are defined (see src/docstrings.jl).
include("docstrings.jl")

# Only names unlikely to clash with other packages are exported.
export ARIMA, SARIMA, ARIMAX, ETS, LocalLevelModel, LocalLinearTrendModel,
    BasicStructuralModel

public AbstractBlock, parameter_space, nhistory, nnoise, noise_scale, build,
    simulate, innovations, AR, MA, SeasonalAR, SeasonalMA, Differencing, Mean,
    RandomWalk, chain, blocks, add, replicate, correlate, link, observe, custom,
    Covariates, regress, statespace, WhiteNoise, DummySeasonal, LocalTrend,
    Cycle, TrigSeasonal, linear_gaussian, VAR, VMA, SeasonalVAR, SeasonalVMA,
    VARIMA, VSARIMA, loadings, DynamicFactorModel, forecast, INGARCH, GARCH,
    StochasticVolatility, IntegratedRandomWalk, HSGP, Spline, StateSpaceGP,
    Changepoints, changepoint_timing

# Generic parts: the block interface, lag helpers, verbs and state spaces.
include("kept.jl")
include("interface.jl")
include("lags.jl")
include("partial_autocorrelations.jl")
include("partial_correlations.jl")
include("verbs.jl")
include("statespace.jl")
include("state_blocks.jl")
include("vector_blocks.jl")
include("feedback.jl")

# One file per model or block.
include("models/ar.jl")
include("models/mean.jl")
include("models/var.jl")
include("models/vma.jl")
include("models/seasonal_var.jl")
include("models/seasonal_vma.jl")
include("models/ma.jl")
include("models/seasonal_ar.jl")
include("models/seasonal_ma.jl")
include("models/difference.jl")
include("models/random_walk.jl")
include("models/white_noise.jl")
include("models/dummy_seasonal.jl")
include("models/local_trend.jl")
include("models/cycle.jl")
include("models/trig_seasonal.jl")
include("models/integrated_random_walk.jl")
include("models/ets.jl")
include("models/covariates.jl")
include("models/arima.jl")
include("models/sarima.jl")
include("models/vsarima.jl")
include("models/dynamic_factor_model.jl")
include("models/arimax.jl")
include("models/local_level_model.jl")
include("models/local_linear_trend_model.jl")
include("models/basic_structural_model.jl")
include("models/ingarch.jl")
include("models/garch.jl")

include("regress.jl")
include("loadings.jl")
include("correlate.jl")
include("custom.jl")
include("models/stochastic_volatility.jl")
include("kalman.jl")
include("hsgp.jl")
include("spline.jl")
include("changepoints.jl")
include("state_space_gp.jl")
include("distribution.jl")
include("forecast.jl")
include("values.jl")
include("show.jl")
include("precompile.jl")

end # module ComposableTimeSeries

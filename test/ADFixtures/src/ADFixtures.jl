# Minimal AD-fixture registry implementing the EpiAwarePackageTools
# `ADRegistry` contract: scenarios (each with a ForwardDiff reference), a
# backend list, and broken/skip bookkeeping, consumed by the shared harness
# (`test/ad/setup.jl`). Each block has a log likelihood scenario from
# unconstrained values and a simulation scenario through its forward
# operator.
module ADFixtures

using ADTypes: AutoForwardDiff, AutoReverseDiff, AutoEnzyme, AutoMooncake,
    AutoMooncakeForward
using DifferentiationInterface: DifferentiationInterface, Constant
import DifferentiationInterfaceTest as DIT
import ForwardDiff, ReverseDiff, Enzyme, Mooncake
# Loaded only for its method invalidations, which DataFrames brings into the
# docs build. With them in place, Enzyme failed to compile the
# Cholesky factor in `psd_sqrt`, so the scenarios run with them too.
import SentinelArrays
using ComposableTimeSeries: AR, MA, Differencing, RandomWalk, ARIMA, SARIMA,
    add, replicate, link, observe, parameter_space, simulate, innovations,
    forecast
using ComposableTimeSeries: custom, chain, ARIMAX, Covariates, VAR, VMA,
    SeasonalVMA, VSARIMA, DynamicFactorModel, IntegratedRandomWalk,
    SeasonalAR, SeasonalMA, SeasonalVAR, VARIMA, regress, loadings
using ComposableTimeSeries: LocalTrend, Cycle, TrigSeasonal, DummySeasonal,
    BasicStructuralModel, statespace, ETS, LocalLevelModel, WhiteNoise,
    LocalLinearTrendModel
using ComposableTimeSeries: INGARCH, GARCH, StochasticVolatility, HSGP, Spline,
    StateSpaceGP, Changepoints, Replicate, correlate
using KernelFunctions: Matern32Kernel, Matern52Kernel, PeriodicKernel,
    SqExponentialKernel
using TemporalGPs: TemporalGPs
using PrecompileTools: @compile_workload
using GeneralisedFilters: KalmanFilter
using ComposableRecurrences: ComposableRecurrences, Recurrence, Convolution
using Distributions: MvNormal, Normal, Poisson, Exponential, InverseGamma,
    LKJCholesky, Uniform, logpdf, truncated
using InferenceAdapters: InferenceAdapters, reconstruct_rows, to_wren
using ComposableFormulas: predictor
using StatsModels: @formula
using Wren: Wren, @observe, @wren
using StableRNGs: StableRNG
using TransformVariables: as, asℝ, asℝ₊, as𝕀, dimension, transform,
    transform_and_logjac

export scenarios, backends, broken_scenario_names,
    backend_broken_scenarios, backend_skip_scenarios, reference_skip_scenarios,
    reactant_broken_scenarios

_diagonal(v, n) = [i == j ? v : 0.0 for i in 1:n, j in 1:n]

# ForwardDiff reference gradient for a scenario function.
function _reference(f, θ, contexts)
    return DifferentiationInterface.gradient(
        f, AutoForwardDiff(), θ, contexts...
    )
end

# The log likelihood of `y` with a Gaussian noise model, from
# unconstrained values `x`, plus the log Jacobian.
function _loglik(x, block, y)
    θ, lj = transform_and_logjac(as(parameter_space(block)), x)
    return logpdf(block(θ; noise = θ -> Normal(0, θ.σ)), y) + lj
end

# One coefficient for each step, then the log scale.
function _varying_values(x, key)
    c = reshape(x[1:(end - 1)], 1, length(x) - 1)
    return NamedTuple{(key, :σ)}((c, exp(x[end])))
end
_varying_loglik(x, block, key, y) = logpdf(block(_varying_values(x, key)), y)
function _varying_simulate(x, block, key, ε)
    return sum(abs2, simulate(block, _varying_values(x, key), ε))
end

# A summary of the path simulated from fixed draws `ε`.
function _simulate(x, block, ε)
    θ = transform(as(parameter_space(block)), x)
    return sum(abs2, simulate(block, θ, ε))
end

# Julia can work out parts of a block in a constant global at compile time.
const _GLOBAL_HSGP = HSGP(Matern32Kernel(); m = 12, n = 50)
const _GLOBAL_SERIES = 1 .+ sin.(1:20) ./ 2
const _GLOBAL_PAST = cos.(1:2)
function _loglik_after(x, block, y, h)
    θ = transform(as(parameter_space(block)), x)
    return logpdf(block(θ; history = h), y)
end
function _simulate_after(x, block, ε, h)
    θ = transform(as(parameter_space(block)), x)
    return sum(abs2, simulate(block, θ, ε; history = h))
end
_global_loglik(x, block) =
    _loglik_after(x, block, _GLOBAL_SERIES, _GLOBAL_PAST)
const _GLOBAL_PASTS = (cos.(1:1), sin.(1:1), cos.(2:2))
# Julia works out more of the history at compile time with the block built here.
function _global_arima_loglik(x)
    block = ARIMA(1, 1, 1)
    θ = transform(as(parameter_space(block)), x)
    return logpdf(block(θ; history = _GLOBAL_PASTS), _GLOBAL_SERIES)
end
const _GLOBAL_SUM_PAST = (a = _GLOBAL_PAST, b = cos.(1:1))

# A spectral density that holds one of the values differentiated.
function _hsgp_density(x, rest...)
    block = chain(HSGP(ξ -> x[3] * exp(-ξ^2); m = 12, n = 50), rest...)
    θ = transform(as(parameter_space(block)), x)
    return sum(abs2, simulate(block, θ, nothing))
end

# A spectral density that holds a number that is not differentiated.
function _hsgp_scaled(x, widths)
    w = only(widths)
    gp = HSGP(
        ξ -> w * sqrt(2π) * exp(-2 * (π * w * ξ)^2); m = 12, n = 50
    )
    return _simulate(x, gp, nothing)
end

# A boundary factor among the values differentiated, `1 + exp(x[1])`.
function _hsgp_boundary(x)
    gp = HSGP(Matern32Kernel(); m = 12, n = 50, c = 1 + exp(x[1]))
    return _simulate(x[2:end], chain(gp, Differencing(1)), nothing)
end

# The steps after the path that the parameters give.
function _hsgp_forecast(x, block)
    θ = transform(as(parameter_space(block)), x)
    path = simulate(block, θ, nothing)
    return sum(abs2, forecast(block(θ), path, 5))
end

# A summary of the differenced block's output and inverse for input `x`.
function _difference(x, block)
    y = simulate(block, (;), nothing; input = x)
    return sum(abs2, y) + sum(abs2, innovations(block, (;), y))
end

# A summary of a noise-free block's output for input `u`.
function _driven(x, block, u)
    θ = transform(as(parameter_space(block)), x)
    return sum(abs2, simulate(block, θ, nothing; input = u))
end

# The log likelihood of a block given covariates `X`, with a Gaussian noise
# model.
function _regress_loglik(x, model, y, X)
    θ, lj = transform_and_logjac(as(parameter_space(model)), x)
    return logpdf(model(θ; input = X, noise = θ -> Normal(0, θ.σ)), y) + lj
end

# The log likelihood with a given input and history.
function _loglik_given(x, block, y, u, h)
    θ, lj = transform_and_logjac(as(parameter_space(block)), x)
    ℓ = logpdf(block(θ; input = u, history = h, noise = θ -> Normal(0, θ.σ)), y)
    return ℓ + lj
end

# A summary of the innovations alone.
function _innovations(x, block, y)
    θ = transform(as(parameter_space(block)), x)
    return sum(abs2, innovations(block, θ, y))
end

# The log likelihood of a named model with its default noise, from
# unconstrained values, plus the log Jacobian.
function _model_loglik(x, model, y)
    θ, lj = transform_and_logjac(as(parameter_space(model)), x)
    return logpdf(model(θ), y) + lj
end

# Models started from a history that is a constant of the caller, as a fit that
# gives the first level has. A scenario holds arrays alone, so it builds a
# history of several, and passes it on inline: Enzyme otherwise needs runtime
# activity for the tuple.
@inline function _simulate_from(x, model, ε, history)
    θ = transform(as(parameter_space(model)), x)
    return sum(abs2, simulate(model, θ, ε; history))
end
@inline function _loglik_from(x, model, y, history)
    θ = transform(as(parameter_space(model)), x)
    return logpdf(model(θ; history), y)
end
@inline function _forecast_from(x, model, y, ε, history)
    θ = transform(as(parameter_space(model)), x)
    return sum(abs2, forecast(model(θ; history), y, ε))
end
@inline function _regression_forecast_from(x, model, y, X, ε, history)
    θ = transform(as(parameter_space(model)), x)
    d = model(θ; input = X, history)
    return sum(abs2, forecast(d, y, ε; input = X[:, eachindex(ε)]))
end

# The counts `k` given latent draws, which follow the parameters in `x`.
function _latent_counts(x, model, k)
    θ = transform(as(parameter_space(model)), x[1:2])
    ε = x[3:end]
    return logpdf(model(θ; latent = ε), k) - sum(abs2, ε) / 2
end

# Values of the parameters of a formula, off the point where a fit starts.
function _formula_point(R)
    x = reduce(
        vcat, vec(collect(row.value))
            for row in InferenceAdapters.parameter_rows(R)
    )
    return x .+ 0.1 .* sin.(eachindex(x))
end

# The arrays of the given sizes that `x` holds end to end.
_split(x) = ()
@inline function _split(x, size, sizes...)
    n = prod(size)
    return (reshape(x[1:n], size), _split(x[(n + 1):end], sizes...)...)
end

# These forecasts from a history with every input in `z`. The last block of an
# ARIMA(1, 0, 1) has no history.
@inline function _fitted_link_forecast(z, model)
    x, y, ε, h1, h2, none = _split(z, (3,), (12,), (3,), (1,), (1,), (0,))
    return _forecast_from(x, model, exp.(y), ε, ((h1, h2, none), none))
end
@inline function _fitted_regression_forecast(z, model)
    x, y, X, ε, h1, h2, hx, none = _split(
        z, (7,), (12,), (2, 12), (3,), (1,), (1,), (2, 1), (0,)
    )
    history = ((h1, h2, none), hx)
    return _regression_forecast_from(x, model, y, X, ε, history)
end

# A summary of the forecast with draws `ε` after the series `y`.
function _forecast(x, model, y, ε)
    θ = transform(as(parameter_space(model)), x)
    return sum(abs2, forecast(model(θ), y, ε))
end

# A summary of the Kalman-filtered forecast with draws `ε` and state draws
# `ε0` after the series `y`.
function _filtered_forecast(x, model, y, ε, ε0, cov)
    θ = transform(as(parameter_space(model)), x)
    d = model(θ; filter = KalmanFilter(), cov)
    return sum(abs2, forecast(d, y, ε; ε0))
end

# The log likelihood of observations `y` given the latent draws `ε`.
function _observed_loglik(x, model, y, ε)
    θ = transform(as(parameter_space(model)), x)
    return logpdf(model(θ; latent = ε), y)
end

# Observation models for the feedback blocks: counts at a mean and
# residuals at a variance.
_poisson(λ, θ) = Poisson(λ)
_residual(v, θ) = Normal(0, sqrt(v))

# A summary of a sum's path from fixed draws for each block.
function _sum_simulate(x, model, ε1, ε2)
    θ = transform(as(parameter_space(model)), x)
    return sum(abs2, simulate(model, θ, (level = ε1, cycle = ε2)))
end

# A summary of a factor model's path from fixed draws for the factors and
# the irregular terms.
function _factor_simulate(x, model, εf, εi)
    θ = transform(as(parameter_space(model)), x)
    return sum(abs2, simulate(model, θ, (factors = εf, irregular = εi)))
end

# A user's modifier: exponential smoothing then a soft cap.
struct SmoothCap{A, C}
    a::A
    c::C
end
ComposableRecurrences.init(::SmoothCap, θ, history) = last(history)
function ComposableRecurrences.step(::SmoothCap, θ, v, s)
    s′ = θ.a * s + (1 - θ.a) * v
    return θ.c * tanh(s′ / θ.c), s′
end

const _capped = custom(
    θ -> Recurrence(θ.φ; modifiers = (SmoothCap(θ.a, θ.c),));
    parameter_space = (φ = as(Vector, asℝ, 1), σ = asℝ₊, a = as𝕀, c = asℝ₊),
    nhistory = 1
)
const _custom_ar = custom(
    θ -> Recurrence(θ.φ); inverse = θ -> Convolution(vcat(1.0, -θ.φ)),
    parameter_space = (φ = as(Vector, asℝ, 2), σ = asℝ₊), nhistory = 2
)

# The log likelihood of a regression given covariates `X`.
function _regression_loglik(x, model, y, X)
    θ, lj = transform_and_logjac(as(parameter_space(model)), x)
    return logpdf(model(θ; input = X), y) + lj
end

# A summary of the basic structural model's path from draws per component.
function _structural(x, model, εt, εs, εi)
    θ = transform(as(parameter_space(model)), x)
    y = simulate(model, θ, (trend = εt, season = εs, irregular = εi))
    return sum(abs2, y)
end

# A summary of the state-space arrays, as the Kalman filter reads them.
function _statespace(x, model)
    ss = statespace(model, transform(as(parameter_space(model)), x))
    return sum(abs2, ss.T) + sum(abs2, ss.R) + sum(abs2, ss.Q)
end

# The log density of InferenceAdapters.jl's problem at `x`.
_fit_logdensity(x, prob) = InferenceAdapters.logdensity(prob, x)

# The log density of a series under the model rebuilt by the
# InferenceAdapters.jl protocol at the estimated values `x`.
function _fit_logpdf(x, y, model)
    return logpdf(InferenceAdapters.reconstruct_rows(model(), x), y)
end

# The log density of a Wren model at unconstrained values `x`.
_wren_lp(x, model) = Wren.lp(model, x)
@wren function _larger(part, y)
    path = steps ~ part
    level ~ Normal(0.0, 5.0)
    @observe y ~ MvNormal(level .+ vec(path), 0.5)
end

# The correlation of three series that are one step apart in a line.
const _DISTANCE = [abs(i - j) for i in 1:3, j in 1:3]
_near(θ) = exp.(-_DISTANCE ./ θ.ℓ)

function _factor(x, t)
    U, ℓ = transform_and_logjac(t, x)
    return sum(abs2, U .+ (1:size(U, 1))) + ℓ
end
function _correlated_fit()
    θ = (φ = zeros(2, 2, 1), σ = ones(2), U = [1.0 0.0; 0.0 1.0])
    priors = (φ = Normal(), σ = Exponential(1), U = LKJCholesky(2, 2.0))
    return correlate(VAR(2, 1))(θ; priors)
end
# The path of a part whose steps the sampler draws, and their density.
function _steps(x, part)
    path = reconstruct_rows(part, x)
    return sum(abs2, path) +
        InferenceAdapters.extra_logprior(part, path, x, nothing)
end

function _arima_fit()
    θ = (θ = [0.3], σ = 1.0, φ = [0.5])
    priors = (σ = Exponential(1), φ = Normal(0, 0.5))
    return ARIMA(1, 1, 1)(θ; priors)
end
function _stationary_fit()
    priors = (φ = Uniform(-1, 1), σ = Exponential(1))
    return AR(3; stationary = true)((φ = zeros(3), σ = 1.0); priors)
end
function _bsm_fit()
    θ = (
        trend = (σ_level = 0.3, σ_slope = 0.1), season = (; σ = 0.2),
        irregular = (; σ = 0.5),
    )
    σ = (; σ = Exponential(1))
    priors = (
        trend = (σ_level = Exponential(1), σ_slope = Exponential(1)),
        season = σ, irregular = σ,
    )
    cov = _diagonal(2.0, 6)
    return BasicStructuralModel(4)(θ; filter = KalmanFilter(), cov, priors)
end
# The Kalman filter log likelihood of `y`, from unconstrained values `x`,
# plus the log Jacobian, from the initial state covariance `cov`, or the
# stationary one for `nothing`.
function _kalman(x, model, y, cov)
    θ, lj = transform_and_logjac(as(parameter_space(model)), x)
    return logpdf(model(θ; cov, filter = KalmanFilter()), y) + lj
end

# The same from a given mean of the initial state.
function _kalman_from(x, model, y, cov, mean)
    θ = transform(as(parameter_space(model)), x)
    return logpdf(model(θ; cov, mean, filter = KalmanFilter()), y)
end

# The same for a level with noise that changes over time: its variance at each
# step is `v` on top of a constant.
function _varying_kalman(x, y, v, cov)
    σ = sqrt.(exp(2 * x[2]) .+ v)
    θ = (level = (; σ = exp(x[1])), irregular = (; σ))
    return logpdf(LocalLevelModel()(θ; cov, filter = KalmanFilter()), y)
end

# A context that has no `zero`, such as a log-density problem, needs
# `prepare = true` so preparation uses the given values.
function _scenario(f, x, contexts, name, with_reference; prepare = false)
    # A variable assigned twice here would give `f` the last value it had.
    any(T -> T === Core.Box, fieldtypes(typeof(f))) && throw(
        ArgumentError("\"$name\" captures a variable that is assigned twice")
    )
    res1 = with_reference ? _reference(f, x, contexts) : nothing
    prepare || return DIT.Scenario{:gradient, :out}(
        f, x, contexts...; name, res1
    )
    prep_args = (; x, contexts)
    return DIT.Scenario{:gradient, :out}(
        f, x, contexts...; name, res1, prep_args
    )
end

@doc raw"""
    scenarios(; with_reference = false, category = :marginal)

The AD gradient scenarios, one log likelihood and one simulation per
block. Each is a `DIT.Scenario{:gradient, :out}` whose `res1` carries a
ForwardDiff reference when `with_reference = true`.
"""
function scenarios(; with_reference::Bool = false, category::Symbol = :marginal)
    rng = StableRNG(1)
    T = 50
    y, ε = randn(rng, T), randn(rng, T)
    out = DIT.Scenario{:gradient, :out}[]
    # Adds the gradient of `f` at `x`, with `data` held constant.
    function scenario!(name, f, x, data...; prepare = false)
        contexts = map(Constant, data)
        return push!(
            out, _scenario(f, x, contexts, name, with_reference; prepare)
        )
    end
    # Unconstrained values for the parameters of a model.
    draw(model, scale, rng = rng) =
        scale .* randn(rng, dimension(as(parameter_space(model))))
    for (name, block) in (
            ("AR(2)", AR(2)), ("MA(2)", MA(2)), ("RandomWalk", RandomWalk()),
            ("AR(3; stationary = true)", AR(3; stationary = true)),
            ("MA(2; invertible = true)", MA(2; invertible = true)),
        )
        x = draw(block, 0.3)
        scenario!("$name log likelihood", (x, y) -> _loglik(x, block, y), x, y)
        scenario!("$name simulate", (x, ε) -> _simulate(x, block, ε), x, ε)
    end
    scenario!(
        "Differencing(2) simulate and invert",
        x -> _difference(x, Differencing(2)), randn(rng, T)
    )
    scenario!(
        "AR(2) with two links of a series and a history in constant globals",
        x -> _global_loglik(x, link(link(AR(2), exp), log1p)), [0.3, -0.2, 0.1]
    )
    scenario!(
        "ARIMA(1, 1, 1), a history for every block in a constant global",
        _global_arima_loglik, [0.3, -0.2, 0.1]
    )
    linked_sum = add(a = link(AR(2), exp), b = AR(1))
    scenario!(
        "add(link(AR(2), exp), AR(1)) simulate, history in a constant global",
        (x, ε) -> _simulate_after(
            x, linked_sum, (a = ε, b = ε), _GLOBAL_SUM_PAST
        ), [0.3, -0.2, 0.1, 0.4, -0.3], 0.3 .* ε
    )
    scenario!(
        "link(AR(2), exp) log likelihood with history",
        (x, y, h) -> _loglik_after(x, link(AR(2), exp), y, h),
        [0.3, -0.2, 0.1], exp.(y), cos.(1:2)
    )
    u = randn(rng, T)
    quiet = AR(2; noise = false)
    scenario!(
        "AR(2) without noise driven by an input",
        (x, u) -> _driven(x, quiet, u), 0.3 .* randn(rng, 2), u
    )
    scenario!(
        "AR(2) log likelihood with input and history",
        (x, y, u, h) -> _loglik_given(x, AR(2), y, u, h), 0.3 .* randn(rng, 3),
        y, u, randn(rng, 2)
    )
    scenario!(
        "MA(2) innovations", (x, y) -> _innovations(x, MA(2), y),
        0.3 .* randn(rng, 3), y
    )
    for (name, model, data) in (
            ("ARIMA(2,1,1)", ARIMA(2, 1, 1), y),
            ("SARIMA((1,0,1),(1,1,0),4)", SARIMA((1, 0, 1), (1, 1, 0), 4), y),
            ("link(ARIMA(1,0,0), exp)", link(ARIMA(1, 0, 0), exp), exp.(y)),
            (
                "replicate(ARIMA(1,1,0), 3)", replicate(ARIMA(1, 1, 0), 3),
                randn(rng, 3, T),
            ),
        )
        x = draw(model, 0.3)
        scenario!(
            "$name log likelihood", (x, y) -> _model_loglik(x, model, y), x,
            data
        )
    end
    sum_model = add(level = RandomWalk(), cycle = AR(2))
    scenario!(
        "add(level, cycle) simulate",
        (x, ε1, ε2) -> _sum_simulate(x, sum_model, ε1, ε2),
        draw(sum_model, 0.3), ε,
        randn(rng, T)
    )
    scenario!(
        "chain(custom smooth-cap AR(1), Differencing(1)) simulate",
        (x, ε) -> _simulate(x, chain(_capped, Differencing(1)), ε),
        [0.4, -0.3, 0.2, 0.3], ε
    )
    scenario!(
        "custom AR(2) with inverse log likelihood",
        (x, y) -> _loglik(x, _custom_ar, y), 0.3 .* randn(rng, 3), y
    )
    covariates = randn(rng, 2, T)
    arimax = ARIMAX(1, 1, 1, 2; max_lag = 1)
    scenario!(
        "ARIMAX(1,1,1,2; max_lag = 1) log likelihood",
        (x, y, X) -> _regression_loglik(x, arimax, y, X),
        draw(arimax, 0.3), y, covariates
    )
    for (name, model, data) in (
            (
                "link(ARIMAX(1,0,1,2), exp)", link(ARIMAX(1, 0, 1, 2), exp),
                exp.(y),
            ),
            (
                "replicate(ARIMAX(1,0,1,2), 2)",
                replicate(ARIMAX(1, 0, 1, 2), 2), randn(rng, 2, T),
            ),
        )
        scenario!(
            "$name log likelihood",
            (x, y, X) -> _regression_loglik(x, model, y, X),
            draw(model, 0.3), data,
            covariates
        )
    end
    lagged = Covariates(2; max_lag = 2)
    scenario!(
        "Covariates(2; max_lag = 2) effect", (x, X) -> _driven(x, lagged, X),
        0.3 .* randn(rng, 6), covariates
    )
    for (name, block, draws) in (
            (
                "LocalTrend(; damped = true)", LocalTrend(; damped = true),
                randn(rng, 2, T),
            ),
            ("Cycle", Cycle(), randn(rng, 2, T)),
            ("TrigSeasonal(4)", TrigSeasonal(4), randn(rng, 3, T)),
        )
        scenario!(
            "$name simulate", (x, ε) -> _simulate(x, block, ε),
            draw(block, 0.3), draws
        )
    end
    # A period that is not whole, and a scale for each harmonic.
    yearly = TrigSeasonal(52.18; harmonics = 1:2)
    scenario!(
        "TrigSeasonal(52.18; harmonics = 1:2) simulate, a scale each",
        (x, ε) -> sum(abs2, simulate(yearly, (; σ = exp.(x)), ε)), [-0.3, 0.2],
        randn(StableRNG(12), 4, T)
    )
    scenario!(
        "DummySeasonal(4) log likelihood",
        (x, y) -> _loglik(x, DummySeasonal(4), y), [0.1], y
    )
    bsm = BasicStructuralModel(4)
    scenario!(
        "BasicStructuralModel(4) simulate",
        (x, εt, εs, εi) -> _structural(x, bsm, εt, εs, εi),
        0.3 .* randn(rng, 4), randn(rng, 2, T), ε, randn(rng, T)
    )
    scenario!(
        "BasicStructuralModel(4) statespace", x -> _statespace(x, bsm),
        0.3 .* randn(rng, 4)
    )
    seasonal = ETS(:A, :Ad, :A; period = 4)
    for (name, block) in (
            ("ETS(:A, :Ad, :N)", ETS(:A, :Ad, :N)),
            ("ETS(:A, :Ad, :A; period = 4)", seasonal),
        )
        n = dimension(as(parameter_space(block)))
        scenario!(
            "$name log likelihood", (x, y) -> _loglik(x, block, y),
            0.3 .* randn(rng, n), y
        )
        scenario!(
            "$name simulate", (x, ε) -> _simulate(x, block, ε),
            0.3 .* randn(rng, n), ε
        )
    end
    integrated = chain(ETS(:A, :A, :N), Differencing(1))
    scenario!(
        "ETS(:A, :Ad, :A; period = 4) statespace",
        x -> _statespace(x, seasonal), 0.3 .* randn(rng, 5)
    )
    scenario!(
        "chain(ETS(:A, :A, :N), Differencing(1)) log likelihood",
        (x, y) -> _model_loglik(x, integrated, y), 0.3 .* randn(rng, 3),
        cumsum(y)
    )
    for (name, model, m) in (
            ("LocalLevelModel", LocalLevelModel(), 2),
            ("BasicStructuralModel(4)", bsm, 6),
            # Past the size that the filter holds in static arrays.
            ("BasicStructuralModel(12)", BasicStructuralModel(12), 14),
            (
                "add(ar = AR(2), irregular = WhiteNoise())",
                add(ar = AR(2), irregular = WhiteNoise()), 3,
            ),
        )
        cov = _diagonal(2.0, m)
        n = dimension(as(parameter_space(model)))
        scenario!(
            "$name Kalman log likelihood",
            (x, y, cov) -> _kalman(x, model, y, cov), 0.3 .* randn(rng, n), y,
            cov
        )
    end
    scenario!(
        "ARIMA(1, 1, 1) InferenceAdapters reconstruct",
        (x, y) -> _fit_logpdf(x, y, _arima_fit), [1.1, 0.4], cumsum(y)
    )
    scenario!(
        "AR(3; stationary = true) InferenceAdapters reconstruct",
        (x, y) -> _fit_logpdf(x, y, _stationary_fit), [0.5, -0.3, 0.2, 1.1], y
    )
    # The structural scales enter on the log scale, so that the zeros the
    # test preparation uses stay valid for the Kalman filter.
    scenario!(
        "BasicStructuralModel(4) Kalman InferenceAdapters reconstruct",
        (x, y) -> _fit_logpdf(exp.(x), y, _bsm_fit), log.([0.4, 0.2, 0.3, 0.6]),
        cumsum(y)
    )
    gaps = Union{Missing, Float64}[y...]
    gaps[[2, 5]] .= missing
    pairs = Matrix{Union{Missing, Float64}}(reshape(y, 2, :))
    pairs[1, 2], pairs[:, 4] = missing, [missing, missing]
    v = [0.1 + 0.02t for t in eachindex(y)]
    level_cov = [1.0 0.0; 0.0 0.0]
    scenario!(
        "LocalLevelModel Kalman log likelihood, noise per step",
        _varying_kalman, [-1.0, -0.5], y, v, level_cov; prepare = true
    )
    scenario!(
        "LocalLevelModel Kalman log likelihood, noise per step, missing",
        _varying_kalman, [-1.0, -0.5], gaps, v, level_cov; prepare = true
    )
    scenario!(
        "VAR(2, 1) Kalman log likelihood, missing",
        (x, y) -> _kalman(x, VAR(2, 1), y, nothing),
        [0.4, 0.1, -0.1, 0.3, 0.1, -0.2], pairs; prepare = true
    )
    prob = InferenceAdapters.to_logdensity(
        _arima_fit(), [cumsum(y)]
    )
    scenario!(
        "ARIMA(1, 1, 1) InferenceAdapters log density", _fit_logdensity,
        [1.1, 0.4], prob; prepare = true
    )
    wren = Wren.VecModel(
        InferenceAdapters.to_wren(_arima_fit(), [cumsum(y)]),
        nothing
    )
    scenario!(
        "ARIMA(1, 1, 1) Wren log density", _wren_lp, [0.1, 0.4],
        wren; prepare = true
    )
    # One coefficient for each step.
    for (name, block, key) in (("AR(1)", AR(1), :φ), ("MA(1)", MA(1), :θ))
        scenario!(
            "$name with coefficients that change, log likelihood",
            (x, y) -> _varying_loglik(x, block, key, y),
            0.3 .* sin.(1.0:(T + 1)), y
        )
        scenario!(
            "$name with coefficients that change, simulate",
            (x, ε) -> _varying_simulate(x, block, key, ε),
            0.3 .* sin.(1.0:(T + 1)), ε
        )
    end
    space = as(parameter_space(AR(3; stationary = true, noise = false)))
    scenario!(
        "AR(3; stationary = true) log Jacobian at large values",
        x -> last(transform_and_logjac(space, x)), [19.0, -0.3, 25.0]
    )
    # The step covariance has one form for long length scales and one for short.
    gp = StateSpaceGP(Matern52Kernel())
    for ℓ in (0.3, 1.0e4)
        scenario!(
            "StateSpaceGP(Matern52Kernel()) simulate at length scale $ℓ",
            (x, ε) -> _simulate(x, gp, ε), log.([1.3, ℓ]), ones(3, 5)
        )
    end
    for (name, gp) in (
            ("StateSpaceGP(Matern32Kernel())", StateSpaceGP(Matern32Kernel())),
            ("StateSpaceGP(Matern52Kernel())", StateSpaceGP(Matern52Kernel())),
        )
        p = size(statespace(gp, (σ = 1.0, ℓ = 1.0)).T, 1)
        cov = _diagonal(2.0, p)
        scenario!(
            "$name simulate", (x, ε) -> _simulate(x, gp, ε), log.([1.3, 2.5]),
            randn(rng, p, T)
        )
        scenario!(
            "$name Kalman log likelihood",
            (x, y, cov) -> _kalman(x, gp, y, cov), log.([1.3, 2.5]), y, cov
        )
    end
    hsgp = HSGP(Matern32Kernel(); m = 12, n = T)
    hsgp_sum = chain(hsgp, Differencing(1))
    hsgp_rows = replicate(hsgp_sum, 2)
    hsgp_ahead = link(HSGP(Matern32Kernel(); m = 12, n = T, ahead = 5), exp)
    hsgp_counts = observe(link(hsgp, exp), (μ, θ) -> Poisson(μ))
    hsgp_smooth = HSGP(SqExponentialKernel(); m = 12, n = T)
    hsgp_own = HSGP(ξ -> sqrt(2π) * exp(-2π^2 * ξ^2); m = 12, n = T)
    hsgp_long = vcat(log(10T), 0.0, 0.3 .* cos.(1:12))
    hsgp_x = vcat(log(8.0), 0.0, 0.3 .* randn(rng, 12))
    hsgp_y = Float64.(rand(rng, 0:5, T))
    hsgp_θ = transform(as(parameter_space(hsgp)), hsgp_x)
    hsgp_priors = (ℓ = InverseGamma(5, 40), σ = Exponential(1), β = Normal())
    hsgp_wren = Wren.VecModel(
        InferenceAdapters.to_wren(
            hsgp_counts(hsgp_θ; priors = hsgp_priors), [hsgp_y]
        ),
        nothing
    )
    scenario!(
        "HSGP(Matern32Kernel()) simulate", x -> _simulate(x, hsgp, nothing),
        hsgp_x
    )
    # Length scales past the series, where the density rounds to zero.
    scenario!(
        "HSGP(SqExponentialKernel()) simulate at a long length scale",
        x -> _simulate(x, hsgp_smooth, nothing), hsgp_long
    )
    scenario!(
        "HSGP(density) simulate at a long length scale",
        x -> _simulate(x, hsgp_own, nothing), hsgp_long
    )
    scenario!(
        "HSGP with a parameter in its density", _hsgp_density, hsgp_x .+ 0.5
    )
    scenario!(
        "chain(HSGP, Differencing(1)) with a parameter in its density",
        x -> _hsgp_density(x, Differencing(1)), hsgp_x .+ 0.5
    )
    scenario!(
        "chain(HSGP, Differencing(1)) built inside",
        x -> _simulate(
            x, chain(HSGP(Matern32Kernel(); m = 12, n = T), Differencing(1)),
            nothing
        ),
        hsgp_x
    )
    scenario!(
        "HSGP with a constant in its density built inside", _hsgp_scaled,
        hsgp_x, [1.5]
    )
    scenario!(
        "chain(HSGP, Differencing(1)) with a fitted boundary", _hsgp_boundary,
        vcat(-0.5, hsgp_x)
    )
    scenario!(
        "link(HSGP, exp) forecast", x -> _hsgp_forecast(x, hsgp_ahead), hsgp_x
    )
    scenario!(
        "HSGP in a constant global simulate",
        x -> _simulate(x, _GLOBAL_HSGP, nothing), hsgp_x
    )
    # A transform before the block can hide a fault from Enzyme.
    scenario!(
        "HSGP in a constant global, untransformed values",
        x -> sum(
            abs2, simulate(
                _GLOBAL_HSGP, (ℓ = x[1], σ = x[2], β = x[3:14]), nothing
            )
        ),
        vcat(8.0, 1.0, 0.3 .* sin.(1:12))
    )
    hsgp_two = replicate(HSGP(Matern32Kernel(); m = 12, n = T), 2)
    hsgp_added = add(trend = _GLOBAL_HSGP, walk = hsgp_sum)
    scenario!(
        "add(HSGP, chain(HSGP, Differencing(1))) simulate",
        x -> _simulate(x, hsgp_added, nothing), vcat(hsgp_x, 0.9 .* hsgp_x)
    )
    scenario!(
        "replicate(HSGP, 2), untransformed values",
        x -> sum(
            abs2, simulate(
                hsgp_two,
                (ℓ = x[1], σ = x[2], β = reshape(x[3:26], 2, 12)), nothing
            )
        ),
        vcat(8.0, 1.0, 0.3 .* sin.(1:24))
    )
    scenario!(
        "replicate(HSGP, 2) with a length scale each",
        x -> sum(
            abs2, simulate(
                hsgp_two,
                (ℓ = x[1:2], σ = x[3:4], β = reshape(x[5:28], 2, 12)), nothing
            )
        ),
        vcat(8.0, 5.0, 1.0, 0.7, 0.3 .* sin.(1:24))
    )
    scenario!(
        "replicate(chain(HSGP, Differencing(1)), 2) simulate",
        x -> _simulate(x, hsgp_rows, nothing),
        vcat(log(8.0), 0.0, 0.3 .* sin.(1:24))
    )
    scenario!(
        "chain(HSGP, Differencing(1)) simulate from a history",
        x -> _simulate_from(x, hsgp_sum, nothing, (nothing, [0.4])), hsgp_x
    )
    scenario!(
        "chain(HSGP, Differencing(1)) simulate from a fitted history",
        x -> _simulate_from(
            x[1:(end - 1)], hsgp_sum, nothing, (nothing, x[end:end])
        ),
        vcat(hsgp_x, 0.4)
    )
    scenario!(
        "observe(link(HSGP, exp), Poisson) log likelihood",
        (x, y) -> _model_loglik(x, hsgp_counts, y), hsgp_x, hsgp_y
    )
    scenario!(
        "HSGP Poisson Wren log density", _wren_lp, hsgp_x,
        hsgp_wren; prepare = true
    )
    # A constant basis with weights from the ratios of Bessel functions.
    for (name, model) in (
            ("HSGP(PeriodicKernel())", identity),
            (
                "chain(HSGP(PeriodicKernel()), Differencing(1))",
                b -> chain(b, Differencing(1)),
            ),
        )
        scenario!(
            "$name simulate",
            x -> sum(
                abs2, simulate(
                    model(HSGP(PeriodicKernel(); m = 7, n = 20, period = 7)),
                    (ℓ = exp(x[1]), σ = exp(x[2]), β = x[3:9]), nothing
                )
            ),
            0.4 .* sin.(1:9)
        )
    end
    scenario!(
        "replicate(HSGP(PeriodicKernel()), 2) with a length scale each",
        x -> sum(
            abs2, simulate(
                replicate(HSGP(PeriodicKernel(); m = 7, n = 20, period = 7), 2),
                (ℓ = exp.(x[1:2]), σ = exp(x[3]), β = reshape(x[4:17], 2, 7)),
                nothing
            )
        ),
        0.4 .* sin.(1:17)
    )
    var = VAR(3, 2)
    var_x = draw(var, 0.2)
    scenario!(
        "VAR(3, 2) log likelihood", (x, y) -> _model_loglik(x, var, y), var_x,
        randn(rng, 3, T)
    )
    scenario!(
        "VAR(3, 2) simulate", (x, ε) -> _simulate(x, var, ε), var_x,
        randn(rng, 3, T)
    )
    near = correlate(
        _near, replicate(AR(1), 3); parameters = (; ℓ = asℝ₊)
    )
    for (name, model, series) in (
            ("correlate(VAR(2, 1))", correlate(VAR(2, 1)), 2),
            ("correlate(θ -> Ω, replicate(AR(1), 3))", near, 3),
        )
        x, data = draw(model, 0.2), randn(rng, series, T)
        scenario!(
            "$name log likelihood", (x, y) -> _model_loglik(x, model, y), x,
            data
        )
        scenario!(
            "$name simulate", (x, ε) -> _simulate(x, model, ε), x, data
        )
    end
    scenario!(
        "correlate(VAR(2, 1)) statespace",
        x -> _statespace(x, correlate(VAR(2, 1))), 0.2 .* sin.(1:7)
    )
    scenario!(
        "correlate(VAR(2, 1)) InferenceAdapters reconstruct",
        (x, y) -> _fit_logpdf(x, y, _correlated_fit),
        [0.4, 0.1, -0.1, 0.3, 0.7, 1.2, 0.5], sin.(reshape(1.0:24, 2, 12))
    )
    for n in (2, 4)
        of_pairs = parameter_space(correlate(replicate(AR(1), n))).U
        scenario!(
            "correlate($n series), factor and log Jacobian",
            x -> _factor(x, of_pairs), 0.5 .* cos.(1:dimension(of_pairs))
        )
    end
    steps = to_wren(
        correlate(replicate(RandomWalk(), 3)); length = 5, centred = true,
        priors = (σ = 0.7, U = LKJCholesky(3, 2.0))
    ).obj
    scenario!(
        "correlate(replicate(RandomWalk(), 3)) with its steps as a part",
        _steps, 0.5 .* cos.(1:15), steps; prepare = true
    )
    integrated_var = chain(VAR(2, 1), Differencing(1))
    levels = cumsum(randn(rng, 2, T); dims = 2)
    scenario!(
        "chain(VAR(2, 1), Differencing(1)) log likelihood",
        (x, y) -> _model_loglik(x, integrated_var, y), 0.2 .* randn(rng, 6),
        levels
    )
    for (name, model) in (
            ("VMA(2, 2)", VMA(2, 2)),
            ("SeasonalVMA(2, 1, 4)", SeasonalVMA(2, 1, 4)),
            (
                "VSARIMA(2, (1, 1, 1), (1, 0, 1), 4)",
                VSARIMA(2, (1, 1, 1), (1, 0, 1), 4),
            ),
        )
        x = draw(model, 0.2)
        scenario!(
            "$name log likelihood", (x, y) -> _model_loglik(x, model, y), x,
            cumsum(randn(rng, 2, T); dims = 2)
        )
        scenario!(
            "$name simulate", (x, ε) -> _simulate(x, model, ε), x,
            randn(rng, 2, T)
        )
    end
    factor_model = DynamicFactorModel(4, 2)
    for (name, model, data, m) in (
            ("VAR(2, 1)", VAR(2, 1), randn(rng, 2, T), 2),
            ("DynamicFactorModel(4, 2)", factor_model, randn(rng, 4, T), 6),
        )
        cov = _diagonal(2.0, m)
        scenario!(
            "$name Kalman log likelihood",
            (x, y, cov) -> _kalman(x, model, y, cov),
            draw(model, 0.2), data, cov
        )
    end
    scenario!(
        "DynamicFactorModel(4, 2) simulate",
        (x, εf, εi) -> _factor_simulate(x, factor_model, εf, εi),
        draw(factor_model, 0.2),
        randn(rng, 2, T), randn(rng, 4, T)
    )
    irw = IntegratedRandomWalk(2)
    scenario!(
        "IntegratedRandomWalk(2) simulate", (x, ε) -> _simulate(x, irw, ε),
        [0.1], randn(rng, 1, T)
    )
    # A bare integrated random walk has a deterministic first output from a
    # fixed start, so its likelihood is scored with irregular noise.
    spline = add(trend = irw, irregular = WhiteNoise())
    spline_cov = _diagonal(2.0, 3)
    scenario!(
        "add(IntegratedRandomWalk(2), WhiteNoise()) Kalman log likelihood",
        (x, y, cov) -> _kalman(x, spline, y, cov), [0.1, -0.2], y, spline_cov
    )
    for (name, model, data, ahead) in (
            ("ARIMA(1, 1, 1)", ARIMA(1, 1, 1), cumsum(y), randn(rng, 10)),
            ("ETS(:A, :Ad, :A; period = 4)", seasonal, y, randn(rng, 10)),
            ("VAR(2, 1)", VAR(2, 1), randn(rng, 2, T), randn(rng, 2, 10)),
        )
        scenario!(
            "$name forecast", (x, y, ε) -> _forecast(x, model, y, ε),
            draw(model, 0.3), data,
            ahead
        )
    end
    varima = VARIMA(2, 1, 1, 1)
    scenario!(
        "ARIMA(1, 1, 1) forecast of an explosive series",
        (x, y, ε) -> _forecast(x, ARIMA(1, 1, 1), y, ε), [0.2, 0.0, 1.2],
        cumsum(y), randn(rng, 10)
    )
    scenario!(
        "VARIMA(2, 1, 1, 1) forecast", (x, y, ε) -> _forecast(x, varima, y, ε),
        draw(varima, 0.2),
        cumsum(randn(rng, 2, T); dims = 2), randn(rng, 2, 10)
    )
    trend, tied = LocalLinearTrendModel(), LocalLevelModel()
    scenario!(
        "LocalLinearTrendModel Kalman forecast",
        (x, y, ε, ε0, cov) -> _filtered_forecast(x, trend, y, ε, ε0, cov),
        log.([0.5, 0.1, 0.8]), cumsum(y), randn(rng, 3, 10), randn(rng, 3),
        _diagonal(10.0, 3)
    )
    # The level and the irregular term have equal filtered variances.
    scenario!(
        "LocalLevelModel Kalman forecast",
        (x, y, ε, ε0, cov) -> _filtered_forecast(x, tied, y, ε, ε0, cov),
        log.([0.3, 0.5]), y, fill(0.1, 2, 10), [1.0, 0.5], [1.0 0.0; 0.0 0.0]
    )
    # Blocks otherwise reached only inside named models, with their own
    # stream so the scenarios above keep their draws.
    rng2 = StableRNG(2)
    for (name, block) in (
            ("SeasonalAR(2, 4)", SeasonalAR(2, 4)),
            ("SeasonalMA(1, 4)", SeasonalMA(1, 4)),
        )
        x = draw(block, 0.3, rng2)
        scenario!("$name log likelihood", (x, y) -> _loglik(x, block, y), x, y)
        scenario!("$name simulate", (x, ε) -> _simulate(x, block, ε), x, ε)
    end
    for (name, model) in (
            ("SeasonalVAR(2, 1, 4)", SeasonalVAR(2, 1, 4)),
            ("VARIMA(2, 1, 1, 1)", VARIMA(2, 1, 1, 1)),
        )
        x = draw(model, 0.2, rng2)
        scenario!(
            "$name log likelihood", (x, y) -> _model_loglik(x, model, y), x,
            cumsum(randn(rng2, 2, T); dims = 2)
        )
        scenario!(
            "$name simulate", (x, ε) -> _simulate(x, model, ε), x,
            randn(rng2, 2, T)
        )
    end
    regression = regress(MA(1), Covariates(2; max_lag = 1))
    scenario!(
        "regress(MA(1), Covariates(2; max_lag = 1)) log likelihood",
        (x, y, X) -> _regress_loglik(x, regression, y, X),
        draw(regression, 0.3, rng2), y,
        randn(rng2, 2, T)
    )
    loaded = loadings(VAR(2, 1), 2, 3)
    scenario!(
        "loadings(VAR(2, 1), 2, 3) simulate", (x, ε) -> _simulate(x, loaded, ε),
        draw(loaded, 0.2, rng2),
        randn(rng2, 2, T)
    )
    counts = observe(link(AR(1), exp), (μ, θ) -> Poisson(μ))
    scenario!(
        "observe(link(AR(1), exp), Poisson) log likelihood",
        (x, y, ε) -> _observed_loglik(x, counts, y, ε), [0.2, -0.5],
        Float64.(rand(rng, 0:5, T)), ε
    )
    counts_y = Float64.(rand(rng, 0:8, T))
    residuals = 0.5 .* randn(rng, T)
    for (name, model, data) in (
            (
                "observe(INGARCH(2, 1), Poisson)",
                observe(INGARCH(2, 1), _poisson), counts_y,
            ),
            (
                "observe(INGARCH(1, 2; loglinear = true), Poisson)",
                observe(INGARCH(1, 2; loglinear = true), _poisson), counts_y,
            ),
            (
                "observe(GARCH(1, 1), Normal)", observe(GARCH(1, 1), _residual),
                residuals,
            ),
        )
        scenario!(
            "$name log likelihood", (x, y) -> _model_loglik(x, model, y),
            draw(model, 0.3), data
        )
    end
    scenario!(
        "INGARCH(1, 1) mean", (x, u) -> _driven(x, INGARCH(1, 1), u),
        0.3 .* randn(rng, 3), counts_y
    )
    volatility = StochasticVolatility()
    scenario!(
        "StochasticVolatility() log likelihood",
        (x, y, ε) -> _observed_loglik(x, volatility, y, ε), [0.5, -0.5, 0.2],
        residuals, ε
    )
    region = (; stationary = true, invertible = true)
    for (name, model) in (
            ("ARIMA(2,1,2)", ARIMA(2, 1, 2; region...)),
            (
                "SARIMA((1,0,1),(1,1,1),4)",
                SARIMA((1, 0, 1), (1, 1, 1), 4; region...),
            ),
        )
        x = draw(model, 0.3)
        scenario!(
            "stationary and invertible $name log likelihood",
            (x, y) -> _model_loglik(x, model, y), x, y
        )
    end
    bounded = ARIMAX(2, 1, 1, 2; region...)
    scenario!(
        "stationary and invertible ARIMAX(2,1,1,2) log likelihood",
        (x, y, X) -> _regression_loglik(x, bounded, y, X),
        draw(bounded, 0.3), y,
        covariates
    )
    # From a constant history: a seasonal state, coupled series, a link, and
    # blocks of order zero, whose history is empty.
    level = [0.3 0.4 0.2 0.1; 0.1 0.1 0.2 0.1; -0.2 0.5 0.1 -0.4]
    linked, errors = link(ARIMA(1, 0, 1), exp), ARIMA(1, 0, 1)
    seasonal_arima = SARIMA((1, 0, 1), (1, 0, 0), 4)
    regressed = regress(errors, Covariates(2; max_lag = 1))
    start, none = [0.4], Float64[]
    scenario!(
        "link(ARIMA(1, 0, 1), exp) forecast from a history",
        (x, y, ε, h1, h2, h3, h4) ->
        _forecast_from(x, linked, y, ε, ((h1, h2, h3), h4)),
        0.2 .* randn(rng, 3), exp.(y), ones(3), start, start, none,
        none; prepare = true
    )
    scenario!(
        "SARIMA forecast from a history",
        (x, y, ε, h1, h2, h3, h4, h5, h6) -> _forecast_from(
            x, seasonal_arima, y, ε, (h1, h2, h3, h4, h5, h6)
        ),
        0.2 .* randn(rng, 4), y, ones(3), start, none, start,
        [0.1, 0.2, 0.3, 0.4], none, none
    )
    # The fourth power of this scale rounds to zero.
    scenario!(
        "AR(1) log likelihood at a tiny scale",
        (x, y, h) -> _loglik_from(x, AR(1), y, h), [0.3, -200.0], zeros(5),
        [0.0]
    )
    scenario!(
        "ETS(:A, :Ad, :A; period = 4) log likelihood from a history",
        (x, y, h) -> _loglik_from(x, seasonal, y, h), 0.3 .* randn(rng, 5), y,
        level
    )
    scenario!(
        "ETS(:A, :Ad, :A; period = 4) simulate from a history",
        (x, ε, h) -> _simulate_from(x, seasonal, ε, h), 0.3 .* randn(rng, 5),
        randn(rng, T), level
    )
    scenario!(
        "VAR(2, 1) simulate from a history",
        (x, ε, h) -> _simulate_from(x, VAR(2, 1), ε, h), 0.2 .* randn(rng, 6),
        randn(rng, 2, T), [0.4; -0.2;;]
    )
    scenario!(
        "regress(ARIMA(1, 0, 1), Covariates(2)) forecast from a history",
        (x, y, X, ε, h1, h2, h3, hx) -> _regression_forecast_from(
            x, regressed, y, X, ε, ((h1, h2, h3), hx)
        ),
        draw(regressed, 0.2), y,
        covariates, ones(3), start, start, none, [0.3; -0.1;;]
    )
    # The same two with every input fitted.
    scenario!(
        "link(ARIMA(1, 0, 1), exp) forecast from a fitted history",
        z -> _fitted_link_forecast(z, linked), 0.4 .* sin.(1:20)
    )
    scenario!(
        "regress(ARIMA(1, 0, 1), Covariates(2)) forecast from a fitted history",
        z -> _fitted_regression_forecast(z, regressed), 0.4 .* sin.(1:50)
    )
    # The history of a feedback block, values that are not zero.
    counts_model = observe(INGARCH(1, 1), _poisson)
    scenario!(
        "observe(INGARCH(1, 1), Poisson) from a history",
        (x, y, input, output) ->
        _loglik_from(x, counts_model, y, (; input, output)),
        0.3 .* randn(rng, 3), counts_y, [2.0], [1.5]
    )
    # Counts from latent draws fitted along with the parameters.
    drawn = observe(link(AR(1), exp), (μ, θ) -> Poisson(μ))
    scenario!(
        "observe(link(AR(1), exp), Poisson) with latent draws",
        (x, k) -> _latent_counts(x, drawn, k),
        vcat(0.4, -0.5, 0.5 .* randn(rng, T)), Float64.(rand(rng, 0:4, T))
    )
    # Arrays that can hold `missing`, as a column of a data frame can, and hold
    # none. Enzyme copies one with a wrong derivative when it cannot see that
    # the array is short, so none of these is. Preparation would use `zero` of
    # the array, which is of another type.
    gappy(x) = convert(Array{Union{Missing, Float64}}, x)
    ar6 = AR(6)
    gappy_h, gappy_u = gappy(randn(rng, 6)), gappy(randn(rng, 20))
    plain_y = randn(rng, 20)
    scenario!(
        "AR(6) log likelihood, history and input that can hold missing",
        (x, y, u, h) -> _loglik_given(x, ar6, y, u, h), 0.2 .* randn(rng, 7),
        plain_y, gappy_u, gappy_h; prepare = true
    )
    scenario!(
        "AR(6) simulate, draws and history that can hold missing",
        (x, ε, h) -> _simulate_from(x, ar6, ε, h), 0.2 .* randn(rng, 7),
        gappy_u, gappy_h; prepare = true
    )
    scenario!(
        "AR(6) forecast, series and history that can hold missing",
        (x, y, ε, h) -> _forecast_from(x, ar6, y, ε, h), 0.2 .* randn(rng, 7),
        gappy_u, zeros(4), gappy_h; prepare = true
    )
    scenario!(
        "observe(link(AR(6), exp), Poisson), draws that can hold missing",
        (x, k, ε) -> _observed_loglik(
            x, observe(link(ar6, exp), _poisson), k, ε
        ), 0.2 .* randn(rng, 7), Float64.(rand(rng, 0:4, 20)), gappy_u;
        prepare = true
    )
    scenario!(
        "BasicStructuralModel(12) Kalman, start that can hold missing",
        (x, y, cov, mean) -> _kalman_from(
            x, BasicStructuralModel(12), y, cov, mean
        ), 0.2 .* randn(rng, 4), plain_y, gappy(_diagonal(1.0, 14)),
        gappy(0.1 .* randn(rng, 14)); prepare = true
    )
    # Enzyme treats the coefficients as constants of the caller.
    scenario!(
        "AR(2) simulate with fixed coefficients",
        (ε, φ) -> sum(abs2, simulate(AR(2), (; φ, σ = 0.7), ε)), randn(rng, T),
        [0.5, -0.2]
    )
    # The other scenarios build their model outside the function.
    scenario!(
        "link(AR(1), exp) built inside log likelihood",
        (x, y) -> logpdf(link(AR(1), exp)((φ = [x[1]], σ = exp(x[2]))), y),
        [0.5, -0.3], exp.(y)
    )
    edge = add(ar = AR(1), noise = WhiteNoise())
    scenario!(
        "AR(1) Kalman log likelihood near the edge of its stationary set",
        (x, y) -> _kalman(x, edge, y, nothing), [0.9999, 0.0, 0.0], y
    )
    noisy_gp = add(gp = StateSpaceGP(Matern32Kernel()), noise = WhiteNoise())
    for (name, model, data) in (
            ("add(StateSpaceGP(Matern32Kernel()), WhiteNoise())", noisy_gp, y),
            ("DynamicFactorModel(4, 2)", factor_model, randn(rng, 4, T)),
        )
        scenario!(
            "$name Kalman log likelihood from its stationary state",
            (x, y) -> _kalman(x, model, y, nothing),
            draw(model, 0.2), data
        )
    end
    # A model as a part of a larger Wren model.
    positive = Exponential(1)
    for (name, model, priors, centred) in (
            ("RandomWalk()", RandomWalk(), (; σ = positive), false),
            (
                "RandomWalk() with its steps", RandomWalk(),
                (; σ = positive), true,
            ), (
                "LocalTrend() with its steps", LocalTrend(),
                (σ_level = positive, σ_slope = 0.2), true,
            ),
            (
                "AR(2) from its own spread", AR(2; stationary = true),
                (
                    σ = positive,
                    φ = [Uniform(-1, 1), truncated(Normal(), -1, 1)],
                ), false,
            ), (
                "replicate(RandomWalk(), 2) with a scale each",
                replicate(RandomWalk(), 2),
                (; σ = [positive, Exponential(0.5)]), false,
            ), (
                "ARIMA(2, 1, 0; stationary = true)",
                ARIMA(2, 1, 0; stationary = true),
                (σ = 0.5, φ = Uniform(-1, 1)), false,
            ), (
                "add(RandomWalk(), HSGP)",
                add(
                    walk = RandomWalk(),
                    curve = HSGP(Matern32Kernel(); m = 4, n = 10)
                ),
                (walk = (; σ = positive), curve = (ℓ = positive, σ = 0.4)),
                false,
            ), (
                "chain(RandomWalk(), Changepoints)",
                chain(RandomWalk(), Changepoints(10; every = 4)),
                (; σ = positive), false,
            ), (
                "link(add(RandomWalk(), HSGP), softplus)",
                link(
                    add(
                        walk = RandomWalk(),
                        curve = HSGP(Matern32Kernel(); m = 4, n = 10)
                    ), x -> log1p(exp(x))
                ),
                (walk = (; σ = positive), curve = (ℓ = positive, σ = 0.4)),
                false,
            ),
        )
        history = model isa AR ? :stationary : nothing
        part = to_wren(model; length = 10, priors, history, centred)
        larger = Wren.VecModel(
            _larger(part, sin.(1:(model isa Replicate ? 20 : 10))),
            AutoForwardDiff()
        )
        scenario!(
            "$name as a part of a Wren model", _wren_lp,
            0.3 .* cos.(1:length(Wren.vector_parameters(larger))), larger;
            prepare = true
        )
    end
    scenario!(
        "replicate(ARIMA(1,1,0), 3) with a scale each, log likelihood",
        (x, y) -> logpdf(
            replicate(ARIMA(1, 1, 0), 3)((φ = x[1:1], σ = exp.(x[2:4]))), y
        ),
        [0.3, 0.1, -0.4, 0.6], sin.(reshape(1.0:36, 3, 12))
    )
    curved = chain(RandomWalk(), Spline(T; every = 9))
    for (name, model, K) in (
            ("chain(RandomWalk(), Spline)", curved, 9),
            (
                "chain(RandomWalk(), Spline of degree 0)",
                chain(RandomWalk(), Spline(T; every = 7, degree = 0)), 8,
            ),
            (
                "chain(RandomWalk(), Spline, Differencing(1))",
                chain(RandomWalk(), Spline(T; every = 9), Differencing(1)), 9,
            ),
            (
                "replicate(chain(RandomWalk(), Spline), 2)",
                replicate(curved, 2), (2, 9),
            ),
        )
        # The draws are latent in a fit, so the gradient is in them too.
        scenario!(
            "$name simulate",
            x -> sum(
                abs2, simulate(model, (; σ = exp(x[1])), reshape(x[2:end], K))
            ),
            0.4 .* sin.(1:(1 + prod(K)))
        )
    end
    scenario!(
        "chain(RandomWalk(), Spline) built inside",
        x -> sum(
            abs2, simulate(
                chain(RandomWalk(), Spline(50; every = 9)),
                (; σ = exp(x[1])), x[2:10]
            )
        ),
        0.4 .* sin.(1:10)
    )
    # Four steps to a window, with values close together and far apart.
    for (name, min_distance, series) in (
            ("chain(RandomWalk(), Changepoints)", 3, 1),
            ("chain(RandomWalk(), Changepoints) without a distance", 1, 1),
            ("replicate(chain(RandomWalk(), Changepoints), 2)", 3, 2),
        )
        held = chain(
            RandomWalk(), Changepoints(13; every = 4, min_distance)
        )
        model, K = series == 1 ? (held, 4) : (replicate(held, 2), (2, 4))
        scenario!(
            "$name simulate",
            x -> sum(
                abs2, simulate(
                    model,
                    (;
                        σ = exp(x[1]),
                        delay = reshape(exp.(x[2:13]), 4, 3),
                    ),
                    reshape(x[14:end], K)
                )
            ),
            [0.3; sin.(1:12); repeat([0.4, 0.02, 1.5, -0.6]; inner = series)]
        )
    end
    # The rows of a formula, from the vector that a fit gives it.
    weeks = [(; week, place) for week in 1:8 for place in (:n, :s)]
    for (name, trend) in (
                ("RandomWalk()", RandomWalk()),
                (
                    "ARIMA(2, 1, 0; stationary = true)",
                    ARIMA(2, 1, 0; stationary = true),
                ),
                ("ETS(:A, :A, :N)", ETS(:A, :A, :N)),
                ("HSGP", HSGP(Matern32Kernel(); m = 4, n = 8)),
            ), (how, formula, separate) in (
                ("in a formula", @formula(log(R) ~ 1 + trend(week)), (;)),
                (
                    "for each group of a formula",
                    @formula(log(R) ~ 1 + (trend(week) | place)), (;),
                ),
                (
                    "for each group of a formula, σ from another",
                    @formula(log(R) ~ 1 + (trend(week) | place)),
                    (;
                        trend_place = (;
                            σ = @formula(log(σ) ~ 1 + (1 | place)),
                        ),
                    ),
                ),
            )
        R = predictor(formula, weeks; separate)
        scenario!(
            "$name $how", (x, R) -> sum(abs2, reconstruct_rows(R, x)),
            _formula_point(R), R; prepare = true
        )
    end
    own = ARIMA(2, 1, 0; stationary = true)
    R = predictor(
        @formula(log(R) ~ 1 + (own(week) | place)), weeks;
        separate = (; own_place = (:σ, :φ))
    )
    scenario!(
        "ARIMA(2, 1, 0; stationary = true) with values for each group",
        (x, R) -> sum(abs2, reconstruct_rows(R, x)),
        _formula_point(R), R; prepare = true
    )
    walk_in = RandomWalk()
    levelled = predictor(
        @formula(log(R) ~ 1 + place + (walk_in(week) | place)), weeks
    )
    scenario!(
        "RandomWalk() for each group of a formula, with a coefficient",
        (x, R) -> sum(abs2, reconstruct_rows(R, x)),
        _formula_point(levelled), levelled; prepare = true
    )
    # Every array fitted at once, as a gradient can be right for each alone.
    function fitted!(name, f, arrays...)
        sizes = map(size, arrays)
        return scenario!(
            "$name, all fitted", x -> f(_split(x, sizes...)...),
            0.3 .* mapreduce(vec, vcat, arrays)
        )
    end
    θ_of(model, x) = transform(as(parameter_space(model)), x)
    n = 10
    series, coupled = randn(rng, n), randn(rng, 2, n)
    arima = ARIMA(1, 1, 1)
    fitted!(
        "ARIMA(1, 1, 1) log likelihood",
        (x, y, input, h1, h2, h3) -> logpdf(
            arima(θ_of(arima, x); input, history = (h1, h2, h3)), y
        ),
        draw(arima, 1.0), series, randn(rng, n), [1.0], [2.0], [-1.0]
    )
    with_mean = ARIMA(1, 1, 0; mean = true)
    fitted!(
        "ARIMA(1, 1, 0) with a mean, log likelihood",
        function (x, y, h1, h2)
            θ = (σ = exp(x[1]), φ = x[2:2], μ = x[3])
            return logpdf(with_mean(θ; history = (h1, h2)), y)
        end,
        [0.1, 0.4, 0.3], series, [2.0], [-1.0]
    )
    fitted!(
        "ARIMA(1, 1, 1) of an input alone",
        function (x, w, e, h)
            θ = (φ = x[1:1], θ = x[2:2])
            path = simulate(
                arima, θ, nothing; input = exp(x[3]) .* e,
                history = (h, nothing, h)
            )
            return sum(w .* path)
        end,
        [0.4, 0.3, 0.1], series, randn(rng, length(series)), [0.5]
    )
    fitted!(
        "ARIMA(1, 1, 1) forecast",
        (x, y, ε, h1, h2, h3) ->
        _forecast_from(x, arima, y, ε, (h1, h2, h3)),
        draw(arima, 1.0), series, randn(rng, 3), [1.0], [2.0], [-1.0]
    )
    fitted!(
        "replicate(SeasonalAR(1, 3), 2) simulate",
        (x, ε, h) ->
        _simulate_from(x, replicate(SeasonalAR(1, 3), 2), ε, h),
        randn(rng, 2), coupled, randn(rng, 2, 3)
    )
    fitted!(
        "VARIMA(2, 1, 1, 1) log likelihood",
        (x, y, input, h1, h2, h3) -> logpdf(
            varima(θ_of(varima, x); input, history = (h1, h2, h3)), y
        ),
        draw(varima, 1.0), coupled, randn(rng, 2, n), randn(rng, 2, 1),
        randn(rng, 2, 1), randn(rng, 2, 1)
    )
    fitted!(
        "ETS(:A, :Ad, :A; period = 4) simulate",
        (x, ε, h) -> _simulate_from(x, seasonal, ε, h),
        draw(seasonal, 1.0), series, level
    )
    fitted!(
        "LocalTrend() simulate",
        (x, ε, h) -> _simulate_from(x, LocalTrend(), ε, h),
        draw(LocalTrend(), 1.0), coupled, randn(rng, 2, 1)
    )
    fitted!(
        "regress(ARIMA(1, 0, 1), Covariates(2)) log likelihood",
        (x, y, X, h1, h2, h3, hx) -> logpdf(
            regressed(
                θ_of(regressed, x); input = X, history = ((h1, h2, h3), hx)
            ), y
        ),
        draw(regressed, 1.0), series, coupled, [1.0], [2.0], none,
        randn(rng, 2, 1)
    )
    fitted!(
        "LocalLevelModel Kalman log likelihood",
        (x, y, mean) -> logpdf(
            LocalLevelModel()(
                θ_of(LocalLevelModel(), x); filter = KalmanFilter(),
                cov = [1.0 0.0; 0.0 1.0], mean
            ), y
        ),
        draw(LocalLevelModel(), 1.0), series, [1.0, 0.0]
    )
    fitted!(
        "GARCH(1, 1) log likelihood",
        (x, y, input, output) -> _loglik_from(
            x, observe(GARCH(1, 1), _residual), y, (; input, output)
        ),
        draw(GARCH(1, 1), 1.0), series, [1.0], [2.0]
    )
    return out
end

@doc raw"""
    backends()

The AD backends to test, as `(; name, backend)` named tuples.
"""
function backends()
    return [
        (name = "ForwardDiff", backend = AutoForwardDiff()),
        (
            name = "ReverseDiff (tape)",
            backend = AutoReverseDiff(compile = false),
        ),
        (
            name = "ReverseDiff (compiled)",
            backend = AutoReverseDiff(compile = true),
        ),
        (name = "Enzyme forward", backend = AutoEnzyme(mode = Enzyme.Forward)),
        (name = "Enzyme reverse", backend = AutoEnzyme(mode = Enzyme.Reverse)),
        (name = "Mooncake reverse", backend = AutoMooncake(config = nothing)),
        (name = "Mooncake forward", backend = AutoMooncakeForward()),
    ]
end

@doc raw"""
Scenarios broken on every backend, as `name => reason`.

Every entry states its cause, and a scenario that starts passing fails the
suite until it is removed from here.
"""
broken_scenario_names() = Dict{String, String}()

@doc raw"""
Per-backend broken scenarios, as `backend => Dict(scenario => reason)`, for
example `Dict("Enzyme reverse" => Dict("AR" => "needs runtime activity"))`.
"""
backend_broken_scenarios() = Dict{String, Dict{String, String}}()

const _REACTANT_BROKEN = (
    "Distributions.jl takes no traced number as a parameter" => (
        "AR(2) log likelihood",
        "MA(2) log likelihood",
        "RandomWalk log likelihood",
        "AR(3; stationary = true) log likelihood",
        "MA(2; invertible = true) log likelihood",
        "AR(2) log likelihood with input and history",
        "custom AR(2) with inverse log likelihood",
        "DummySeasonal(4) log likelihood",
        "ETS(:A, :Ad, :N) log likelihood",
        "ETS(:A, :Ad, :A; period = 4) log likelihood",
        "observe(link(HSGP, exp), Poisson) log likelihood",
        "SeasonalAR(2, 4) log likelihood",
        "SeasonalMA(1, 4) log likelihood",
        "regress(MA(1), Covariates(2; max_lag = 1)) log likelihood",
        "observe(link(AR(1), exp), Poisson) log likelihood",
        "observe(INGARCH(2, 1), Poisson) log likelihood",
        "observe(INGARCH(1, 2; loglinear = true), Poisson) log likelihood",
        "observe(GARCH(1, 1), Normal) log likelihood",
        "StochasticVolatility() log likelihood",
        "observe(INGARCH(1, 1), Poisson) from a history",
        "observe(link(AR(1), exp), Poisson) with latent draws",
        "AR(6) log likelihood, history and input that can hold missing",
        "observe(link(AR(6), exp), Poisson), draws that can hold missing",
        "GARCH(1, 1) log likelihood, all fitted",
    ),
    "Reactant has no `x^n` for a negative `n` known only at run time, and " *
        "Distributions.jl takes no traced number as a parameter" => (
        "StateSpaceGP(Matern52Kernel()) simulate at length scale 0.3",
        "StateSpaceGP(Matern52Kernel()) simulate at length scale 10000.0",
        "StateSpaceGP(Matern32Kernel()) simulate",
        "StateSpaceGP(Matern32Kernel()) Kalman log likelihood",
        "StateSpaceGP(Matern52Kernel()) simulate",
        "StateSpaceGP(Matern52Kernel()) Kalman log likelihood",
        "add(StateSpaceGP(Matern32Kernel()), WhiteNoise()) Kalman log " *
            "likelihood from its stationary state",
    ),
    "Distributions.jl scores no traced number, here under a prior" => (
        "ARIMA(1, 1, 1) InferenceAdapters log density",
        "ARIMA(1, 1, 1) Wren log density",
        "HSGP Poisson Wren log density",
        "RandomWalk() as a part of a Wren model",
        "RandomWalk() with its steps as a part of a Wren model",
        "LocalTrend() with its steps as a part of a Wren model",
        "AR(2) from its own spread as a part of a Wren model",
        "replicate(RandomWalk(), 2) with a scale each as a part of a Wren " *
            "model",
        "ARIMA(2, 1, 0; stationary = true) as a part of a Wren model",
        "add(RandomWalk(), HSGP) as a part of a Wren model",
        "chain(RandomWalk(), Changepoints) as a part of a Wren model",
        "link(add(RandomWalk(), HSGP), softplus) as a part of a Wren model",
    ),
    "Reactant cannot join matrices along two dimensions" => (
        "BasicStructuralModel(4) statespace",
        "LocalLevelModel Kalman log likelihood",
        "BasicStructuralModel(4) Kalman log likelihood",
        "BasicStructuralModel(12) Kalman log likelihood",
        "add(ar = AR(2), irregular = WhiteNoise()) Kalman log likelihood",
        "BasicStructuralModel(4) Kalman InferenceAdapters reconstruct",
        "LocalLevelModel Kalman log likelihood, noise per step",
        "LocalLevelModel Kalman log likelihood, noise per step, missing",
        "add(IntegratedRandomWalk(2), WhiteNoise()) Kalman log likelihood",
        "BasicStructuralModel(12) Kalman, start that can hold missing",
        "LocalLinearTrendModel Kalman forecast",
        "LocalLevelModel Kalman forecast",
        "AR(1) Kalman log likelihood near the edge of its stationary set",
        "DynamicFactorModel(4, 2) Kalman log likelihood from its stationary " *
            "state",
    ),
    "the Kalman filter branches on values" => (
        "VAR(2, 1) Kalman log likelihood, missing",
        "VAR(2, 1) Kalman log likelihood",
        "DynamicFactorModel(4, 2) Kalman log likelihood",
        "LocalLevelModel Kalman log likelihood, all fitted",
    ),
    "Reactant cannot index or reverse some arrays with no elements" => (
        "link(ARIMA(1,0,0), exp) log likelihood",
        "replicate(ARIMA(1,1,0), 3) log likelihood",
        "DynamicFactorModel(4, 2) simulate",
        "VARIMA(2, 1, 1, 1) forecast",
        "link(ARIMA(1, 0, 1), exp) forecast from a fitted history",
        "regress(ARIMA(1, 0, 1), Covariates(2)) forecast from a fitted history",
    ),
    "Reactant has no `map` whose results are arrays" => (
        "replicate(HSGP(PeriodicKernel()), 2) with a length scale each",
    ),
    "the density captures the traced vector itself" => (
        "HSGP with a parameter in its density",
        "chain(HSGP, Differencing(1)) with a parameter in its density",
    ),
)

@doc raw"""
Scenarios that stop with an error when Reactant compiles them, as
`name => reason`, for `test/reactant/scenarios.jl`.
"""
reactant_broken_scenarios() = Dict(
    name => why for (why, names) in _REACTANT_BROKEN for name in names
)

@doc raw"""
Per-backend scenarios too unstable to run at all, in the same shape, with the
reason each cannot run.
"""
backend_skip_scenarios() = Dict{String, Dict{String, String}}()

@doc raw"""
The scenarios that the docs page on AD backends measures: a recurrence, a
Kalman filter and a Gaussian process with counts.
The full registry takes hours to compile on every backend.
"""
benchmark_scenario_names() = [
    "AR(2) log likelihood", "LocalLevelModel Kalman log likelihood",
    "observe(link(HSGP, exp), Poisson) log likelihood",
]

@doc raw"""
Scenarios whose ForwardDiff reference is not cross-checked against finite
differences (non-smooth ones), as `name => reason`.
"""
reference_skip_scenarios() = Dict{String, String}()

# Each backend runs in a process of its own, and compiling the registry takes
# over a minute.
@compile_workload scenarios()

end # module ADFixtures

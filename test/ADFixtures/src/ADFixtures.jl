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
using ComposableTimeSeries: INGARCH, GARCH, StochasticVolatility, HSGP,
    StateSpaceGP
using KernelFunctions: Matern32Kernel, Matern52Kernel, SqExponentialKernel
using TemporalGPs: TemporalGPs
using PrecompileTools: @compile_workload
using GeneralisedFilters: KalmanFilter
using ComposableRecurrences: ComposableRecurrences, Recurrence, Convolution
using Distributions: Normal, Poisson, Exponential, InverseGamma, Uniform,
    logpdf
using DistributionsInference: DistributionsInference
using Wren: Wren
using StableRNGs: StableRNG
using TransformVariables: as, asℝ, asℝ₊, as𝕀, dimension, transform,
    transform_and_logjac

export scenarios, backends, broken_scenario_names,
    backend_broken_scenarios, backend_skip_scenarios, reference_skip_scenarios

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

# A spectral density that holds one of the values differentiated.
function _hsgp_density(x, rest...)
    block = chain(HSGP(ξ -> x[3] * exp(-ξ^2); m = 12, n = 50), rest...)
    θ = transform(as(parameter_space(block)), x)
    return sum(abs2, simulate(block, θ, nothing))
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

# A summary of the covariate effect.
function _effect(x, block, X)
    θ = transform(as(parameter_space(block)), x)
    return sum(abs2, simulate(block, θ, nothing; input = X))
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

# The log density of DistributionsInference.jl's problem at `x`.
_fit_logdensity(x, prob) = DistributionsInference.logdensity(prob, x)

# The log density of a series under the model rebuilt by the
# DistributionsInference.jl protocol at the estimated values `x`.
function _fit_logpdf(x, y, model)
    return logpdf(DistributionsInference.reconstruct_rows(model(), x), y)
end

# The log density of a Wren model at unconstrained values `x`.
_wren_lp(x, model) = Wren.lp(model, x)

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
    cov = [i == j ? 2.0 : 0.0 for i in 1:6, j in 1:6]
    return BasicStructuralModel(4)(θ; filter = KalmanFilter(), cov, priors)
end
# The Kalman filter log likelihood of `y`, from unconstrained values `x`,
# plus the log Jacobian, from the initial state covariance `cov`, or the
# stationary one for `nothing`.
function _kalman(x, model, y, cov)
    θ, lj = transform_and_logjac(as(parameter_space(model)), x)
    return logpdf(model(θ; cov, filter = KalmanFilter()), y) + lj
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
    for (name, block) in (
            ("AR(2)", AR(2)), ("MA(2)", MA(2)), ("RandomWalk", RandomWalk()),
            ("AR(3; stationary = true)", AR(3; stationary = true)),
            ("MA(2; invertible = true)", MA(2; invertible = true)),
        )
        x = 0.3 .* randn(rng, dimension(as(parameter_space(block))))
        push!(
            out, _scenario(
                (x, y) -> _loglik(x, block, y), x, (Constant(y),),
                "$name log likelihood", with_reference
            )
        )
        push!(
            out, _scenario(
                (x, ε) -> _simulate(x, block, ε), x, (Constant(ε),),
                "$name simulate", with_reference
            )
        )
    end
    push!(
        out, _scenario(
            x -> _difference(x, Differencing(2)), randn(rng, T), (),
            "Differencing(2) simulate and invert", with_reference
        )
    )
    u = randn(rng, T)
    quiet = AR(2; noise = false)
    push!(
        out, _scenario(
            (x, u) -> _driven(x, quiet, u), 0.3 .* randn(rng, 2),
            (Constant(u),), "AR(2) without noise driven by an input",
            with_reference
        )
    )
    push!(
        out, _scenario(
            (x, y, u, h) -> _loglik_given(x, AR(2), y, u, h),
            0.3 .* randn(rng, 3),
            (Constant(y), Constant(u), Constant(randn(rng, 2))),
            "AR(2) log likelihood with input and history", with_reference
        )
    )
    push!(
        out, _scenario(
            (x, y) -> _innovations(x, MA(2), y), 0.3 .* randn(rng, 3),
            (Constant(y),), "MA(2) innovations", with_reference
        )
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
        x = 0.3 .* randn(rng, dimension(as(parameter_space(model))))
        push!(
            out, _scenario(
                (x, y) -> _model_loglik(x, model, y), x, (Constant(data),),
                "$name log likelihood", with_reference
            )
        )
    end
    sum_model = add(level = RandomWalk(), cycle = AR(2))
    push!(
        out, _scenario(
            (x, ε1, ε2) -> _sum_simulate(x, sum_model, ε1, ε2),
            0.3 .* randn(rng, dimension(as(parameter_space(sum_model)))),
            (Constant(ε), Constant(randn(rng, T))),
            "add(level, cycle) simulate", with_reference
        )
    )
    push!(
        out, _scenario(
            (x, ε) -> _simulate(x, chain(_capped, Differencing(1)), ε),
            [0.4, -0.3, 0.2, 0.3], (Constant(ε),),
            "chain(custom smooth-cap AR(1), Differencing(1)) simulate",
            with_reference
        )
    )
    push!(
        out, _scenario(
            (x, y) -> _loglik(x, _custom_ar, y), 0.3 .* randn(rng, 3),
            (Constant(y),), "custom AR(2) with inverse log likelihood",
            with_reference
        )
    )
    covariates = randn(rng, 2, T)
    arimax = ARIMAX(1, 1, 1, 2; max_lag = 1)
    push!(
        out, _scenario(
            (x, y, X) -> _regression_loglik(x, arimax, y, X),
            0.3 .* randn(rng, dimension(as(parameter_space(arimax)))),
            (Constant(y), Constant(covariates)),
            "ARIMAX(1,1,1,2; max_lag = 1) log likelihood", with_reference
        )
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
        push!(
            out, _scenario(
                (x, y, X) -> _regression_loglik(x, model, y, X),
                0.3 .* randn(rng, dimension(as(parameter_space(model)))),
                (Constant(data), Constant(covariates)),
                "$name log likelihood", with_reference
            )
        )
    end
    lagged = Covariates(2; max_lag = 2)
    push!(
        out, _scenario(
            (x, X) -> _effect(x, lagged, X), 0.3 .* randn(rng, 6),
            (Constant(covariates),), "Covariates(2; max_lag = 2) effect",
            with_reference
        )
    )
    for (name, block, draws) in (
            (
                "LocalTrend(; damped = true)", LocalTrend(; damped = true),
                randn(rng, 2, T),
            ),
            ("Cycle", Cycle(), randn(rng, 2, T)),
            ("TrigSeasonal(4)", TrigSeasonal(4), randn(rng, 3, T)),
        )
        push!(
            out, _scenario(
                (x, ε) -> _simulate(x, block, ε),
                0.3 .* randn(rng, dimension(as(parameter_space(block)))),
                (Constant(draws),), "$name simulate", with_reference
            )
        )
    end
    push!(
        out, _scenario(
            (x, y) -> _loglik(x, DummySeasonal(4), y), [0.1],
            (Constant(y),), "DummySeasonal(4) log likelihood", with_reference
        )
    )
    bsm = BasicStructuralModel(4)
    push!(
        out, _scenario(
            (x, εt, εs, εi) -> _structural(x, bsm, εt, εs, εi),
            0.3 .* randn(rng, 4),
            (Constant(randn(rng, 2, T)), Constant(ε), Constant(randn(rng, T))),
            "BasicStructuralModel(4) simulate", with_reference
        )
    )
    push!(
        out, _scenario(
            x -> _statespace(x, bsm), 0.3 .* randn(rng, 4), (),
            "BasicStructuralModel(4) statespace", with_reference
        )
    )
    seasonal = ETS(:A, :Ad, :A; period = 4)
    for (name, block) in (
            ("ETS(:A, :Ad, :N)", ETS(:A, :Ad, :N)),
            ("ETS(:A, :Ad, :A; period = 4)", seasonal),
        )
        n = dimension(as(parameter_space(block)))
        push!(
            out, _scenario(
                (x, y) -> _loglik(x, block, y), 0.3 .* randn(rng, n),
                (Constant(y),), "$name log likelihood", with_reference
            ),
            _scenario(
                (x, ε) -> _simulate(x, block, ε), 0.3 .* randn(rng, n),
                (Constant(ε),), "$name simulate", with_reference
            )
        )
    end
    integrated = chain(ETS(:A, :A, :N), Differencing(1))
    push!(
        out, _scenario(
            x -> _statespace(x, seasonal), 0.3 .* randn(rng, 5), (),
            "ETS(:A, :Ad, :A; period = 4) statespace", with_reference
        ),
        _scenario(
            (x, y) -> _model_loglik(x, integrated, y),
            0.3 .* randn(rng, 3), (Constant(cumsum(y)),),
            "chain(ETS(:A, :A, :N), Differencing(1)) log likelihood",
            with_reference
        )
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
        cov = [i == j ? 2.0 : 0.0 for i in 1:m, j in 1:m]
        n = dimension(as(parameter_space(model)))
        push!(
            out, _scenario(
                (x, y, cov) -> _kalman(x, model, y, cov),
                0.3 .* randn(rng, n), (Constant(y), Constant(cov)),
                "$name Kalman log likelihood", with_reference
            )
        )
    end
    push!(
        out, _scenario(
            (x, y) -> _fit_logpdf(x, y, _arima_fit), [1.1, 0.4],
            (Constant(cumsum(y)),),
            "ARIMA(1, 1, 1) DistributionsInference reconstruct",
            with_reference
        ),
        _scenario(
            (x, y) -> _fit_logpdf(x, y, _stationary_fit),
            [0.5, -0.3, 0.2, 1.1], (Constant(y),),
            "AR(3; stationary = true) DistributionsInference reconstruct",
            with_reference
        )
    )
    # The structural scales enter on the log scale, so that the zeros the
    # test preparation uses stay valid for the Kalman filter.
    push!(
        out, _scenario(
            (x, y) -> _fit_logpdf(exp.(x), y, _bsm_fit),
            log.([0.4, 0.2, 0.3, 0.6]), (Constant(cumsum(y)),),
            "BasicStructuralModel(4) Kalman DistributionsInference reconstruct",
            with_reference
        )
    )
    gaps = Union{Missing, Float64}[y...]
    gaps[[2, 5]] .= missing
    pairs = Matrix{Union{Missing, Float64}}(reshape(y, 2, :))
    pairs[1, 2], pairs[:, 4] = missing, [missing, missing]
    v = [0.1 + 0.02t for t in eachindex(y)]
    level_cov = [1.0 0.0; 0.0 0.0]
    push!(
        out, _scenario(
            _varying_kalman, [-1.0, -0.5],
            (Constant(y), Constant(v), Constant(level_cov)),
            "LocalLevelModel Kalman log likelihood, noise per step",
            with_reference; prepare = true
        ),
        _scenario(
            _varying_kalman, [-1.0, -0.5],
            (Constant(gaps), Constant(v), Constant(level_cov)),
            "LocalLevelModel Kalman log likelihood, noise per step, missing",
            with_reference; prepare = true
        ),
        _scenario(
            (x, y) -> _kalman(x, VAR(2, 1), y, nothing),
            [0.4, 0.1, -0.1, 0.3, 0.1, -0.2], (Constant(pairs),),
            "VAR(2, 1) Kalman log likelihood, missing", with_reference;
            prepare = true
        )
    )
    prob = DistributionsInference.to_logdensity(
        _arima_fit(), [cumsum(y)]
    )
    push!(
        out, _scenario(
            _fit_logdensity, [1.1, 0.4], (Constant(prob),),
            "ARIMA(1, 1, 1) DistributionsInference log density",
            with_reference; prepare = true
        )
    )
    wren = Wren.VecModel(
        DistributionsInference.to_wren(_arima_fit(), [cumsum(y)]),
        nothing
    )
    push!(
        out, _scenario(
            _wren_lp, [0.1, 0.4], (Constant(wren),),
            "ARIMA(1, 1, 1) Wren log density", with_reference; prepare = true
        )
    )
    # One coefficient for each step.
    for (name, block, key) in (("AR(1)", AR(1), :φ), ("MA(1)", MA(1), :θ))
        push!(
            out, _scenario(
                (x, y) -> _varying_loglik(x, block, key, y),
                0.3 .* sin.(1.0:(T + 1)), (Constant(y),),
                "$name with coefficients that change, log likelihood",
                with_reference
            ),
            _scenario(
                (x, ε) -> _varying_simulate(x, block, key, ε),
                0.3 .* sin.(1.0:(T + 1)), (Constant(ε),),
                "$name with coefficients that change, simulate",
                with_reference
            )
        )
    end
    space = as(parameter_space(AR(3; stationary = true, noise = false)))
    push!(
        out, _scenario(
            x -> last(transform_and_logjac(space, x)), [19.0, -0.3, 25.0], (),
            "AR(3; stationary = true) log Jacobian at large values",
            with_reference
        )
    )
    # The step covariance has one form for long length scales and one for short.
    gp = StateSpaceGP(Matern52Kernel())
    for ℓ in (0.3, 1.0e4)
        push!(
            out, _scenario(
                (x, ε) -> _simulate(x, gp, ε), log.([1.3, ℓ]),
                (Constant(ones(3, 5)),),
                "StateSpaceGP(Matern52Kernel()) simulate at length scale $ℓ",
                with_reference
            )
        )
    end
    for (name, gp) in (
            ("StateSpaceGP(Matern32Kernel())", StateSpaceGP(Matern32Kernel())),
            ("StateSpaceGP(Matern52Kernel())", StateSpaceGP(Matern52Kernel())),
        )
        p = size(statespace(gp, (σ = 1.0, ℓ = 1.0)).T, 1)
        cov = [i == j ? 2.0 : 0.0 for i in 1:p, j in 1:p]
        push!(
            out, _scenario(
                (x, ε) -> _simulate(x, gp, ε), log.([1.3, 2.5]),
                (Constant(randn(rng, p, T)),), "$name simulate",
                with_reference
            ),
            _scenario(
                (x, y, cov) -> _kalman(x, gp, y, cov), log.([1.3, 2.5]),
                (Constant(y), Constant(cov)), "$name Kalman log likelihood",
                with_reference
            )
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
        DistributionsInference.to_wren(
            hsgp_counts(hsgp_θ; priors = hsgp_priors), [hsgp_y]
        ),
        nothing
    )
    push!(
        out, _scenario(
            x -> _simulate(x, hsgp, nothing), hsgp_x, (),
            "HSGP(Matern32Kernel()) simulate", with_reference
        ),
        # Length scales past the series, where the density rounds to zero.
        _scenario(
            x -> _simulate(x, hsgp_smooth, nothing), hsgp_long, (),
            "HSGP(SqExponentialKernel()) simulate at a long length scale",
            with_reference
        ),
        _scenario(
            x -> _simulate(x, hsgp_own, nothing), hsgp_long, (),
            "HSGP(density) simulate at a long length scale", with_reference
        ),
        _scenario(
            _hsgp_density, hsgp_x .+ 0.5, (),
            "HSGP with a parameter in its density", with_reference
        ),
        _scenario(
            x -> _hsgp_density(x, Differencing(1)), hsgp_x .+ 0.5, (),
            "chain(HSGP, Differencing(1)) with a parameter in its density",
            with_reference
        ),
        _scenario(
            x -> _hsgp_forecast(x, hsgp_ahead), hsgp_x, (),
            "link(HSGP, exp) forecast", with_reference
        ),
        _scenario(
            x -> _simulate(x, _GLOBAL_HSGP, nothing), hsgp_x, (),
            "HSGP in a constant global simulate", with_reference
        ),
        _scenario(
            x -> _simulate(x, hsgp_rows, nothing),
            vcat(log(8.0), 0.0, 0.3 .* sin.(1:24)), (),
            "replicate(chain(HSGP, Differencing(1)), 2) simulate",
            with_reference
        ),
        _scenario(
            x -> _simulate_from(x, hsgp_sum, nothing, (nothing, [0.4])),
            hsgp_x, (), "chain(HSGP, Differencing(1)) simulate from a history",
            with_reference
        ),
        _scenario(
            (x, y) -> _model_loglik(x, hsgp_counts, y), hsgp_x,
            (Constant(hsgp_y),),
            "observe(link(HSGP, exp), Poisson) log likelihood", with_reference
        ),
        _scenario(
            _wren_lp, hsgp_x, (Constant(hsgp_wren),),
            "HSGP Poisson Wren log density", with_reference; prepare = true
        )
    )
    var = VAR(3, 2)
    var_x = 0.2 .* randn(rng, dimension(as(parameter_space(var))))
    push!(
        out, _scenario(
            (x, y) -> _model_loglik(x, var, y), var_x,
            (Constant(randn(rng, 3, T)),), "VAR(3, 2) log likelihood",
            with_reference
        ),
        _scenario(
            (x, ε) -> _simulate(x, var, ε), var_x,
            (Constant(randn(rng, 3, T)),), "VAR(3, 2) simulate",
            with_reference
        )
    )
    integrated_var = chain(VAR(2, 1), Differencing(1))
    levels = cumsum(randn(rng, 2, T); dims = 2)
    push!(
        out, _scenario(
            (x, y) -> _model_loglik(x, integrated_var, y),
            0.2 .* randn(rng, 6), (Constant(levels),),
            "chain(VAR(2, 1), Differencing(1)) log likelihood", with_reference
        )
    )
    for (name, model) in (
            ("VMA(2, 2)", VMA(2, 2)),
            ("SeasonalVMA(2, 1, 4)", SeasonalVMA(2, 1, 4)),
            (
                "VSARIMA(2, (1, 1, 1), (1, 0, 1), 4)",
                VSARIMA(2, (1, 1, 1), (1, 0, 1), 4),
            ),
        )
        x = 0.2 .* randn(rng, dimension(as(parameter_space(model))))
        push!(
            out, _scenario(
                (x, y) -> _model_loglik(x, model, y), x,
                (Constant(cumsum(randn(rng, 2, T); dims = 2)),),
                "$name log likelihood", with_reference
            ),
            _scenario(
                (x, ε) -> _simulate(x, model, ε), x,
                (Constant(randn(rng, 2, T)),), "$name simulate",
                with_reference
            )
        )
    end
    factor_model = DynamicFactorModel(4, 2)
    for (name, model, data, m) in (
            ("VAR(2, 1)", VAR(2, 1), randn(rng, 2, T), 2),
            ("DynamicFactorModel(4, 2)", factor_model, randn(rng, 4, T), 6),
        )
        cov = [i == j ? 2.0 : 0.0 for i in 1:m, j in 1:m]
        push!(
            out, _scenario(
                (x, y, cov) -> _kalman(x, model, y, cov),
                0.2 .* randn(rng, dimension(as(parameter_space(model)))),
                (Constant(data), Constant(cov)),
                "$name Kalman log likelihood", with_reference
            )
        )
    end
    push!(
        out, _scenario(
            (x, εf, εi) -> _factor_simulate(x, factor_model, εf, εi),
            0.2 .* randn(rng, dimension(as(parameter_space(factor_model)))),
            (Constant(randn(rng, 2, T)), Constant(randn(rng, 4, T))),
            "DynamicFactorModel(4, 2) simulate", with_reference
        )
    )
    irw = IntegratedRandomWalk(2)
    push!(
        out, _scenario(
            (x, ε) -> _simulate(x, irw, ε), [0.1],
            (Constant(randn(rng, 1, T)),), "IntegratedRandomWalk(2) simulate",
            with_reference
        )
    )
    # A bare integrated random walk has a deterministic first output from a
    # fixed start, so its likelihood is scored with irregular noise.
    spline = add(trend = irw, irregular = WhiteNoise())
    spline_cov = [i == j ? 2.0 : 0.0 for i in 1:3, j in 1:3]
    push!(
        out, _scenario(
            (x, y, cov) -> _kalman(x, spline, y, cov), [0.1, -0.2],
            (Constant(y), Constant(spline_cov)),
            "add(IntegratedRandomWalk(2), WhiteNoise()) Kalman log likelihood",
            with_reference
        )
    )
    for (name, model, data, ahead) in (
            ("ARIMA(1, 1, 1)", ARIMA(1, 1, 1), cumsum(y), randn(rng, 10)),
            ("ETS(:A, :Ad, :A; period = 4)", seasonal, y, randn(rng, 10)),
            ("VAR(2, 1)", VAR(2, 1), randn(rng, 2, T), randn(rng, 2, 10)),
        )
        push!(
            out, _scenario(
                (x, y, ε) -> _forecast(x, model, y, ε),
                0.3 .* randn(rng, dimension(as(parameter_space(model)))),
                (Constant(data), Constant(ahead)), "$name forecast",
                with_reference
            )
        )
    end
    varima = VARIMA(2, 1, 1, 1)
    push!(
        out, _scenario(
            (x, y, ε) -> _forecast(x, ARIMA(1, 1, 1), y, ε), [0.2, 0.0, 1.2],
            (Constant(cumsum(y)), Constant(randn(rng, 10))),
            "ARIMA(1, 1, 1) forecast of an explosive series", with_reference
        ),
        _scenario(
            (x, y, ε) -> _forecast(x, varima, y, ε),
            0.2 .* randn(rng, dimension(as(parameter_space(varima)))),
            (
                Constant(cumsum(randn(rng, 2, T); dims = 2)),
                Constant(randn(rng, 2, 10)),
            ),
            "VARIMA(2, 1, 1, 1) forecast", with_reference
        )
    )
    trend, tied = LocalLinearTrendModel(), LocalLevelModel()
    push!(
        out, _scenario(
            (x, y, ε, ε0, cov) -> _filtered_forecast(x, trend, y, ε, ε0, cov),
            log.([0.5, 0.1, 0.8]),
            (
                Constant(cumsum(y)), Constant(randn(rng, 3, 10)),
                Constant(randn(rng, 3)),
                Constant([i == j ? 10.0 : 0.0 for i in 1:3, j in 1:3]),
            ),
            "LocalLinearTrendModel Kalman forecast", with_reference
        ),
        # The level and the irregular term have equal filtered variances.
        _scenario(
            (x, y, ε, ε0, cov) -> _filtered_forecast(x, tied, y, ε, ε0, cov),
            log.([0.3, 0.5]),
            (
                Constant(y), Constant(fill(0.1, 2, 10)), Constant([1.0, 0.5]),
                Constant([1.0 0.0; 0.0 0.0]),
            ),
            "LocalLevelModel Kalman forecast", with_reference
        )
    )
    # Blocks otherwise reached only inside named models, with their own
    # stream so the scenarios above keep their draws.
    rng2 = StableRNG(2)
    for (name, block) in (
            ("SeasonalAR(2, 4)", SeasonalAR(2, 4)),
            ("SeasonalMA(1, 4)", SeasonalMA(1, 4)),
        )
        x = 0.3 .* randn(rng2, dimension(as(parameter_space(block))))
        push!(
            out, _scenario(
                (x, y) -> _loglik(x, block, y), x, (Constant(y),),
                "$name log likelihood", with_reference
            ),
            _scenario(
                (x, ε) -> _simulate(x, block, ε), x, (Constant(ε),),
                "$name simulate", with_reference
            )
        )
    end
    for (name, model) in (
            ("SeasonalVAR(2, 1, 4)", SeasonalVAR(2, 1, 4)),
            ("VARIMA(2, 1, 1, 1)", VARIMA(2, 1, 1, 1)),
        )
        x = 0.2 .* randn(rng2, dimension(as(parameter_space(model))))
        push!(
            out, _scenario(
                (x, y) -> _model_loglik(x, model, y), x,
                (Constant(cumsum(randn(rng2, 2, T); dims = 2)),),
                "$name log likelihood", with_reference
            ),
            _scenario(
                (x, ε) -> _simulate(x, model, ε), x,
                (Constant(randn(rng2, 2, T)),), "$name simulate",
                with_reference
            )
        )
    end
    regression = regress(MA(1), Covariates(2; max_lag = 1))
    push!(
        out, _scenario(
            (x, y, X) -> _regress_loglik(x, regression, y, X),
            0.3 .* randn(rng2, dimension(as(parameter_space(regression)))),
            (Constant(y), Constant(randn(rng2, 2, T))),
            "regress(MA(1), Covariates(2; max_lag = 1)) log likelihood",
            with_reference
        )
    )
    loaded = loadings(VAR(2, 1), 2, 3)
    push!(
        out, _scenario(
            (x, ε) -> _simulate(x, loaded, ε),
            0.2 .* randn(rng2, dimension(as(parameter_space(loaded)))),
            (Constant(randn(rng2, 2, T)),),
            "loadings(VAR(2, 1), 2, 3) simulate", with_reference
        )
    )
    counts = observe(link(AR(1), exp), (μ, θ) -> Poisson(μ))
    push!(
        out, _scenario(
            (x, y, ε) -> _observed_loglik(x, counts, y, ε), [0.2, -0.5],
            (Constant(Float64.(rand(rng, 0:5, T))), Constant(ε)),
            "observe(link(AR(1), exp), Poisson) log likelihood",
            with_reference
        )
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
        push!(
            out, _scenario(
                (x, y) -> _model_loglik(x, model, y),
                0.3 .* randn(rng, dimension(as(parameter_space(model)))),
                (Constant(data),), "$name log likelihood", with_reference
            )
        )
    end
    push!(
        out, _scenario(
            (x, u) -> _driven(x, INGARCH(1, 1), u),
            0.3 .* randn(rng, 3), (Constant(counts_y),), "INGARCH(1, 1) mean",
            with_reference
        )
    )
    volatility = StochasticVolatility()
    push!(
        out, _scenario(
            (x, y, ε) -> _observed_loglik(x, volatility, y, ε),
            [0.5, -0.5, 0.2], (Constant(residuals), Constant(ε)),
            "StochasticVolatility() log likelihood", with_reference
        )
    )
    region = (; stationary = true, invertible = true)
    for (name, model) in (
            ("ARIMA(2,1,2)", ARIMA(2, 1, 2; region...)),
            (
                "SARIMA((1,0,1),(1,1,1),4)",
                SARIMA((1, 0, 1), (1, 1, 1), 4; region...),
            ),
        )
        x = 0.3 .* randn(rng, dimension(as(parameter_space(model))))
        push!(
            out, _scenario(
                (x, y) -> _model_loglik(x, model, y), x, (Constant(y),),
                "stationary and invertible $name log likelihood", with_reference
            )
        )
    end
    bounded = ARIMAX(2, 1, 1, 2; region...)
    push!(
        out, _scenario(
            (x, y, X) -> _regression_loglik(x, bounded, y, X),
            0.3 .* randn(rng, dimension(as(parameter_space(bounded)))),
            (Constant(y), Constant(covariates)),
            "stationary and invertible ARIMAX(2,1,1,2) log likelihood",
            with_reference
        )
    )
    # From a constant history: a seasonal state, coupled series, a link, and
    # blocks of order zero, whose history is empty.
    level = [0.3 0.4 0.2 0.1; 0.1 0.1 0.2 0.1; -0.2 0.5 0.1 -0.4]
    linked, errors = link(ARIMA(1, 0, 1), exp), ARIMA(1, 0, 1)
    seasonal_arima = SARIMA((1, 0, 1), (1, 0, 0), 4)
    regressed = regress(errors, Covariates(2; max_lag = 1))
    start, none = Constant([0.4]), Constant(Float64[])
    push!(
        out, _scenario(
            (x, y, ε, h1, h2, h3, h4) ->
            _forecast_from(x, linked, y, ε, ((h1, h2, h3), h4)),
            0.2 .* randn(rng, 3),
            (Constant(exp.(y)), Constant(ones(3)), start, start, none, none),
            "link(ARIMA(1, 0, 1), exp) forecast from a history",
            with_reference; prepare = true
        ),
        _scenario(
            (x, y, ε, h1, h2, h3, h4, h5, h6) -> _forecast_from(
                x, seasonal_arima, y, ε, (h1, h2, h3, h4, h5, h6)
            ),
            0.2 .* randn(rng, 4),
            (
                Constant(y), Constant(ones(3)), start, none, start,
                Constant([0.1, 0.2, 0.3, 0.4]), none, none,
            ),
            "SARIMA forecast from a history", with_reference
        )
    )
    push!(
        out, _scenario(
            (x, y, h) -> _loglik_from(x, seasonal, y, h),
            0.3 .* randn(rng, 5), (Constant(y), Constant(level)),
            "ETS(:A, :Ad, :A; period = 4) log likelihood from a history",
            with_reference
        ),
        _scenario(
            (x, ε, h) -> _simulate_from(x, seasonal, ε, h),
            0.3 .* randn(rng, 5), (Constant(randn(rng, T)), Constant(level)),
            "ETS(:A, :Ad, :A; period = 4) simulate from a history",
            with_reference
        ),
        _scenario(
            (x, ε, h) -> _simulate_from(x, VAR(2, 1), ε, h),
            0.2 .* randn(rng, 6),
            (Constant(randn(rng, 2, T)), Constant([0.4; -0.2;;])),
            "VAR(2, 1) simulate from a history", with_reference
        ),
        _scenario(
            (x, y, X, ε, h1, h2, h3, hx) -> _regression_forecast_from(
                x, regressed, y, X, ε, ((h1, h2, h3), hx)
            ),
            0.2 .* randn(rng, dimension(as(parameter_space(regressed)))),
            (
                Constant(y), Constant(covariates), Constant(ones(3)), start,
                start, none, Constant([0.3; -0.1;;]),
            ),
            "regress(ARIMA(1, 0, 1), Covariates(2)) forecast from a history",
            with_reference
        )
    )
    # The history of a feedback block, values that are not zero.
    counts_model = observe(INGARCH(1, 1), _poisson)
    push!(
        out, _scenario(
            (x, y, input, output) ->
            _loglik_from(x, counts_model, y, (; input, output)),
            0.3 .* randn(rng, 3),
            (Constant(counts_y), Constant([2.0]), Constant([1.5])),
            "observe(INGARCH(1, 1), Poisson) from a history",
            with_reference
        )
    )
    # Counts from latent draws fitted along with the parameters.
    drawn = observe(link(AR(1), exp), (μ, θ) -> Poisson(μ))
    push!(
        out, _scenario(
            (x, k) -> _latent_counts(x, drawn, k),
            vcat(0.4, -0.5, 0.5 .* randn(rng, T)),
            (Constant(Float64.(rand(rng, 0:4, T))),),
            "observe(link(AR(1), exp), Poisson) with latent draws",
            with_reference
        ),
        # Enzyme treats the coefficients as constants of the caller.
        _scenario(
            (ε, φ) -> sum(abs2, simulate(AR(2), (; φ, σ = 0.7), ε)),
            randn(rng, T), (Constant([0.5, -0.2]),),
            "AR(2) simulate with fixed coefficients", with_reference
        ),
        # The other scenarios build their model outside the function.
        _scenario(
            (x, y) -> logpdf(link(AR(1), exp)((φ = [x[1]], σ = exp(x[2]))), y),
            [0.5, -0.3], (Constant(exp.(y)),),
            "link(AR(1), exp) built inside log likelihood", with_reference
        )
    )
    edge = add(ar = AR(1), noise = WhiteNoise())
    push!(
        out, _scenario(
            (x, y) -> _kalman(x, edge, y, nothing), [0.9999, 0.0, 0.0],
            (Constant(y),),
            "AR(1) Kalman log likelihood near the edge of its stationary set",
            with_reference
        )
    )
    noisy_gp = add(gp = StateSpaceGP(Matern32Kernel()), noise = WhiteNoise())
    for (name, model, data) in (
            ("add(StateSpaceGP(Matern32Kernel()), WhiteNoise())", noisy_gp, y),
            ("DynamicFactorModel(4, 2)", factor_model, randn(rng, 4, T)),
        )
        push!(
            out, _scenario(
                (x, y) -> _kalman(x, model, y, nothing),
                0.2 .* randn(rng, dimension(as(parameter_space(model)))),
                (Constant(data),),
                "$name Kalman log likelihood from its stationary state",
                with_reference
            )
        )
    end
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

# # [Composing models](@id composing-models)
#
# Verbs build models from blocks, and most return a block, so they nest.
# The last section uses a model as a latent process in a larger model.

using ComposableTimeSeries: AR, MA, Differencing, RandomWalk, ARIMA, SARIMA,
    chain, add, replicate, link, observe, custom, ARIMAX, BasicStructuralModel,
    statespace, ETS, simulate, innovations, parameter_space, INGARCH,
    IntegratedRandomWalk, WhiteNoise
using ComposableRecurrences: ComposableRecurrences, Recurrence
using Distributions: Normal, Poisson, TDist, logpdf
using GeneralisedFilters: KalmanFilter
using LinearAlgebra: Diagonal
using Random: Xoshiro
using AlgebraOfGraphics, CairoMakie
using TransformVariables: as, asℝ, asℝ₊, as𝕀

# ## `chain`
#
# `chain` runs blocks in series: each block's output is the next block's input.
# Only the first block may have noise.
# A moving average, then an autoregression without noise of its own, then one cumulative sum, is an ARIMA(1, 1, 1) model.

model = chain(MA(1), AR(1; noise = false), Differencing(1))
keys(parameter_space(model))

# `ARIMA` builds the same chain.

θ = (θ = [0.3], σ = 1.0, φ = [0.6])
ε = randn(Xoshiro(1), 100)
y = simulate(ARIMA(1, 1, 1), θ, ε)
y == simulate(model, θ, ε)

# `innovations` runs the chain backwards and recovers the noise.

innovations(ARIMA(1, 1, 1), θ, y) ≈ θ.σ .* ε

# A model with parameter values, `model(θ)`, is a distribution over series, and `logpdf` gives the log likelihood.
# The noise is normal unless another distribution is given, here a t distribution with 4 degrees of freedom.

logpdf(model(θ), y), logpdf(model(θ; noise = θ -> θ.σ * TDist(4)), y)

# ### Starting a series
#
# `history` holds the values from before the first step, oldest first, and is zero by default.
# For an autoregression and for differencing they are past outputs, as levels.
# A starting level and slope convert to the last two levels.

level0, slope0 = 7.0, 2.0
simulate(
    Differencing(2), (;), nothing; input = zeros(3),
    history = [level0 - slope0, level0]
)

# For a moving average they are the last values of its input plus noise, on the scale of the series, so standard draws are multiplied by `σ`.

θ_ma = (θ = [0.5], σ = 2.0)
simulate(MA(1), θ_ma, zeros(2); history = θ_ma.σ .* [1.0])

# A chain takes a tuple with one history for each block, here none for the moving average of order zero.

θ_start = (θ = Float64[], σ = 1.0, φ = [0.5])
simulate(
    ARIMA(1, 1, 0), θ_start, zeros(3); history = (Float64[], [2.0], [100.0])
)

# Values in another form have the right size, so they change the model without an error.

# ### Seasonal blocks
#
# Seasonal blocks act at a lag of one period.
# Chaining them with the other blocks multiplies the lag polynomials, which is how `SARIMA` is defined.

seasonal = SARIMA((1, 0, 1), (1, 1, 0), 12)
θ_seasonal = (θ = [0.3], σ = 1.0, Θ = Float64[], φ = [0.5], Φ = [0.4])
monthly = simulate(seasonal, θ_seasonal, randn(Xoshiro(9), 48))
logpdf(seasonal(θ_seasonal), monthly)

# An exponential smoothing model, `ETS`, is a block with a single noise term, so it can be the first block in a `chain`.
# Here Holt's linear trend model describes the changes in a series, and `Differencing(1)` sums them.

holt = chain(ETS(:A, :A, :N), Differencing(1))
θ_holt = (α = 0.4, β = 0.1, σ = 1.0)
level = simulate(holt, θ_holt, randn(Xoshiro(3), 60))
logpdf(holt(θ_holt), level)

# The likelihood is conditional on the starting state, which is zero unless `history` is given.
# A series that starts near 100 needs its starting level passed in, or it looks very unlikely.

ses = ETS(:A, :N, :N)
θ_ses = (α = 0.4, σ = 1.0)
start = fill(100.0, 1, 1)
sales = simulate(ses, θ_ses, randn(Xoshiro(4), 40); history = start)
logpdf(ses(θ_ses), sales), logpdf(ses(θ_ses; history = start), sales)

# ## `add`
#
# `add` sums named blocks, each with its own noise.
# A random-walk level plus an autoregressive cycle is one example.
# Its parameters and draws are named tuples keyed by the block names.

structural = add(level = RandomWalk(), cycle = AR(1))
θ_sum = (level = (; σ = 0.1), cycle = (φ = [0.8], σ = 0.5))
draws = (level = randn(Xoshiro(5), 20), cycle = randn(Xoshiro(6), 20))
simulate(structural, θ_sum, draws)

# Structural models are sums of state-space blocks.
# `BasicStructuralModel(s)` adds a local linear trend, a seasonal of period `s` and irregular noise, and `statespace` gives the arrays of its linear Gaussian form.

bsm = BasicStructuralModel(4)
θ_bsm = (
    trend = (σ_level = 0.1, σ_slope = 0.05), season = (; σ = 0.2),
    irregular = (; σ = 0.3),
)
draws_bsm = (
    trend = randn(Xoshiro(12), 2, 24), season = randn(Xoshiro(13), 24),
    irregular = randn(Xoshiro(14), 24),
)
size(statespace(bsm, θ_bsm).T)

# A sum has no inverse, so its likelihood comes from a Kalman filter in GeneralisedFilters.jl, given the covariance of the initial state.

initial = Matrix(Diagonal(vcat(fill(10.0, 5), 0.0)))
y_bsm = simulate(bsm, θ_bsm, draws_bsm)
logpdf(bsm(θ_bsm; cov = initial, filter = KalmanFilter()), y_bsm)

# [Using other packages](@ref using-other-packages) shows the filter in more detail.

# Smooth trends are state-space blocks too.
# An integrated random walk of order 2 is the discrete prior of a cubic smoothing spline.
# It adds to irregular noise like any other block.

smooth = add(trend = IntegratedRandomWalk(2), irregular = WhiteNoise())
θ_smooth = (trend = (; σ = 0.05), irregular = (; σ = 0.3))
y_smooth = simulate(
    smooth, θ_smooth,
    (trend = randn(Xoshiro(15), 1, 40), irregular = randn(Xoshiro(16), 40))
)
logpdf(
    smooth(
        θ_smooth; cov = Matrix(Diagonal([10.0, 1.0, 0.0])),
        filter = KalmanFilter()
    ), y_smooth
)

# ## `replicate`
#
# `replicate` runs several series with shared parameters in one call.
# Draws and outputs are matrices with one row per series.

many = replicate(ARIMA(1, 1, 0), 3)
θ_many = (θ = Float64[], σ = 1.0, φ = [0.5])
paths = simulate(many, θ_many, randn(Xoshiro(7), 3, 10))
size(paths)

# ## `regress`
#
# `regress` adds the effect of covariates to a block, each covariate with its own weights on recent lags.
# The model's input is the covariate matrix, one row per covariate.
# `ARIMAX` is regression on covariates with ARIMA errors.

arimax = ARIMAX(1, 0, 0, 2; max_lag = 1)
θ_x = (θ = Float64[], σ = 1.0, φ = [0.5], β = [1.0 0.5; -0.5 0.0])
covariates = randn(Xoshiro(10), 2, 30)
y_x = simulate(arimax, θ_x, randn(Xoshiro(11), 30); input = covariates)
logpdf(arimax(θ_x; input = covariates), y_x)

# ## `link`
#
# `link` passes each output through a function, here `exp` to give a positive series.

positive = link(RandomWalk(), exp)
simulate(positive, (; σ = 0.1), randn(Xoshiro(2), 5))

# ## `observe`
#
# `observe` adds an observation model on top of a block.
# Here counts are Poisson with a mean that follows a log-scale random walk.
# Simulation takes uniform draws through the observation quantile.

counts = observe(positive, (μ, θ) -> Poisson(10μ))
ε, u = randn(Xoshiro(3), 30), rand(Xoshiro(4), 30)
cases = simulate(counts, (; σ = 0.1), ε, u)

# The distribution of the counts given the draws of the latent path scores them.

logpdf(counts((; σ = 0.1); latent = ε), cases)

# ### Observations fed back
#
# In an INGARCH model the mean follows the past counts, so the block takes the counts as its input and gives the mean.
# Observing it scores the counts at the mean they give, with no latent draws.

ingarch = observe(INGARCH(1, 1), (λ, θ) -> Poisson(λ))
θc = (ω = 2.0, α = [0.4], β = [0.3])
logpdf(ingarch(θc), cases)

# Simulation draws each count through the quantile at a uniform draw and feeds it into the next mean.
# A GARCH model does the same for the variance of residuals.

simulate(ingarch, θc, nothing, u)

# ## `custom`
#
# `custom` wraps a user's own ComposableRecurrences operators as a block.
# Here a user-written modifier smooths each step and then caps it softly.
# A modifier defines `init` for its starting state and `step` for one step.

struct SmoothCap{A, C}
    a::A
    c::C
end
ComposableRecurrences.init(::SmoothCap, θ, history) = last(history)
function ComposableRecurrences.step(::SmoothCap, θ, v, s)
    s′ = θ.a * s + (1 - θ.a) * v
    return θ.c * tanh(s′ / θ.c), s′
end

capped = custom(
    θ -> Recurrence(θ.φ; modifiers = (SmoothCap(θ.a, θ.c),));
    parameter_space = (φ = as(Vector, asℝ, 1), σ = asℝ₊, a = as𝕀, c = asℝ₊),
    nhistory = 1
)
capped_θ = (φ = [0.9], σ = 1.0, a = 0.5, c = 2.0)
simulate(chain(capped, Differencing(1)), capped_θ, randn(Xoshiro(8), 10))

# The block composes with the verbs, as here with `chain`.
# It has no inverse, so it has no likelihood; pass `inverse` to `custom` to add one.

# ## A latent process in a larger model
#
# A model also serves as one part of a larger model, such as the growth of an epidemic behind reported cases.
# Here the log of the expected cases follows an ARIMA(1, 1, 0) model, reports are lower at weekends, and the cases are Poisson.
# `simulate` turns the latent draws into the latent path, so the larger model is a function of its parameters and draws.

trend = ARIMA(1, 1, 0)
θ_trend = (θ = Float64[], σ = 0.05, φ = [0.5])
weekday = [1.1, 1.1, 1.1, 1.1, 1.1, 0.8, 0.7]

function expected_cases(θ, ε)
    growth = simulate(trend, θ.trend, ε)
    return exp.(θ.start .+ growth) .* θ.weekday[mod1.(eachindex(ε), 7)]
end

θ_cases = (trend = θ_trend, start = log(50.0), weekday = weekday)
ε_cases = randn(Xoshiro(15), 70)
μ_cases = expected_cases(θ_cases, ε_cases)
reported = rand.(Xoshiro(16), Poisson.(μ_cases))
draw(
    data((day = 1:70, cases = reported)) * mapping(:day, :cases) *
        visual(Scatter) +
        data((day = 1:70, cases = μ_cases)) * mapping(:day, :cases) *
        visual(Lines);
    axis = (xlabel = "Day", ylabel = "Cases")
)

# The log joint density of the draws and the reported cases is all a sampler needs to fit the larger model.

function log_joint(θ, ε, cases)
    prior = sum(x -> logpdf(Normal(), x), ε)
    return prior + sum(logpdf.(Poisson.(expected_cases(θ, ε)), cases))
end
log_joint(θ_cases, ε_cases, reported)

# ## Next steps
#
# [Multivariate models](@ref multivariate-models) builds models for several series that affect each other, and [Using other packages](@ref using-other-packages) filters and fits models with other packages.

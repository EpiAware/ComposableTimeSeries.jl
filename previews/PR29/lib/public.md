# Public API — ComposableTimeSeries.jl

    ComposableTimeSeries

Composable time series models built from small blocks.

Each block is a light specification of one part of a model, such as
autoregression or differencing. Verbs combine blocks into larger models, and
named models such as ARIMA are constructors over blocks and verbs. All
computation runs through the operators in ComposableRecurrences.

The named models are exported.
The blocks, verbs and interface functions have generic names, so they are
public but not exported: import them by name, as in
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

## `AR`

    AR(p; noise = true)

An autoregression of order `p`:

```math
y_t = \sum_{l=1}^{p} \phi_l y_{t-l} + u_t,
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `φ`, a vector of length `p` on the real line, and, with noise,
`σ` positive.
The history is the last `p` outputs.
The order `p` is at least 0; with `p = 0` the input passes through.

# Examples

```jldoctest
using ComposableTimeSeries: AR, parameters
keys(parameters(AR(2)))

# output

(:φ, :σ)
```

## `ARIMA`

    ARIMA(p, d, q)

An ARIMA model: a moving average of order `q`, then an autoregression of
order `p`, then `d` sums.

```math
\phi(B) (1 - B)^d y_t = \theta(B) \sigma \epsilon_t,
```

where ``\phi(B) = 1 - \sum_l \phi_l B^l`` and
``\theta(B) = 1 + \sum_l \theta_l B^l``.
This is `chain(MA(q), AR(p; noise = false), Difference(d))`, with
`Normal(0, σ)` as the default noise model for [`loglik`](@ref).

Parameters: `θ` (length `q`), `σ` positive and `φ` (length `p`).

# Arguments
- `p`: the order of the autoregression.
- `d`: the order of differencing.
- `q`: the order of the moving average.

# Examples

```jldoctest
using ComposableTimeSeries: ARIMA, simulate, loglik
θ = (θ = [0.3], σ = 1.0, φ = [0.5])
y = simulate(ARIMA(1, 1, 1), θ, [1.0, 0.0, 0.0])
loglik(ARIMA(1, 1, 1), θ, y) ≈ -1 / 2 - 3 * log(2π) / 2

# output

true
```

## `ARIMAX`

    ARIMAX(p, d, q, k; lags = 0)

Regression on `k` covariates with ARIMA errors:

```math
y_t = \eta_t + \sum_{j=1}^{k} \sum_{l=0}^{L} \beta_{j,l} x_{j,t-l},
```

where ``\eta_t`` follows `ARIMA(p, d, q)` and ``L`` is `lags`.
This is `regress(ARIMA(p, d, q), Covariates(k; lags))`, with `Normal(0, σ)`
as the default noise model for [`loglik`](@ref).
The input is the `k × T` covariate matrix.

Parameters: `θ`, `σ`, `φ` and `β`.

# Arguments
- `p`, `d`, `q`: the ARIMA orders of the errors.
- `k`: the number of covariates.

# Keyword Arguments
- `lags`: the number of lags of each covariate beyond lag 0.

# Examples

```jldoctest
using ComposableTimeSeries: ARIMAX, parameters
keys(parameters(ARIMAX(1, 0, 1, 2; lags = 1)))

# output

(:θ, :σ, :φ, :β)
```

## `AbstractBlock`

    AbstractBlock

A block: one part of a time series model, holding structure only.

A block maps an input series to an output series through
ComposableRecurrences operators, optionally adding its own noise to the
input first.
A block holds orders, periods and whether it has noise, never parameter
values.
A block runs on one series, a vector over time.

# Interface

  - [`parameters`](@ref): the parameters as a named tuple of
    TransformVariables.jl transformations, which map unconstrained values to
    the parameters and give the log Jacobian.
  - [`nstate`](@ref): the number of past values the block starts from.
  - [`nnoise`](@ref): the number of standard draws the block takes per step.
  - [`build`](@ref): the `forward` and `inverse` operators from parameter
    values.
  - [`noise_scale`](@ref): the scale on the standard draws, for a block with
    noise.

Every block implements `parameters`, `nstate`, `nnoise` and `build`; only a
block with noise implements `noise_scale`, and `build` may give
`inverse = nothing` for a block with no inverse.
[`simulate`](@ref), [`innovations`](@ref) and [`loglik`](@ref) work for
any block that implements these.
[`custom`](@ref) builds a block from operators without a new type.

## `BasicStructuralModel`

    BasicStructuralModel(s; seasonal = DummySeasonal(s))

The basic structural model: a local linear trend, a seasonal of period `s`
and irregular noise,
`add(trend = LocalTrend(), season = seasonal, irregular = WhiteNoise())`.
Pass `seasonal = TrigSeasonal(s)` for the trigonometric form.

Parameters: `trend = (; σ_level, σ_slope)`, `season = (; σ)` and
`irregular = (; σ)`.

# Arguments
- `s`: the seasonal period.

# Keyword Arguments
- `seasonal`: the seasonal block.

# Examples

```jldoctest
using ComposableTimeSeries: BasicStructuralModel, parameters
keys(parameters(BasicStructuralModel(12)))

# output

(:trend, :season, :irregular)
```

## `Covariates`

    Covariates(k; lags = 0)

The effect of `k` covariates, each with its own weights on lags 0 to
`lags`:

```math
y_t = \sum_{j=1}^{k} \sum_{l=0}^{L} \beta_{j,l} x_{j,t-l},
```

where ``L`` is `lags`.
The input is a `k × T` matrix of covariates, and the output one series.
It has no noise and no inverse, so on its own it has no likelihood; it
enters a model through [`regress`](@ref).

Parameters: `β`, a `k × (lags + 1)` matrix on the real line, lag 0 first.
The history is the last `lags` values of each covariate, a `k × lags`
matrix.

# Examples

```jldoctest
using ComposableTimeSeries: Covariates, simulate
x = [1.0 2.0 3.0; 0.0 1.0 0.0]
β = [1.0 0.5; 2.0 0.0]
simulate(Covariates(2; lags = 1), (; β), nothing; input = x)

# output

3-element Vector{Float64}:
 1.0
 4.5
 4.0
```

## `Cycle`

    Cycle()

A stochastic cycle: a damped rotation of two states with frequency
``\lambda`` and damping ``\rho``, each state with noise of scale ``\sigma``,

```math
\begin{pmatrix} c_t \\ c^*_t \end{pmatrix} = \rho
\begin{pmatrix} \cos\lambda & \sin\lambda \\ -\sin\lambda & \cos\lambda
\end{pmatrix}
\begin{pmatrix} c_{t-1} \\ c^*_{t-1} \end{pmatrix} + \sigma \epsilon_t,
```

with output ``c_t``.
The draws are a `2 × T` matrix and the history a `2 × 1` matrix.

Parameters: `ρ` in ``(0, 1)``, `λ` in ``(0, \pi)`` and `σ` positive.

# Examples

```jldoctest
using ComposableTimeSeries: Cycle, simulate
y = simulate(Cycle(), (ρ = 1.0, λ = π / 2, σ = 1.0), [1.0 0.0; 0.0 0.0])
round.(y) .+ 0.0

# output

2-element Vector{Float64}:
 1.0
 0.0
```

## `Difference`

    Difference(d; period = 1)

Differencing of order `d` at lag `period`, with no parameters and no noise.

The forward operator sums its input `d` times at that lag, and the inverse
operator differences its output `d` times:

```math
(1 - B^s)^d y_t = u_t,
```

where ``B`` is the backshift operator and ``s`` the period.
The history is the last `d s` outputs.
The order `d` is at least 0, with `d = 0` passing the input through, and
the period at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: Difference, simulate
simulate(Difference(1), (;), nothing; input = [1.0, 2.0, 3.0])

# output

3-element Vector{Float64}:
 1.0
 3.0
 6.0
```

## `DummySeasonal`

    DummySeasonal(s)

A dummy seasonal of period `s`, whose last `s` values sum to the noise:

```math
\gamma_t = -\sum_{j=1}^{s-1} \gamma_{t-j} + u_t,
```

where ``u_t`` is the input plus ``\sigma \epsilon_t``.

Parameters: `σ` positive.
The history is the last `s - 1` values.

# Examples

```jldoctest
using ComposableTimeSeries: DummySeasonal, simulate
simulate(DummySeasonal(3), (; σ = 1.0), [1.0, 2.0, 0.0, 0.0])

# output

4-element Vector{Float64}:
  1.0
  1.0
 -2.0
  1.0
```

## `ETS`

    ETS(error, trend, season; period = 0)

An exponential smoothing model in innovations state-space form, with a
single noise term that drives both the output and the states,

```math
y_t = w' x_{t-1} + \epsilon_t, \quad x_t = F x_{t-1} + g \epsilon_t,
```

with ``\epsilon_t \sim N(0, \sigma^2)`` by default.
The state ``x_t`` holds the level ``\ell_t``, the slope ``b_t`` when
there is a trend, and the last `period` seasonal terms
``s_t, \dots, s_{t - m + 1}`` when there is a season, so that

```math
\begin{aligned}
y_t &= \ell_{t-1} + \phi b_{t-1} + s_{t-m} + \epsilon_t, \\
\ell_t &= \ell_{t-1} + \phi b_{t-1} + \alpha \epsilon_t, \\
b_t &= \phi b_{t-1} + \beta \epsilon_t, \\
s_t &= s_{t-m} + \gamma \epsilon_t.
\end{aligned}
```

The codes follow the ETS naming.
`error` must be `:A`, as only additive errors are supported.
`trend` is `:N` (none), `:A` (additive, ``\phi = 1``) or `:Ad` (damped).
`season` is `:N` (none) or `:A` (additive, with `period` at least 2).

It has an inverse, so [`loglik`](@ref) gives its likelihood.
The draws and output are vectors; the history is the state before the
first step, a `k × 1` matrix with `k` states.
The likelihood is conditional on that state, which is zero unless
`history` is given, so centre the series or pass a history that starts the
level near the first value.
It cannot be replicated.
[`statespace`](@ref) gives its arrays, with the noise as an extra first
state.

Parameters: `α`, then `β` with a trend, `φ` with a damped trend and `γ`
with a season, each in ``(0, 1)``, and `σ` positive.
The usual extra limits, such as ``\beta < \alpha``, are not imposed.
The type is `ETS{trend, season}`: the error code, always `:A`, is not part
of it.

# Examples

```jldoctest
using ComposableTimeSeries: ETS, simulate
simulate(ETS(:A, :A, :N), (α = 0.5, β = 0.5, σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 1.0
 1.5
```

## `LocalLevelModel`

    LocalLevelModel()

A local level model: a random walk level plus irregular noise,
`add(level = RandomWalk(), irregular = WhiteNoise())`.

Parameters: `level = (; σ)` and `irregular = (; σ)`.

# Examples

```jldoctest
using ComposableTimeSeries: LocalLevelModel, parameters
keys(parameters(LocalLevelModel()))

# output

(:level, :irregular)
```

## `LocalLinearTrendModel`

    LocalLinearTrendModel(; damped = false)

A local linear trend model: a [`LocalTrend`](@ref) plus irregular noise,
`add(trend = LocalTrend(; damped), irregular = WhiteNoise())`.
With `damped = true` it is the damped trend model.

Parameters: `trend = (; σ_level, σ_slope)`, with `φ` when damped, and
`irregular = (; σ)`.

# Examples

```jldoctest
using ComposableTimeSeries: LocalLinearTrendModel, parameters
keys(parameters(LocalLinearTrendModel(; damped = true)))

# output

(:trend, :irregular)
```

## `LocalTrend`

    LocalTrend(; damped = false)

A local linear trend: a level and a slope, each with its own noise,

```math
\mu_t = \mu_{t-1} + \beta_{t-1} + \sigma_\mu \epsilon_{1,t}, \quad
\beta_t = \phi \beta_{t-1} + \sigma_\beta \epsilon_{2,t},
```

with output ``\mu_t``, and ``\phi = 1`` unless `damped = true`.
The draws are a `2 × T` matrix, level first; the history is the level and
slope before the first step, a `2 × 1` matrix.
It has no inverse, so it has no [`loglik`](@ref).

Parameters: `σ_level` and `σ_slope` positive, and with damping `φ` in
``(0, 1)``.
As for [`AR`](@ref), `φ` is limited only by its transformation, so a value
set directly above one gives an explosive path without an error.

# Examples

```jldoctest
using ComposableTimeSeries: LocalTrend, simulate
ε = [0.0 0.0 0.0; 1.0 0.0 0.0]
simulate(LocalTrend(), (σ_level = 1.0, σ_slope = 1.0), ε)

# output

3-element Vector{Float64}:
 0.0
 1.0
 2.0
```

## `MA`

    MA(q; noise = true)

A moving average of order `q`:

```math
y_t = u_t + \sum_{l=1}^{q} \theta_l u_{t-l},
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `θ`, a vector of length `q` on the real line, and, with noise,
`σ` positive.
The history is the last `q` values of ``u``.
The order `q` is at least 0; with `q = 0` the input passes through.

# Examples

```jldoctest
using ComposableTimeSeries: MA, simulate
simulate(MA(1), (θ = [0.5], σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 0.5
 0.0
```

## `RandomWalk`

    RandomWalk()

A random walk:

```math
y_t = y_{t-1} + u_t,
```

where ``u_t`` is the input plus ``\sigma \epsilon_t``.

Parameters: `σ` positive.
The history is the last output.

# Examples

```jldoctest
using ComposableTimeSeries: RandomWalk, simulate
simulate(RandomWalk(), (; σ = 2.0), [1.0, -1.0]; history = [5.0])

# output

2-element Vector{Float64}:
 7.0
 5.0
```

## `SARIMA`

    SARIMA((p, d, q), (P, D, Q), s)

A seasonal ARIMA model with period `s`:

```math
\phi(B) \Phi(B^s) (1 - B)^d (1 - B^s)^D y_t =
    \theta(B) \Theta(B^s) \sigma \epsilon_t.
```

This is `chain(MA(q), SeasonalMA(Q, s; noise = false),
AR(p; noise = false), SeasonalAR(P, s; noise = false), Difference(d),
Difference(D; period = s))`, with `Normal(0, σ)` as the default noise model
for [`loglik`](@ref).

Parameters: `θ`, `σ`, `Θ`, `φ` and `Φ`.

# Arguments
- `(p, d, q)`: the non-seasonal orders.
- `(P, D, Q)`: the seasonal orders.
- `s`: the period.

# Examples

```jldoctest
using ComposableTimeSeries: SARIMA, parameters
keys(parameters(SARIMA((1, 0, 1), (1, 1, 0), 12)))

# output

(:θ, :σ, :Θ, :φ, :Φ)
```

## `SeasonalAR`

    SeasonalAR(P, s; noise = true)

A seasonal autoregression of order `P` and period `s`:

```math
y_t = \sum_{k=1}^{P} \Phi_k y_{t-ks} + u_t,
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `Φ`, a vector of length `P` on the real line, and, with noise,
`σ` positive.
The history is the last `P s` outputs.
The order `P` is at least 0 and the period `s` at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalAR, simulate
simulate(SeasonalAR(1, 2), (Φ = [0.5], σ = 1.0), [1.0, 1.0, 0.0, 0.0])

# output

4-element Vector{Float64}:
 1.0
 1.0
 0.5
 0.5
```

## `SeasonalMA`

    SeasonalMA(Q, s; noise = true)

A seasonal moving average of order `Q` and period `s`:

```math
y_t = u_t + \sum_{k=1}^{Q} \Theta_k u_{t-ks},
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `Θ`, a vector of length `Q` on the real line, and, with noise,
`σ` positive.
The history is the last `Q s` values of ``u``.
The order `Q` is at least 0 and the period `s` at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalMA, simulate
simulate(SeasonalMA(1, 2), (Θ = [0.5], σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 0.0
 0.5
```

## `TrigSeasonal`

    TrigSeasonal(s)

A trigonometric seasonal of period `s`: one stochastic rotation for each
harmonic ``j = 1, \dots, \lfloor s/2 \rfloor`` at frequency
``\lambda_j = 2 \pi j / s``, every state with noise of scale ``\sigma``,
and output the sum of the first state of each harmonic.
For even `s` the last harmonic has one state, so there are `s - 1` states.
The draws are an `(s - 1) × T` matrix and the history an `(s - 1) × 1`
matrix.

Parameters: `σ` positive.

# Examples

```jldoctest
using ComposableTimeSeries: TrigSeasonal, simulate
y = simulate(TrigSeasonal(4), (; σ = 1.0), [1.0 0.0 0.0 0.0; zeros(2, 4)])
round.(y; digits = 12) .+ 0.0

# output

4-element Vector{Float64}:
  1.0
  0.0
 -1.0
  0.0
```

## `WhiteNoise`

    WhiteNoise()

Independent noise, ``y_t = u_t + \sigma \epsilon_t``, for the irregular
term of a structural model.

Parameters: `σ` positive.
It keeps no history.

# Examples

```jldoctest
using ComposableTimeSeries: WhiteNoise, simulate
simulate(WhiteNoise(), (; σ = 2.0), [1.0, -1.0])

# output

2-element Vector{Float64}:
  2.0
 -2.0
```

## `add`

    add(; blocks...)

The sum of named blocks, each run on the same input with its own noise.

Its parameters, draws and history are named tuples with one entry per
block, keyed by the block names.
A sum has no inverse, so [`innovations`](@ref) and [`loglik`](@ref) raise
an error for it.

# Keyword Arguments
- `blocks`: the blocks, each under its own name.

# Examples

```jldoctest
using ComposableTimeSeries: add, RandomWalk, AR, simulate
m = add(level = RandomWalk(), cycle = AR(1))
θ = (level = (; σ = 1.0), cycle = (φ = [0.5], σ = 1.0))
simulate(m, θ, (level = [1.0, 0.0], cycle = [1.0, 0.0]))

# output

2-element Vector{Float64}:
 2.0
 1.5
```

## `build`

    build(block, θ)

The ComposableRecurrences operators of `block` for parameter values `θ`, as
a named tuple of `forward` (input to output) and `inverse` (output to
input).

# Arguments
- `block`: the block.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: AR, build
keys(build(AR(1), (φ = [0.5], σ = 1.0)))

# output

(:forward, :inverse)
```

## `chain`

    chain(blocks...)

The blocks in series: each block's output is the next block's input.

Only the first block may have noise, so the chain is again a block whose
noise enters at the start.
Its parameters are those of its blocks, merged into one named tuple; two
blocks with a parameter of the same name raise an error.
Its history is a tuple with one history per block, each as for that block.
The chain keeps the default noise model of its first block, if it has one.

# Arguments
- `blocks`: the blocks, first to last.

# Examples

```jldoctest
using ComposableTimeSeries: chain, MA, AR, Difference, parameters
keys(parameters(chain(MA(1), AR(1; noise = false), Difference(1))))

# output

(:θ, :σ, :φ)
```

## `custom`

    custom(forward; parameters, nstate, inverse = nothing, noise = true)

A block from a user's own ComposableRecurrences operators.

`forward(θ)` returns the operator from the input to the output, and
`inverse(θ)`, if given, the operator back.
Each is a `Recurrence` or a `Convolution`, so a user-written operator
joins a model this way.
The inverse must undo the forward operator from the same history.
Without an inverse, [`innovations`](@ref) and [`loglik`](@ref) raise an
error.
To add a block as a new type instead, implement the
[`AbstractBlock`](@ref) interface.

# Arguments
- `forward`: a function from the parameter values to the forward operator.

# Keyword Arguments
- `parameters`: a named tuple of TransformVariables transformations; with
  noise it includes `σ`, the scale of the noise.
- `nstate`: the number of past values the operators start from.
- `inverse`: a function from the parameter values to the inverse operator,
  or `nothing`.
- `noise`: whether the block adds `σ` times a standard draw to its input.

# Examples

```jldoctest
using ComposableTimeSeries: custom, simulate
using ComposableRecurrences: Recurrence
using TransformVariables: as, asℝ, asℝ₊
ar = custom(
    θ -> Recurrence(θ.φ); parameters = (φ = as(Vector, asℝ, 1), σ = asℝ₊),
    nstate = 1
)
simulate(ar, (φ = [0.5], σ = 1.0), [1.0, 0.0])

# output

2-element Vector{Float64}:
 1.0
 0.5
```

## `innovations`

    innovations(block, θ, y; input = nothing, history = nothing,
        operators = build(block, θ))

The noise of `block` that gives output `y`, conditional on `history` and
`input`.

This passes `y` through the inverse operator and subtracts `input`.

# Arguments
- `block`: the block.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).
- `y`: the output series.

# Keyword Arguments
- `input`: a series subtracted after the inverse operator, or
  `nothing`.
- `history`: the [`nstate`](@ref) values before the first step, oldest
  first; zeros of the series' type when `nothing`.
- `operators`: the operators to run, by default [`build`](@ref) of
  `block` and `θ`.
  To run on a device, pass them moved there with
  `Adapt.adapt(ArrayType, build(block, θ))`, as for any
  ComposableRecurrences operator.

# Examples

```jldoctest
using ComposableTimeSeries: AR, innovations
innovations(AR(1), (φ = [0.5], σ = 1.0), [1.0, 0.5, 0.25])

# output

3-element Vector{Float64}:
 1.0
 0.0
 0.0
```

## `link`

    link(block, f)

The output of `block` passed through `f` at each step.

The inverse applies `InverseFunctions.inverse(f)`, and the log likelihood
adds the log Jacobian of that inverse from
`ChangesOfVariables.with_logabsdet_jacobian`, as `exp` and `log` have.
`link` raises an error if `f` lacks either.

# Arguments
- `block`: the block.
- `f`: the function applied to each output.

# Examples

```jldoctest
using ComposableTimeSeries: link, RandomWalk, simulate
simulate(link(RandomWalk(), exp), (; σ = 1.0), [0.0, 1.0])

# output

2-element Vector{Float64}:
 1.0
 2.718281828459045
```

## `loglik`

    loglik(block, θ, y[, noise]; input = nothing, history = nothing,
        operators = build(block, θ))

The log likelihood of `y` conditional on `history` and `input`.
The history is zeros unless given, so for a series that does not start
near zero, centre it or pass a history.

It is the noise density of the innovations, plus the log Jacobian of the
map from `y` to them, which is zero unless the block includes a
[`link`](@ref).

# Arguments
- `block`: a block with noise.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).
- `y`: the output series.
- `noise`: a function from `θ` to the distribution of the noise at each
  step, a Distributions.jl distribution or any object with a
  `Distributions.logpdf` method.
  Only named models such as [`ARIMA`](@ref) give a default.

# Keyword Arguments
- `input`, `history`, `operators`: as for [`innovations`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: AR, loglik
using Distributions: Normal
y = [1.0, 0.5, 0.25]
loglik(AR(1), (φ = [0.5], σ = 1.0), y, θ -> Normal(0, θ.σ)) ≈
    sum(e -> -e^2 / 2 - log(2π) / 2, [1.0, 0.0, 0.0])

# output

true
```

## `nnoise`

    nnoise(block)

The number of standard draws that `block` takes at each step.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, Difference, nnoise
(nnoise(AR(1)), nnoise(AR(1; noise = false)), nnoise(Difference(1)))

# output

(1, 0, 0)
```

## `noise_scale`

    noise_scale(block, θ)

The scale that `block` puts on its standard draws, for parameter values
`θ`.

Only a block with noise defines it.

# Arguments
- `block`: a block with noise.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: AR, noise_scale
noise_scale(AR(1), (φ = [0.5], σ = 2.0))

# output

2.0
```

## `nstate`

    nstate(block)

The number of past values that `block` starts from.

The same values serve as history for both the forward and the inverse
operator.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, nstate
nstate(AR(3))

# output

3
```

## `observe`

    observe(block, obs; parameters = (;))

Observations of the output of `block`.

`obs(μ, θ)` gives the distribution of the observation at a step whose
output is `μ`: a Distributions.jl distribution or any object with
`Distributions.logpdf` and `Distributions.quantile` methods.
The observed model's parameters are those of `block` merged with
`parameters`, the observation model's own transformations.

Simulate with `simulate(observed, θ, ε, u)`, where `u` are uniform draws
passed through the observation quantile, and score with
`loglik(observed, θ, y; latent = ε)`, the log density of `y` given the
output from the latent draws `ε`.
Both also take the keyword arguments of [`simulate`](@ref).

# Arguments
- `block`: the block whose output is observed.
- `obs`: a function from an output and the parameters to a distribution.

# Keyword Arguments
- `parameters`: a named tuple of TransformVariables transformations for
  the observation model.

# Examples

```jldoctest
using ComposableTimeSeries: observe, link, RandomWalk, simulate
using Distributions: Poisson
m = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
simulate(m, (; σ = 1.0), [0.0, 1.0], [0.5, 0.5])

# output

2-element Vector{Int64}:
 1
 3
```

## `parameters`

    parameters(block)

The parameters of `block`, as a named tuple of TransformVariables
transformations from unconstrained values.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, parameters
using TransformVariables: as, dimension
dimension(as(parameters(AR(2))))

# output

3
```

## `regress`

    regress(block, covariates)

A block plus the effect of covariates: regression with errors that follow
`block`.

```math
y_t = \eta_t + \sum_{j} \sum_{l} \beta_{j,l} x_{j,t-l},
```

where ``\eta_t`` is the output of `block`.
With an ARIMA block this is regression with ARIMA errors, the same model as
R's `arima(xreg = )`.
The model's input is the covariate matrix, and the inverse removes the
covariate effect before the inverse of `block`, so [`innovations`](@ref)
and [`loglik`](@ref) work when they work for `block`.
The parameters are those of `block` and `β`, and the history is a tuple of
the history of `block` and that of the covariates.

Three differences from R's `arima(xreg = )`:

  - [`loglik`](@ref) is conditional on the history, zeros by default, not
    R's exact likelihood from the Kalman filter, so values and estimates
    differ slightly in short series.
  - R adds an intercept when `d = 0`; here a constant is a covariate of
    ones.
  - The history of `block` is that of the errors ``\eta``, not of ``y``:
    to condition on observed values before the first step, subtract the
    covariate effect from them first.

# Arguments
- `block`: the block for the errors.
- `covariates`: a [`Covariates`](@ref) block.

# Examples

```jldoctest
using ComposableTimeSeries: regress, Covariates, AR, simulate
m = regress(AR(1), Covariates(1))
simulate(m, (φ = [0.5], σ = 1.0, β = fill(2.0, 1, 1)), [1.0, 0.0];
    input = [1.0 1.0])

# output

2-element Vector{Float64}:
 3.0
 2.5
```

## `replicate`

    replicate(block, n)

`n` series of `block` with shared parameters, run as the rows of one call.

Draws, inputs, outputs and history are matrices with one row per series.
A block with a vector state, such as [`LocalTrend`](@ref), already uses the
rows of its draws, so it cannot be replicated.

# Arguments
- `block`: the block each series follows.
- `n`: the number of series.

# Examples

```jldoctest
using ComposableTimeSeries: replicate, AR, simulate
simulate(replicate(AR(1), 2), (φ = [0.5], σ = 1.0), [1.0 0.0; 2.0 0.0])

# output

2×2 Matrix{Float64}:
 1.0  0.5
 2.0  1.0
```

## `simulate`

    simulate(block, θ, ε; input = nothing, history = nothing,
        operators = build(block, θ))

The output of `block` with parameter values `θ`.

The block adds its noise, the standard draws `ε` times its scale, to
`input` and passes the sum through its forward operator.

# Arguments
- `block`: the block.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).
- `ε`: the standard draws, a vector with one per step, or `nothing`.
  A block without noise takes `nothing` and needs `input`.

# Keyword Arguments
- `input`: a series added to the noise before the forward operator, or
  `nothing`.
- `history`: the [`nstate`](@ref) values before the first step, oldest
  first; zeros of the series' type when `nothing`.
- `operators`: the operators to run, by default [`build`](@ref) of
  `block` and `θ`.
  To run on a device, pass them moved there with
  `Adapt.adapt(ArrayType, build(block, θ))`, as for any
  ComposableRecurrences operator.

# Examples

```jldoctest
using ComposableTimeSeries: AR, simulate
simulate(AR(1), (φ = [0.5], σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 0.5
 0.25
```

## `statespace`

    statespace(block, θ)

The linear Gaussian state-space form of `block` for parameter values `θ`,
as a named tuple of four arrays:

  - `T`, the ``m \times m`` transition;
  - `R`, the ``m \times r`` noise loading;
  - `Q`, the ``r \times r`` noise covariance;
  - `Z`, the length-``m`` observation vector,

for ``m`` states and ``r`` noise terms, with

```math
\alpha_t = T \alpha_{t-1} + R \eta_t, \quad
\eta_t \sim \mathrm{N}(0, Q), \quad
y_t = Z^\top \alpha_t.
```

The output at ``t`` already includes that step's noise.
A filter that updates the state before the noise enters, as in the
Durbin–Koopman form that StateSpaceModels.jl uses, starts from
``T \alpha_0`` with covariance ``T P_0 T^\top + R Q R^\top``.
There is no observation variance `H`: an irregular term is a state with no
memory, as [`WhiteNoise`](@ref) gives.

# Arguments
- `block`: a block with a linear Gaussian state-space form.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: LocalTrend, statespace
statespace(LocalTrend(), (σ_level = 0.2, σ_slope = 0.1)).T

# output

2×2 Matrix{Float64}:
 1.0  1.0
 0.0  1.0
```

_normal_noise(θ) = Normal(0, θ.σ)

@doc raw"""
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
"""
function ARIMA(p::Integer, d::Integer, q::Integer)
    blocks = (MA(q), AR(p; noise = false), Difference(d))
    return Chain(blocks, _normal_noise)
end

@doc raw"""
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
"""
function SARIMA(
        (p, d, q)::NTuple{3, Integer}, (P, D, Q)::NTuple{3, Integer},
        s::Integer
    )
    blocks = (
        MA(q), SeasonalMA(Q, s; noise = false), AR(p; noise = false),
        SeasonalAR(P, s; noise = false), Difference(d),
        Difference(D; period = s),
    )
    return Chain(blocks, _normal_noise)
end

@doc raw"""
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
"""
function ARIMAX(
        p::Integer, d::Integer, q::Integer, k::Integer; lags::Integer = 0
    )
    return regress(ARIMA(p, d, q), Covariates(k; lags))
end

@doc raw"""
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
"""
LocalLevelModel() = add(level = RandomWalk(), irregular = WhiteNoise())

@doc raw"""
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
"""
function LocalLinearTrendModel(; damped::Bool = false)
    return add(trend = LocalTrend(; damped), irregular = WhiteNoise())
end

@doc raw"""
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
"""
function BasicStructuralModel(s::Integer; seasonal = DummySeasonal(s))
    return add(
        trend = LocalTrend(), season = seasonal, irregular = WhiteNoise()
    )
end

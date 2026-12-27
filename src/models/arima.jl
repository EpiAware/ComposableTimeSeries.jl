@doc raw"""
    ARIMA(p, d, q; mean = false, stationary = false, invertible = false)

An ARIMA model: a moving average of order `q`, then an autoregression of
order `p`, then `d` cumulative sums.

```math
\phi(B) (1 - B)^d y_t = \theta(B) \sigma \epsilon_t,
```

where ``\phi(B) = 1 - \sum_l \phi_l B^l`` and
``\theta(B) = 1 + \sum_l \theta_l B^l``.
This is `chain(MA(q), AR(p; noise = false), Differencing(d))`.

The model is centred on zero, so a series around another level needs
`mean = true`, which adds a parameter `μ`, the mean of the differenced series:

```math
\phi(B) \left((1 - B)^d y_t - \mu\right) = \theta(B) \sigma \epsilon_t.
```

With `d = 0`, `μ` is the level of the series, and with `d = 1` it is the mean
change at each step, a drift.
This is [`Mean`](@ref) before the differencing, so a history for the
autoregression is of values less `μ`.
The first differences start from zero unless a history gives the values before
the series, so with `d > 0` pass one or start the series at zero.

Parameters: `θ` (length `q`), `σ` positive and `φ` (length `p`), and `μ` with
`mean`.

# Arguments
- `p`: the order of the autoregression.
- `d`: the order of differencing.
- `q`: the order of the moving average.

# Keyword Arguments
- `mean`: whether to fit a mean `μ`.
- `stationary`: whether to keep the autoregression in its stationary region,
  as for [`AR`](@ref).
- `invertible`: whether to keep the moving average in its invertible region,
  as for [`MA`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: ARIMA, simulate
using Distributions: logpdf
θ = (θ = [0.3], σ = 1.0, φ = [0.5])
y = simulate(ARIMA(1, 1, 1), θ, [1.0, 0.0, 0.0])
logpdf(ARIMA(1, 1, 1)(θ), y) ≈ -1 / 2 - 3 * log(2π) / 2

# output

true
```

A series around 100:

```jldoctest
using ComposableTimeSeries: ARIMA, simulate
model = ARIMA(1, 0, 0; mean = true)
simulate(model, (σ = 1.0, φ = [0.5], μ = 100.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 101.0
 100.5
 100.25
```
"""
function ARIMA(
        p::Integer, d::Integer, q::Integer;
        mean::Bool = false, stationary::Bool = false, invertible::Bool = false
    )
    return chain(
        MA(q; invertible), AR(p; noise = false, stationary), _means(mean)...,
        Differencing(d)
    )
end
_means(mean) = mean ? (Mean(),) : ()

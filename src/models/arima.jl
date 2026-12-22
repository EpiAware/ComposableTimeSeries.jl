@doc raw"""
    ARIMA(p, d, q; stationary = false, invertible = false)

An ARIMA model: a moving average of order `q`, then an autoregression of
order `p`, then `d` cumulative sums.

```math
\phi(B) (1 - B)^d y_t = \theta(B) \sigma \epsilon_t,
```

where ``\phi(B) = 1 - \sum_l \phi_l B^l`` and
``\theta(B) = 1 + \sum_l \theta_l B^l``.
This is `chain(MA(q), AR(p; noise = false), Differencing(d))`.

Parameters: `θ` (length `q`), `σ` positive and `φ` (length `p`).

# Arguments
- `p`: the order of the autoregression.
- `d`: the order of differencing.
- `q`: the order of the moving average.

# Keyword Arguments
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
"""
function ARIMA(
        p::Integer, d::Integer, q::Integer;
        stationary::Bool = false, invertible::Bool = false
    )
    return chain(
        MA(q; invertible), AR(p; noise = false, stationary), Differencing(d)
    )
end

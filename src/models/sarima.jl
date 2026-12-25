@doc raw"""
    SARIMA((p, d, q), (P, D, Q), s; mean = false, stationary = false,
        invertible = false)

A seasonal ARIMA model with period `s`:

```math
\phi(B) \Phi(B^s) (1 - B)^d (1 - B^s)^D y_t =
    \theta(B) \Theta(B^s) \sigma \epsilon_t.
```

This is `chain(MA(q), SeasonalMA(Q, s; noise = false),
AR(p; noise = false), SeasonalAR(P, s; noise = false), Differencing(d),
Differencing(D; period = s))`.

With `mean = true` a [`Mean`](@ref) comes before the differencing, as for
[`ARIMA`](@ref), so `μ` is the mean of the differenced series.

Parameters: `θ`, `σ`, `Θ`, `φ` and `Φ`, and `μ` with `mean`.

# Arguments
- `(p, d, q)`: the non-seasonal orders.
- `(P, D, Q)`: the seasonal orders.
- `s`: the period.

# Keyword Arguments
- `mean`: whether to fit a mean `μ`.
- `stationary`: whether to keep both autoregressions in their
  stationary regions, as for [`AR`](@ref).
- `invertible`: whether to keep both moving averages in their
  invertible regions, as for [`MA`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: SARIMA, parameter_space
keys(parameter_space(SARIMA((1, 0, 1), (1, 1, 0), 12)))

# output

(:θ, :σ, :Θ, :φ, :Φ)
```
"""
function SARIMA(
        (p, d, q)::NTuple{3, Integer}, (P, D, Q)::NTuple{3, Integer},
        s::Integer; mean::Bool = false, stationary::Bool = false,
        invertible::Bool = false
    )
    return chain(
        MA(q; invertible), SeasonalMA(Q, s; noise = false, invertible),
        AR(p; noise = false, stationary),
        SeasonalAR(P, s; noise = false, stationary), _means(mean)...,
        Differencing(d), Differencing(D; period = s)
    )
end

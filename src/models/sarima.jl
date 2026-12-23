@doc raw"""
    SARIMA((p, d, q), (P, D, Q), s; stationary = false, invertible = false)

A seasonal ARIMA model with period `s`:

```math
\phi(B) \Phi(B^s) (1 - B)^d (1 - B^s)^D y_t =
    \theta(B) \Theta(B^s) \sigma \epsilon_t.
```

This is `chain(MA(q), MA(Q; period = s, noise = false),
AR(p; noise = false), AR(P; period = s, noise = false), Differencing(d),
Differencing(D; period = s))`.

Parameters: `θ`, `σ`, `Θ`, `φ` and `Φ`.

# Arguments
- `(p, d, q)`: the non-seasonal orders.
- `(P, D, Q)`: the seasonal orders.
- `s`: the period, above 1.

# Keyword Arguments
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
        s::Integer; stationary::Bool = false, invertible::Bool = false
    )
    s = _seasonal_period(s)
    return chain(
        MA(q; invertible), MA(Q; period = s, noise = false, invertible),
        AR(p; noise = false, stationary),
        AR(P; period = s, noise = false, stationary),
        Differencing(d), Differencing(D; period = s)
    )
end

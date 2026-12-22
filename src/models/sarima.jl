@doc raw"""
    SARIMA((p, d, q), (P, D, Q), s)

A seasonal ARIMA model with period `s`:

```math
\phi(B) \Phi(B^s) (1 - B)^d (1 - B^s)^D y_t =
    \theta(B) \Theta(B^s) \sigma \epsilon_t.
```

This is `chain(MA(q), SeasonalMA(Q, s; noise = false),
AR(p; noise = false), SeasonalAR(P, s; noise = false), Differencing(d),
Differencing(D; period = s))`, with `Normal(0, σ)` as the default noise model
for its distribution.

Parameters: `θ`, `σ`, `Θ`, `φ` and `Φ`.

# Arguments
- `(p, d, q)`: the non-seasonal orders.
- `(P, D, Q)`: the seasonal orders.
- `s`: the period.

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
        s::Integer
    )
    blocks = (
        MA(q), SeasonalMA(Q, s; noise = false), AR(p; noise = false),
        SeasonalAR(P, s; noise = false), Differencing(d),
        Differencing(D; period = s),
    )
    return Chain(blocks, _normal_noise)
end

@doc raw"""
    VSARIMA(m, (p, d, q), (P, D, Q), s)

A seasonal vector ARIMA model over `m` series with period `s`:

```math
\phi(B) \Phi(B^s) (1 - B)^d (1 - B^s)^D y_t =
    \theta(B) \Theta(B^s) (\sigma \odot \epsilon_t),
```

where each lag polynomial has ``m \times m`` couplings as coefficients and
each series is differenced on its own.

This is `chain(VMA(m, q), SeasonalVMA(m, Q, s; noise = false),
VAR(m, p; noise = false), SeasonalVAR(m, P, s; noise = false),
Differencing(d), Differencing(D; period = s))`, with independent normal noise as
the default noise model for its distribution.

Parameters: `θ`, `σ`, `Θ`, `φ` and `Φ`, as for [`SARIMA`](@ref) but with an
`m × m` coupling per lag and one scale per series.

# Arguments
- `m`: the number of series.
- `(p, d, q)`: the non-seasonal orders.
- `(P, D, Q)`: the seasonal orders.
- `s`: the period.

# Examples

```jldoctest
using ComposableTimeSeries: VSARIMA, parameter_space
keys(parameter_space(VSARIMA(2, (1, 0, 1), (1, 1, 0), 12)))

# output

(:θ, :σ, :Θ, :φ, :Φ)
```
"""
function VSARIMA(
        m::Integer, (p, d, q)::NTuple{3, Integer},
        (P, D, Q)::NTuple{3, Integer}, s::Integer
    )
    return chain(
        VMA(m, q), SeasonalVMA(m, Q, s; noise = false),
        VAR(m, p; noise = false), SeasonalVAR(m, P, s; noise = false),
        Differencing(d), Differencing(D; period = s)
    )
end

@doc raw"""
    VARIMA(m, p, d, q)

A vector ARIMA model over `m` series:

```math
\phi(B) (1 - B)^d y_t = \theta(B) (\sigma \odot \epsilon_t).
```

This is `chain(VMA(m, q), VAR(m, p; noise = false), Differencing(d))`, with
independent normal noise as the default noise model for its distribution.

Parameters: `θ`, `σ` and `φ`, as for [`VSARIMA`](@ref).

# Arguments
- `m`: the number of series.
- `p`, `d`, `q`: the orders.

# Examples

```jldoctest
using ComposableTimeSeries: VARIMA, parameter_space
keys(parameter_space(VARIMA(2, 1, 1, 1)))

# output

(:θ, :σ, :φ)
```
"""
function VARIMA(m::Integer, p::Integer, d::Integer, q::Integer)
    return chain(VMA(m, q), VAR(m, p; noise = false), Differencing(d))
end

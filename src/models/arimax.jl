@doc raw"""
    ARIMAX(p, d, q, k; max_lag = 0)

Regression on `k` covariates with ARIMA errors:

```math
y_t = \eta_t + \sum_{j=1}^{k} \sum_{l=0}^{L} \beta_{j,l} x_{j,t-l},
```

where ``\eta_t`` follows `ARIMA(p, d, q)` and ``L`` is `max_lag`.
This is `regress(ARIMA(p, d, q), Covariates(k; max_lag))`, with `Normal(0, σ)`
as the default noise model for its distribution.
The input is the `k × T` covariate matrix.

Parameters: `θ`, `σ`, `φ` and `β`.

# Arguments
- `p`, `d`, `q`: the ARIMA orders of the errors.
- `k`: the number of covariates.

# Keyword Arguments
- `max_lag`: the number of lags of each covariate beyond lag 0.

# Examples

```jldoctest
using ComposableTimeSeries: ARIMAX, parameter_space
keys(parameter_space(ARIMAX(1, 0, 1, 2; max_lag = 1)))

# output

(:θ, :σ, :φ, :β)
```
"""
function ARIMAX(
        p::Integer, d::Integer, q::Integer, k::Integer; max_lag::Integer = 0
    )
    return regress(ARIMA(p, d, q), Covariates(k; max_lag))
end

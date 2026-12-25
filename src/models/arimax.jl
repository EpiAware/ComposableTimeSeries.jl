@doc raw"""
    ARIMAX(p, d, q, k; max_lag = 0, mean = false, stationary = false,
        invertible = false)

Regression on `k` covariates with ARIMA errors:

```math
y_t = \eta_t + \sum_{j=1}^{k} \sum_{l=0}^{L} \beta_{j,l} x_{j,t-l},
```

where ``\eta_t`` follows `ARIMA(p, d, q)` and ``L`` is `max_lag`.
This is `regress(ARIMA(p, d, q), Covariates(k; max_lag))`.
The input is the `k × T` covariate matrix.

Parameters: `θ`, `σ`, `φ` and `β`, and `μ` with `mean`.

# Arguments
- `p`, `d`, `q`: the ARIMA orders of the errors.
- `k`: the number of covariates.

# Keyword Arguments
- `max_lag`: the number of lags of each covariate beyond lag 0.
- `mean`, `stationary`, `invertible`: as for [`ARIMA`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: ARIMAX, parameter_space
keys(parameter_space(ARIMAX(1, 0, 1, 2; max_lag = 1)))

# output

(:θ, :σ, :φ, :β)
```
"""
function ARIMAX(
        p::Integer, d::Integer, q::Integer, k::Integer; max_lag::Integer = 0,
        mean::Bool = false, stationary::Bool = false, invertible::Bool = false
    )
    return regress(
        ARIMA(p, d, q; mean, stationary, invertible), Covariates(k; max_lag)
    )
end

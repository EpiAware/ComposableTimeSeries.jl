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

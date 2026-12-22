@doc raw"""
    DynamicFactorModel(m, k; p = 1)

A dynamic factor model: `k` latent factors that follow a VAR of order `p`,
loaded onto `m` series, each with noise of its own:

```math
y_t = \Lambda f_t + \sigma \odot \epsilon_t, \qquad
f_t = \sum_{l=1}^{p} \phi_l f_{t-l} + \sigma^f \odot \eta_t.
```

This is `add(factors = loadings(VAR(k, p), k, m), irregular = VAR(m, 0))`.
Its parameters are `factors`, with `φ`, `σ` and `Λ`, and `irregular`, with
an empty `φ` and `σ`.
Draws are named tuples of a `k`-row matrix for the factors and an `m`-row
matrix for the irregular terms.
The model has more noise terms than series, so its likelihood needs a
filter: with GeneralisedFilters.jl loaded,
`logpdf(model(θ; filter = KalmanFilter(), cov), y)` gives it.
The scales of `Λ` and of the factors' noise are not separately identified;
fix the factors' `σ`, such as to ones, when fitting.

# Arguments
- `m`: the number of series.
- `k`: the number of factors.

# Keyword Arguments
- `p`: the order of the factors' VAR.

# Examples

```jldoctest
using ComposableTimeSeries: DynamicFactorModel, parameter_space
keys(parameter_space(DynamicFactorModel(5, 2)))

# output

(:factors, :irregular)
```
"""
function DynamicFactorModel(m::Integer, k::Integer; p::Integer = 1)
    return add(
        factors = loadings(VAR(k, p), k, m), irregular = VAR(m, 0)
    )
end

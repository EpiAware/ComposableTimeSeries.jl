@doc raw"""
    StochasticVolatility(p = 1)

A stochastic volatility model (Kim, Shephard and Chib 1998), whose log
variance follows an autoregression:

```math
y_t = \tau e^{h_t / 2} \epsilon_t, \qquad
h_t = \sum_{l=1}^{p} \phi_l h_{t-l} + \sigma \eta_t,
```

with ``\epsilon_t`` and ``\eta_t`` standard normal.
It is `observe(link(AR(p), exp), obs)`, with `obs` the normal distribution
of ``y_t`` given the variance ``e^{h_t}``, so `logpdf` of the model bound
to latent draws, `model(θ; latent = η)`, scores the series given ``h``.

Parameters: those of [`AR`](@ref), `φ` and `σ`, and the scale `τ`,
positive.

# Examples

```jldoctest
using ComposableTimeSeries: StochasticVolatility, parameter_space
keys(parameter_space(StochasticVolatility()))

# output

(:φ, :σ, :τ)
```
"""
function StochasticVolatility(p::Integer = 1)
    return observe(
        link(AR(p), exp), _volatility_observation;
        parameter_space = (; τ = asℝ₊)
    )
end

_volatility_observation(v, θ) = Normal(0, θ.τ * sqrt(v))

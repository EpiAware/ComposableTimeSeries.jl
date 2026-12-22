@doc raw"""
    GARCH(p, q)

A generalised autoregressive conditional heteroscedasticity model
(Bollerslev 1986), whose variance follows the past squared residuals and
its own past values:

```math
\sigma^2_t = \omega + \sum_{i=1}^{p} \alpha_i \epsilon^2_{t-i}
    + \sum_{j=1}^{q} \beta_j \sigma^2_{t-j}.
```

As in the Python package `arch`, `p` counts the lags of the squared
residuals and `q` those of the variance.
The block takes the residuals ``\epsilon_t`` as its input and gives the
variance ``\sigma^2_t``: a `Convolution` of the past squared residuals,
then a `Recurrence` on the variance.
[`observe`](@ref) adds the distribution of the residuals, such as
`observe(GARCH(1, 1), (v, θ) -> Normal(0, sqrt(v)))`; its `logpdf` scores
the residuals at the variance they give, and `simulate` and `rand` draw
each residual through the quantile of the observation at a uniform draw,
feeding it into the next variance.

Parameters: `ω`, a vector `α` of length `p` and a vector `β` of length
`q`, all positive.
The usual extra limit for a stationary variance, ``\sum \alpha + \sum
\beta < 1``, is not imposed.
The history is a named tuple `(; input, output)` of the last `p` residuals
and the last `q` variances; zeros by default, so the likelihood is
conditional on these.
The order `p` is at least 1 and `q` at least 0.

# Examples

```jldoctest
using ComposableTimeSeries: GARCH, simulate
θ = (ω = 1.0, α = [0.5], β = [0.25])
simulate(GARCH(1, 1), θ, nothing; input = [2.0, 0.0, 1.0])

# output

3-element Vector{Float64}:
 1.0
 3.25
 1.8125
```
"""
struct GARCH <: _FeedbackBlock
    p::Int
    q::Int
    function GARCH(p::Integer, q::Integer)
        return new(_check_feedback_order(p, q)...)
    end
end

function parameter_space(b::GARCH)
    return (ω = asℝ₊, α = as(Vector, asℝ₊, b.p), β = as(Vector, asℝ₊, b.q))
end

_feed(::GARCH) = abs2
_unfeed(::GARCH) = identity

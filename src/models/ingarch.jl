@doc raw"""
    INGARCH(p, q; loglinear = false)

An integer-valued GARCH model of counts (Ferland, Latour and Oraichi 2006),
whose mean follows the past counts and its own past values:

```math
\lambda_t = \omega + \sum_{i=1}^{p} \alpha_i y_{t-i}
    + \sum_{j=1}^{q} \beta_j \lambda_{t-j}.
```

With `loglinear = true` it is the log-linear form (Fokianos and Tjøstheim
2011), on the log of the mean and the log of one plus the counts:

```math
\nu_t = \omega + \sum_{i=1}^{p} \alpha_i \log(1 + y_{t-i})
    + \sum_{j=1}^{q} \beta_j \nu_{t-j}, \qquad \lambda_t = e^{\nu_t}.
```

The block takes the observed counts as its input and gives the mean
``\lambda_t``: a `Convolution` of the past counts, then a `Recurrence` on
the mean.
The mean is differentiable in the parameters.
[`observe`](@ref) adds the distribution of the counts, such as
`observe(INGARCH(1, 1), (λ, θ) -> Poisson(λ))`; its `logpdf` scores the
counts at the mean they give, and `simulate` and `rand` draw each count
through the quantile of the observation at a uniform draw, feeding it into
the next mean.
The draws are not differentiable in the parameters, so simulation is for
forecasting.

Parameters: `ω`, a vector `α` of length `p` and a vector `β` of length
`q`, all positive, or all on the real line with `loglinear = true`.
The usual extra limit for a stationary mean, ``\sum \alpha + \sum \beta <
1``, is not imposed.
The history is a named tuple `(; input, output)` of the last `p` counts
and the last `q` values of the recurrence, ``\lambda`` or ``\nu``; zeros
by default, so the likelihood is conditional on these.
The order `p` is at least 1 and `q` at least 0.

# Examples

```jldoctest
using ComposableTimeSeries: INGARCH, simulate
θ = (ω = 1.0, α = [0.5], β = [0.25])
simulate(INGARCH(1, 1), θ, nothing; input = [2.0, 0.0, 4.0])

# output

3-element Vector{Float64}:
 1.0
 2.25
 1.5625
```
"""
struct INGARCH{L} <: _FeedbackBlock
    p::Int
    q::Int
end
function INGARCH(p::Integer, q::Integer; loglinear::Bool = false)
    return INGARCH{loglinear}(_check_feedback_order(p, q)...)
end

function parameter_space(b::INGARCH{false})
    return (ω = asℝ₊, α = as(Vector, asℝ₊, b.p), β = as(Vector, asℝ₊, b.q))
end
function parameter_space(b::INGARCH{true})
    return (ω = asℝ, α = as(Vector, asℝ, b.p), β = as(Vector, asℝ, b.q))
end

_feed(::INGARCH{false}) = identity
_feed(::INGARCH{true}) = log1p
_unfeed(::INGARCH{false}) = identity
_unfeed(::INGARCH{true}) = exp

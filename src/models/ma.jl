@doc raw"""
    MA(q; noise = true, invertible = false)

A moving average of order `q`:

```math
y_t = u_t + \sum_{l=1}^{q} \theta_l u_{t-l},
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `θ`, a vector of length `q` on the real line, and, with noise,
`σ` positive.
With `invertible = true`, `θ` is mapped from unconstrained values through
partial autocorrelations, as for a stationary [`AR`](@ref) with the sign
flipped, so every value gives an invertible moving average; by default `θ`
is unbounded.
With DistributionsInference.jl, a prior on `θ` is then one on each of these,
as for a stationary autoregression.
For coefficients that change over time, pass `θ` as a matrix with `q` rows
and a column for each step.
The history is the last `q` values of ``u``, so standard draws from before
the first step are multiplied by `σ` first.
The order `q` is at least 0; with `q = 0` the input passes through.

# Examples

```jldoctest
using ComposableTimeSeries: MA, simulate
simulate(MA(1), (θ = [0.5], σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 0.5
 0.0
```
"""
struct MA{N, I} <: AbstractBlock
    q::Int
end
function MA(q::Integer; noise::Bool = true, invertible::Bool = false)
    return MA{noise, invertible}(_order(q))
end

parameter_space(b::MA{false}) = (; θ = _coefficients(b))
parameter_space(b::MA{true}) = (; θ = _coefficients(b), σ = asℝ₊)
_coefficients(b::MA{<:Any, false}) = as(Vector, asℝ, b.q)
_coefficients(b::MA{<:Any, true}) = _PartialAutocorrelations(b.q, -1)
nhistory(b::MA) = b.q
nnoise(::MA{true}) = 1
noise_scale(::MA{true}, θ) = θ.σ

build(b::MA, θ) =
    _moving_average(_check_coefficients(_given(θ, Val(:θ), 0), b.q, "θ"))

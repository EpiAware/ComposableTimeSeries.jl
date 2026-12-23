@doc raw"""
    MA(q; period = 1, noise = true, invertible = false)

A moving average of order `q`, on every `s`-th lag for a `period` of `s`:

```math
y_t = u_t + \sum_{l=1}^{q} \theta_l u_{t-ls},
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `θ`, a vector of length `q` on the real line, and, with noise,
`σ` positive.
With a period above one, `θ` is named `Θ`, as for [`AR`](@ref).
With `invertible = true`, `θ` is mapped from unconstrained values through
partial autocorrelations, as for a stationary [`AR`](@ref) with the sign
flipped, so every value gives an invertible moving average; by default `θ`
is unbounded.
With DistributionsInference.jl, a prior on `θ` is then one on each of these,
as for a stationary autoregression.
For coefficients that change over time, pass `θ` as a matrix with `q` rows
and a column for each step; this needs a period of one.
The history is the last `q s` values of ``u``, so standard draws from before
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
struct MA{N, I, P} <: AbstractBlock
    q::Int
    period::Int
end
function MA(
        q::Integer; period::Integer = 1, noise::Bool = true,
        invertible::Bool = false
    )
    return MA{noise, invertible, period > 1}(_order(q), _period(period))
end

parameter_space(b::MA{false}) = _named(b, _coefficients(b))
function parameter_space(b::MA{true})
    return merge(_named(b, _coefficients(b)), (; σ = asℝ₊))
end
_named(::MA{<:Any, <:Any, false}, c) = (; θ = c)
_named(::MA{<:Any, <:Any, true}, c) = (; Θ = c)
_coefficients(b::MA{<:Any, false}) = as(Vector, asℝ, b.q)
_coefficients(b::MA{<:Any, true}) = _PartialAutocorrelations(b.q, -1)
nhistory(b::MA) = b.q * b.period
nnoise(::MA{true}) = 1
noise_scale(::MA{true}, θ) = θ.σ

function build(b::MA{<:Any, <:Any, false}, θ)
    return _moving_average(_check_coefficients(θ.θ, b.q, "θ"))
end
function build(b::MA{<:Any, <:Any, true}, θ)
    return _moving_average(_check_length(θ.Θ, b.q, "Θ"), b.period)
end

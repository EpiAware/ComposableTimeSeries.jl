@doc raw"""
    AR(p; period = 1, noise = true, stationary = false)

An autoregression of order `p`, on every `s`-th lag for a `period` of `s`:

```math
y_t = \sum_{l=1}^{p} \phi_l y_{t-ls} + u_t,
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `φ`, a vector of length `p` on the real line, and, with noise,
`σ` positive.
With a period above one, `φ` is named `Φ`, so that a seasonal autoregression can
follow a plain one in a [`chain`](@ref).
With `stationary = true`, `φ` is mapped from unconstrained values through
partial autocorrelations (Monahan 1984), so every value gives a stationary
autoregression; the conditional likelihood does not need this, so the
default leaves `φ` unbounded.
With DistributionsInference.jl, a prior on `φ` is then one on each partial
autocorrelation, in ``(-1, 1)``; the ``k``th is the last coefficient of the
autoregression of order ``k``.
Values of `φ` outside that region give an explosive path without an error.
For coefficients that change over time, pass `φ` as a matrix with `p` rows
and a column for each step; this needs a period of one.
The history is the last `p s` outputs.
The order `p` is at least 0; with `p = 0` the input passes through.

# Examples

```jldoctest
using ComposableTimeSeries: AR, parameter_space
keys(parameter_space(AR(2)))

# output

(:φ, :σ)
```

A seasonal autoregression with a period of two steps:

```jldoctest
using ComposableTimeSeries: AR, simulate
simulate(AR(1; period = 2), (Φ = [0.5], σ = 1.0), [1.0, 1.0, 0.0, 0.0])

# output

4-element Vector{Float64}:
 1.0
 1.0
 0.5
 0.5
```
"""
struct AR{N, S, P} <: AbstractBlock
    p::Int
    period::Int
end
function AR(
        p::Integer; period::Integer = 1, noise::Bool = true,
        stationary::Bool = false
    )
    return AR{noise, stationary, period > 1}(_order(p), _period(period))
end

parameter_space(b::AR{false}) = _named(b, _coefficients(b))
function parameter_space(b::AR{true})
    return merge(_named(b, _coefficients(b)), (; σ = asℝ₊))
end
_named(::AR{<:Any, <:Any, false}, c) = (; φ = c)
_named(::AR{<:Any, <:Any, true}, c) = (; Φ = c)
_coefficients(b::AR{<:Any, false}) = as(Vector, asℝ, b.p)
_coefficients(b::AR{<:Any, true}) = _PartialAutocorrelations(b.p, 1)
nhistory(b::AR) = b.p * b.period
nnoise(::AR{true}) = 1
_can_be_stationary(::AR{true, <:Any, false}) = true
noise_scale(::AR{true}, θ) = θ.σ

function build(b::AR{<:Any, <:Any, false}, θ)
    return _autoregression(_check_coefficients(θ.φ, b.p, "φ"))
end
function build(b::AR{<:Any, <:Any, true}, θ)
    return _autoregression(_check_length(θ.Φ, b.p, "Φ"), b.period)
end

function statespace(b::AR{true, <:Any, false}, θ)
    p = b.p
    p >= 1 || throw(
        ArgumentError("AR(0) has no state: use WhiteNoise for its noise")
    )
    φ = _check_length(θ.φ, p, "φ")
    T = [_companion(i, j, φ[j]) for i in 1:p, j in 1:p]
    return _scalar_statespace(T, θ.σ)
end

_block_name(::AR{false}) = "AR without noise"
_block_name(::AR{true, <:Any, true}) = "AR with a period"

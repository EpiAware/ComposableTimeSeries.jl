@doc raw"""
    AR(p; noise = true, stationary = false)

An autoregression of order `p`:

```math
y_t = \sum_{l=1}^{p} \phi_l y_{t-l} + u_t,
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `φ`, a vector of length `p` on the real line, and, with noise,
`σ` positive.
With `stationary = true`, `φ` is mapped from unconstrained values through
partial autocorrelations (Monahan 1984), so every value gives a stationary
autoregression; the conditional likelihood does not need this, so the
default leaves `φ` unbounded.
With DistributionsInference.jl, a prior on `φ` is then one on each partial
autocorrelation, in ``(-1, 1)``; the ``k``th is the last coefficient of the
autoregression of order ``k``.
Values of `φ` outside that region give an explosive path without an error.
For coefficients that change over time, pass `φ` as a matrix with `p` rows
and a column for each step.
The history is the last `p` outputs.
The order `p` is at least 0; with `p = 0` the input passes through.

# Examples

```jldoctest
using ComposableTimeSeries: AR, parameter_space
keys(parameter_space(AR(2)))

# output

(:φ, :σ)
```
"""
struct AR{N, S} <: AbstractBlock
    p::Int
end
function AR(p::Integer; noise::Bool = true, stationary::Bool = false)
    return AR{noise, stationary}(_order(p))
end

parameter_space(b::AR{false}) = (; φ = _coefficients(b))
parameter_space(b::AR{true}) = (; φ = _coefficients(b), σ = asℝ₊)
_coefficients(b::AR{<:Any, false}) = as(Vector, asℝ, b.p)
_coefficients(b::AR{<:Any, true}) = _PartialAutocorrelations(b.p, 1)
nhistory(b::AR) = b.p
nnoise(::AR{true}) = 1
_can_be_stationary(::AR{true}) = true
noise_scale(::AR{true}, θ) = θ.σ

build(b::AR, θ) =
    _autoregression(_check_coefficients(_given(θ, Val(:φ), 0), b.p, "φ"))

function statespace(b::AR{true}, θ)
    p = b.p
    p >= 1 || throw(
        ArgumentError("AR(0) has no state: use WhiteNoise for its noise")
    )
    φ = _check_length(θ.φ, p, "φ")
    T = [_companion(i, j, φ[j]) for i in 1:p, j in 1:p]
    return _scalar_statespace(T, θ.σ)
end

_block_name(::AR{false}) = "AR without noise"

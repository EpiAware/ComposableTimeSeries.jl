@doc raw"""
    AR(p; noise = true)

An autoregression of order `p`:

```math
y_t = \sum_{l=1}^{p} \phi_l y_{t-l} + u_t,
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `φ`, a vector of length `p` on the real line, and, with noise,
`σ` positive.
The history is the last `p` outputs.
The order `p` is at least 0; with `p = 0` the input passes through.

# Examples

```jldoctest
using ComposableTimeSeries: AR, parameters
keys(parameters(AR(2)))

# output

(:φ, :σ)
```
"""
struct AR{N} <: AbstractBlock
    p::Int
end
AR(p::Integer; noise::Bool = true) = AR{noise}(_order(p))

parameters(b::AR{false}) = (; φ = as(Vector, asℝ, b.p))
parameters(b::AR{true}) = (; φ = as(Vector, asℝ, b.p), σ = asℝ₊)
nstate(b::AR) = b.p
nnoise(::AR{true}) = 1
noise_scale(::AR{true}, θ) = θ.σ

build(b::AR, θ) = _autoregression(_check_length(θ.φ, b.p, "φ"))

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

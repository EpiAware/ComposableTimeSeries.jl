@doc raw"""
    SeasonalAR(P, s; noise = true, stationary = false)

A seasonal autoregression of order `P` and period `s`:

```math
y_t = \sum_{k=1}^{P} \Phi_k y_{t-ks} + u_t,
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `Φ`, a vector of length `P` on the real line, and, with noise,
`σ` positive.
`stationary = true` keeps `Φ` in the stationary region, as for [`AR`](@ref).
The history is the last `P s` outputs.
The order `P` is at least 0 and the period `s` at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalAR, simulate
simulate(SeasonalAR(1, 2), (Φ = [0.5], σ = 1.0), [1.0, 1.0, 0.0, 0.0])

# output

4-element Vector{Float64}:
 1.0
 1.0
 0.5
 0.5
```
"""
struct SeasonalAR{N, C} <: AbstractBlock
    P::Int
    s::Int
end
function SeasonalAR(
        P::Integer, s::Integer; noise::Bool = true, stationary::Bool = false
    )
    return SeasonalAR{noise, stationary}(_order(P), _period(s))
end

parameter_space(b::SeasonalAR{false}) = (; Φ = _coefficients(b))
parameter_space(b::SeasonalAR{true}) = (; Φ = _coefficients(b), σ = asℝ₊)
_coefficients(b::SeasonalAR{<:Any, false}) = as(Vector, asℝ, b.P)
_coefficients(b::SeasonalAR{<:Any, true}) = _PartialAutocorrelations(b.P, 1)
nhistory(b::SeasonalAR) = b.P * b.s
nnoise(::SeasonalAR{true}) = 1
noise_scale(::SeasonalAR{true}, θ) = θ.σ

function build(b::SeasonalAR, θ)
    return _autoregression(_check_length(_given(θ, Val(:Φ), 0), b.P, "Φ"), b.s)
end

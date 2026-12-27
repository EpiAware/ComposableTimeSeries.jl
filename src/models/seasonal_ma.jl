@doc raw"""
    SeasonalMA(Q, s; noise = true, invertible = false)

A seasonal moving average of order `Q` and period `s`:

```math
y_t = u_t + \sum_{k=1}^{Q} \Theta_k u_{t-ks},
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `Θ`, a vector of length `Q` on the real line, and, with noise,
`σ` positive.
`invertible = true` keeps `Θ` in the invertible region, as for [`MA`](@ref).
The history is the last `Q s` values of ``u``.
The order `Q` is at least 0 and the period `s` at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalMA, simulate
simulate(SeasonalMA(1, 2), (Θ = [0.5], σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 0.0
 0.5
```
"""
struct SeasonalMA{N, C} <: AbstractBlock
    Q::Int
    s::Int
end
function SeasonalMA(
        Q::Integer, s::Integer; noise::Bool = true, invertible::Bool = false
    )
    return SeasonalMA{noise, invertible}(_order(Q), _period(s))
end

parameter_space(b::SeasonalMA{false}) = (; Θ = _coefficients(b))
parameter_space(b::SeasonalMA{true}) = (; Θ = _coefficients(b), σ = asℝ₊)
_coefficients(b::SeasonalMA{<:Any, false}) = as(Vector, asℝ, b.Q)
_coefficients(b::SeasonalMA{<:Any, true}) = _PartialAutocorrelations(b.Q, -1)
nhistory(b::SeasonalMA) = b.Q * b.s
nnoise(::SeasonalMA{true}) = 1
noise_scale(::SeasonalMA{true}, θ) = θ.σ

function build(b::SeasonalMA, θ)
    return _moving_average(_check_length(_given(θ, Val(:Θ), 0), b.Q, "Θ"), b.s)
end

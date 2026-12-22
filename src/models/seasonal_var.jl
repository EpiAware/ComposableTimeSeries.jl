@doc raw"""
    SeasonalVAR(m, P, s; noise = true)

A seasonal vector autoregression of order `P` and period `s` over `m`
series:

```math
y_t = \sum_{k=1}^{P} \Phi_k y_{t-ks} + u_t,
```

where ``\Phi_k`` is the ``m \times m`` coupling at lag ``k s`` and ``u_t``
is the input plus, with `noise = true`, ``\sigma \odot \epsilon_t``.

Parameters: `Φ`, an `m × m × P` array on the real line, and, with noise,
`σ`, a positive vector with one scale per series.
The history is the last `P s` outputs, oldest first.
Matrices and noise are as for [`VAR`](@ref).

# Arguments
- `m`: the number of series.
- `P`: the order.
- `s`: the period.

# Keyword Arguments
- `noise`: whether the block adds its own noise.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalVAR, simulate
Φ = reshape([0.5 0.0; 0.0 0.5], 2, 2, 1)
ε = [1.0 0.0 0.0; 1.0 0.0 0.0]
simulate(SeasonalVAR(2, 1, 2), (; Φ, σ = [1.0, 1.0]), ε)

# output

2×3 Matrix{Float64}:
 1.0  0.0  0.5
 1.0  0.0  0.5
```
"""
struct SeasonalVAR{N} <: _VectorBlock{N}
    m::Int
    P::Int
    s::Int
end
function SeasonalVAR(m::Integer, P::Integer, s::Integer; noise::Bool = true)
    return SeasonalVAR{noise}(_series_count(m), _order(P), _period(s))
end

parameter_space(b::SeasonalVAR) = _with_scales(b, (; Φ = _couplings(b, b.P)))
nhistory(b::SeasonalVAR) = b.P * b.s

function build(b::SeasonalVAR, θ)
    Φ = _check_coupling(θ.Φ, b.m, b.P, "Φ")
    return _vector_autoregression(_spread_lags(Φ, b.s))
end

@doc raw"""
    SeasonalVMA(m, Q, s; noise = true)

A seasonal vector moving average of order `Q` and period `s` over `m`
series:

```math
y_t = u_t + \sum_{k=1}^{Q} \Theta_k u_{t-ks},
```

where ``\Theta_k`` is the ``m \times m`` coupling at lag ``k s`` and
``u_t`` is the input plus, with `noise = true`, ``\sigma \odot \epsilon_t``.

Parameters: `Θ`, an `m × m × Q` array on the real line, and, with noise,
`σ`, a positive vector with one scale per series.
The history is the last `Q s` values of ``u``, oldest first.
Matrices and noise are as for [`VAR`](@ref).

# Arguments
- `m`: the number of series.
- `Q`: the order.
- `s`: the period.

# Keyword Arguments
- `noise`: whether the block adds its own noise.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalVMA, simulate
Θ = reshape([0.5 0.0; 0.0 0.5], 2, 2, 1)
ε = [1.0 0.0 0.0; 1.0 0.0 0.0]
simulate(SeasonalVMA(2, 1, 2), (; Θ, σ = [1.0, 1.0]), ε)

# output

2×3 Matrix{Float64}:
 1.0  0.0  0.5
 1.0  0.0  0.5
```
"""
struct SeasonalVMA{N} <: _VectorBlock{N}
    m::Int
    Q::Int
    s::Int
end
function SeasonalVMA(m::Integer, Q::Integer, s::Integer; noise::Bool = true)
    return SeasonalVMA{noise}(_series_count(m), _order(Q), _period(s))
end

parameter_space(b::SeasonalVMA) = _with_scales(b, (; Θ = _couplings(b, b.Q)))
nhistory(b::SeasonalVMA) = b.Q * b.s

function build(b::SeasonalVMA, θ)
    Θ = _check_coupling(θ.Θ, b.m, b.Q, "Θ")
    return _vector_moving_average(_spread_lags(Θ, b.s))
end

@doc raw"""
    VMA(m, q; period = 1, noise = true)

A vector moving average of order `q` over `m` series, on
every `s`-th lag for a `period` of `s`:

```math
y_t = u_t + \sum_{l=1}^{q} \theta_l u_{t-ls},
```

where ``\theta_l`` is the ``m \times m`` coupling at lag ``l s`` and ``u_t``
is the input plus, with `noise = true`, ``\sigma \odot \epsilon_t``.

Parameters: `θ`, an `m × m × q` array on the real line with `θ[i, j, l]`
the effect of the input of series `j` at lag `l` on series `i`, and, with
noise, `σ`, a positive vector with one scale per series.
The history is the last `q s` values of ``u``, oldest first.
Matrices and noise are as for [`VAR`](@ref).

# Arguments
- `m`: the number of series.
- `q`: the order.

# Keyword Arguments
- `period`: the number of steps between lags. Above one, `θ` is named `Θ`, as
  for [`AR`](@ref).
- `noise`: whether the block adds its own noise.

# Examples

```jldoctest
using ComposableTimeSeries: VMA, simulate
θ = reshape([0.5 0.2; 0.0 0.5], 2, 2, 1)
simulate(VMA(2, 1), (; θ, σ = [1.0, 1.0]), [1.0 0.0; 1.0 0.0])

# output

2×2 Matrix{Float64}:
 1.0  0.7
 1.0  0.5
```
"""
struct VMA{N, P} <: _VectorBlock{N}
    m::Int
    q::Int
    period::Int
end
function VMA(
        m::Integer, q::Integer; period::Integer = 1, noise::Bool = true
    )
    return VMA{noise, period > 1}(
        _series_count(m), _order(q), _period(period)
    )
end

function parameter_space(b::VMA)
    return _with_scales(b, _named(b, _couplings(b, b.q)))
end
_named(::VMA{<:Any, false}, c) = (; θ = c)
_named(::VMA{<:Any, true}, c) = (; Θ = c)
nhistory(b::VMA) = b.q * b.period

function build(b::VMA{<:Any, false}, θ)
    return _vector_moving_average(_check_coupling(θ.θ, b.m, b.q, "θ"))
end
function build(b::VMA{<:Any, true}, θ)
    Θ = _check_coupling(θ.Θ, b.m, b.q, "Θ")
    return _vector_moving_average(_spread_lags(Θ, b.period))
end

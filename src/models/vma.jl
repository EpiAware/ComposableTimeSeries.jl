@doc raw"""
    VMA(m, q; noise = true)

A vector moving average of order `q` over `m` series:

```math
y_t = u_t + \sum_{l=1}^{q} \theta_l u_{t-l},
```

where ``\theta_l`` is the ``m \times m`` coupling at lag ``l`` and ``u_t``
is the input plus, with `noise = true`, ``\sigma \odot \epsilon_t``.

Parameters: `θ`, an `m × m × q` array on the real line with `θ[i, j, l]`
the effect of the input of series `j` at lag `l` on series `i`, and, with
noise, `σ`, a positive vector with one scale per series.
The history is the last `q` values of ``u``, oldest first.
Matrices and noise are as for [`VAR`](@ref).

# Arguments
- `m`: the number of series.
- `q`: the order.

# Keyword Arguments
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
struct VMA{N} <: _VectorBlock{N}
    m::Int
    q::Int
end
function VMA(m::Integer, q::Integer; noise::Bool = true)
    return VMA{noise}(_series_count(m), _order(q))
end

parameter_space(b::VMA) = _with_scales(b, (; θ = _couplings(b, b.q)))
nhistory(b::VMA) = b.q

function build(b::VMA, θ)
    return _vector_moving_average(_check_coupling(θ.θ, b.m, b.q, "θ"))
end

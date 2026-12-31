@doc raw"""
    VAR(m, p; noise = true)

A vector autoregression of order `p` over `m` series:

```math
y_t = \sum_{l=1}^{p} \phi_l y_{t-l} + u_t,
```

where ``y_t`` holds the `m` series at step ``t``, ``\phi_l`` is the
``m \times m`` coupling at lag ``l`` and ``u_t`` is the input plus, with
`noise = true`, ``\sigma \odot \epsilon_t``.

Draws, inputs, outputs and history are matrices with one row per series.
Parameters: `φ`, an `m × m × p` array on the real line with `φ[i, j, l]`
the effect of series `j` at lag `l` on series `i`, and, with noise, `σ`, a
positive vector with one scale per series.
The history is the last `p` outputs, oldest first.
The noise is normal and independent across series; [`correlate`](@ref) makes it
correlated, and `noise` takes another distribution over the series.

# Arguments
- `m`: the number of series.
- `p`: the order.

# Keyword Arguments
- `noise`: whether the block adds its own noise.

# Examples

```jldoctest
using ComposableTimeSeries: VAR, simulate
φ = reshape([0.5 0.2; 0.0 0.5], 2, 2, 1)
simulate(VAR(2, 1), (; φ, σ = [1.0, 1.0]), [1.0 0.0; 1.0 0.0])

# output

2×2 Matrix{Float64}:
 1.0  0.7
 1.0  0.5
```
"""
struct VAR{N} <: _VectorBlock{N}
    m::Int
    p::Int
end
function VAR(m::Integer, p::Integer; noise::Bool = true)
    return VAR{noise}(_series_count(m), _order(p))
end

parameter_space(b::VAR) = _with_scales(b, (; φ = _couplings(b, b.p)))
nhistory(b::VAR) = b.p

function build(b::VAR, θ)
    return _vector_autoregression(_couplings_of(b, θ, Val(:φ), b.p))
end

# The companion form: the state is the last `p` outputs, newest first, and
# the output is the first `m` states. With `p = 0` the state is the noise of
# the current step, as for `WhiteNoise`.
_can_be_stationary(::VAR{true}) = true
function statespace(b::VAR{true}, θ)
    m, k = b.m, max(b.p, 1)
    φ = _couplings_of(b, θ, Val(:φ), b.p)
    σ = _scale(b, θ, nothing)
    z = zero(eltype(φ))
    T = [_var_transition(φ, m, i, j, z) for i in 1:(m * k), j in 1:(m * k)]
    R = [i == j ? one(z) : z for i in 1:(m * k), j in 1:m]
    return (T = T, R = R, Q = Matrix(Diagonal(σ .^ 2)), Z = R)
end

# Block row 1 holds `φ_l` in block column `l`; the blocks below the diagonal
# shift each past output down by one lag.
function _var_transition(φ, m, i, j, z)
    bi, ri = divrem(i - 1, m)
    bj, rj = divrem(j - 1, m)
    bi == 0 && return bj < size(φ, 3) ? φ[ri + 1, rj + 1, bj + 1] : z
    return bi == bj + 1 && ri == rj ? one(z) : z
end

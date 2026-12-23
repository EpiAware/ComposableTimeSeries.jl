@doc raw"""
    VAR(m, p; period = 1, noise = true)

A vector autoregression of order `p` over `m` series, on
every `s`-th lag for a `period` of `s`:

```math
y_t = \sum_{l=1}^{p} \phi_l y_{t-ls} + u_t,
```

where ``y_t`` holds the `m` series at step ``t``, ``\phi_l`` is the
``m \times m`` coupling at lag ``l s`` and ``u_t`` is the input plus, with
`noise = true`, ``\sigma \odot \epsilon_t``.

Draws, inputs, outputs and history are matrices with one row per series.
Parameters: `φ`, an `m × m × p` array on the real line with `φ[i, j, l]`
the effect of series `j` at lag `l` on series `i`, and, with noise, `σ`, a
positive vector with one scale per series.
The history is the last `p s` outputs, oldest first.
The noise is normal and independent across series by default; pass
`noise = θ -> MvNormal(Σ)` for correlated noise.

# Arguments
- `m`: the number of series.
- `p`: the order.

# Keyword Arguments
- `period`: the number of steps between lags. Above one, `φ` is named `Φ`, as
  for [`AR`](@ref).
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
struct VAR{N, P} <: _VectorBlock{N}
    m::Int
    p::Int
    period::Int
end
function VAR(
        m::Integer, p::Integer; period::Integer = 1, noise::Bool = true
    )
    return VAR{noise, period > 1}(
        _series_count(m), _order(p), _period(period)
    )
end

function parameter_space(b::VAR)
    return _with_scales(b, _named(b, _couplings(b, b.p)))
end
_named(::VAR{<:Any, false}, c) = (; φ = c)
_named(::VAR{<:Any, true}, c) = (; Φ = c)
nhistory(b::VAR) = b.p * b.period

function build(b::VAR{<:Any, false}, θ)
    return _vector_autoregression(_check_coupling(θ.φ, b.m, b.p, "φ"))
end
function build(b::VAR{<:Any, true}, θ)
    Φ = _check_coupling(θ.Φ, b.m, b.p, "Φ")
    return _vector_autoregression(_spread_lags(Φ, b.period))
end

# The companion form: the state is the last `p` outputs, newest first, and
# the output is the first `m` states. With `p = 0` the state is the noise of
# the current step, as for `WhiteNoise`.
_block_name(::VAR{true, true}) = "VAR with a period"
_can_be_stationary(::VAR{true, false}) = true
function statespace(b::VAR{true, false}, θ)
    m, k = b.m, max(b.p, 1)
    φ = _check_coupling(θ.φ, b.m, b.p, "φ")
    σ = _scale(b, θ)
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

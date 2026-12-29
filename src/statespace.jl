@doc raw"""
    statespace(block, θ)

The linear Gaussian state-space form of `block` for parameter values `θ`,
as a named tuple of arrays:

  - `T`, the ``m \times m`` transition;
  - `R`, the ``m \times r`` noise loading;
  - `Q`, the ``r \times r`` noise covariance, or an ``r \times r \times n``
    array with one for each of ``n`` steps when the noise changes over time;
  - `Z`, the length-``m`` observation vector, or for ``k`` series the
    ``m \times k`` observation matrix,

for ``m`` states and ``r`` noise terms, with

```math
\alpha_t = T \alpha_{t-1} + R \eta_t, \quad
\eta_t \sim \mathrm{N}(0, Q), \quad
y_t = Z^\top \alpha_t.
```

The output at ``t`` already includes that step's noise.
There is no observation variance `H`: an irregular term is a state with no
memory, as [`WhiteNoise`](@ref) gives.
[`linear_gaussian`](@ref) builds a GeneralisedFilters.jl model from these
arrays.

# Arguments
- `block`: a block with a linear Gaussian state-space form.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameter_space`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: LocalTrend, statespace
statespace(LocalTrend(), (σ_level = 0.2, σ_slope = 0.1)).T

# output

2×2 Matrix{Float64}:
 1.0  1.0
 0.0  1.0
```
"""
function statespace(block::AbstractBlock, θ)
    throw(
        ArgumentError(
            "$(_block_name(block)) has no state-space form, so a Kalman " *
                "filter cannot score it"
        )
    )
end

_block_name(block) = string(nameof(typeof(block)))

_blockdiag(blocks...) = cat(blocks...; dims = (1, 2))

# A companion matrix: `first_row` on the first row, ones below the diagonal.
function _companion(i, j, first_row)
    return i == 1 ? first_row : (i == j + 1 ? one(first_row) : zero(first_row))
end

function _scalar_statespace(T, σ)
    m = size(T, 1)
    R = reshape([i == 1 ? one(eltype(σ)) : zero(eltype(σ)) for i in 1:m], m, 1)
    Z = [i == 1 ? 1 : 0 for i in 1:m]
    return (T = T, R = R, Q = _noise_covariance(_check_scale(σ)), Z = Z)
end
_noise_covariance(σ::Number) = fill(σ^2, 1, 1)
_noise_covariance(σ::AbstractVector) = reshape(σ .^ 2, 1, 1, length(σ))

# The covariances of independent noise terms on the diagonal, for every step
# when any of them changes over time.
_join_noise(Qs::AbstractMatrix...) = _blockdiag(Qs...)
function _join_noise(Qs...)
    ns = [size(Q, 3) for Q in Qs if !(Q isa AbstractMatrix)]
    n = first(ns)
    all(==(n), ns) || throw(
        DimensionMismatch("the noise scales have $(join(ns, " and ")) steps")
    )
    r = sum(Q -> size(Q, 1), Qs)
    return [_joined_noise(Qs, i, j, t) for i in 1:r, j in 1:r, t in 1:n]
end
_joined_noise(Qs::Tuple{Any}, i, j, t) = _noise_at(only(Qs), i, j, t)
function _joined_noise(Qs, i, j, t)
    Q, k = first(Qs), size(first(Qs), 1)
    i <= k && j <= k && return _noise_at(Q, i, j, t)
    rest = Base.tail(Qs)
    i > k && j > k && return _joined_noise(rest, i - k, j - k, t)
    return zero(eltype(Q))
end
_noise_at(Q::AbstractMatrix, i, j, t) = Q[i, j]
_noise_at(Q, i, j, t) = Q[i, j, t]

function statespace(s::Sum, θ)
    parts = map(statespace, s.blocks, θ[keys(s.blocks)])
    return (
        T = _blockdiag(map(p -> p.T, values(parts))...),
        R = _blockdiag(map(p -> p.R, values(parts))...),
        Q = _join_noise(map(p -> p.Q, values(parts))...),
        Z = reduce(vcat, map(p -> p.Z, values(parts))),
    )
end

# The covariance of the state before the first step when none is given: that of
# the stationary distribution, at the parameter values `θ`.
function _start_covariance(block, θ)
    P, exists = _stationary_start(block, θ)
    return _unless(() -> _no_stationary_start(block), !exists, P)
end

function _no_stationary_start(block)
    throw(
        ArgumentError(
            "the state of $(_block_name(block)) has no stationary " *
                "distribution to start from: give the covariance `cov` of " *
                "the initial state"
        )
    )
end

# The stationary covariance and whether it exists at `θ`. A block that has
# none at any `θ`, such as a random walk, raises an error.
function _stationary_start(block, θ)
    _can_be_stationary(block) || _no_stationary_start(block)
    ss = statespace(block, θ)
    return _stationary_covariance(ss.T, ss.R * ss.Q * permutedims(ss.R))
end
function _stationary_start(s::Sum, θ)
    starts = map(_stationary_start, s.blocks, θ[keys(s.blocks)])
    return _blockdiag(map(first, values(starts))...),
        reduce(&, map(last, values(starts)))
end

_can_be_stationary(block) = false

# `Σ_k T^k V T'^k`, with the number of terms doubled on each pass. The number of
# passes is fixed, so that a recorded ReverseDiff tape holds for other values.
# The powers of `T` vanish when its eigenvalues are inside the unit circle. A
# `NaN` parameter is not outside it, and carries through.
function _stationary_covariance(T, V)
    A, P = T, V
    for _ in 1:36
        P = P + A * P * permutedims(A)
        A = A * A
    end
    exists = all(a -> abs(a) < 1.0e-8, A) | any(isnan, T) | any(isnan, V)
    return P, exists
end

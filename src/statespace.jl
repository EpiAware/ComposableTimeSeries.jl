@doc raw"""
    statespace(block, θ)

The linear Gaussian state-space form of `block` for parameter values `θ`,
as a named tuple of arrays:

  - `T`, the ``m \times m`` transition;
  - `R`, the ``m \times r`` noise loading;
  - `Q`, the ``r \times r`` noise covariance;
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
    R = reshape([i == 1 ? one(σ) : zero(σ) for i in 1:m], m, 1)
    Z = [i == 1 ? 1 : 0 for i in 1:m]
    return (T = T, R = R, Q = fill(σ^2, 1, 1), Z = Z)
end

function statespace(s::Sum, θ)
    parts = map(statespace, s.blocks, θ[keys(s.blocks)])
    return (
        T = _blockdiag(map(p -> p.T, values(parts))...),
        R = _blockdiag(map(p -> p.R, values(parts))...),
        Q = _blockdiag(map(p -> p.Q, values(parts))...),
        Z = reduce(vcat, map(p -> p.Z, values(parts))),
    )
end

# The covariance of the state before the first step when none is given: that of
# the stationary distribution, at the parameter values `θ`.
function _start_covariance(block, θ)
    ss = statespace(block, θ)
    return _stationary_covariance(
        ss.T, ss.R * ss.Q * permutedims(ss.R), _block_name(block)
    )
end
function _start_covariance(s::Sum, θ)
    return _blockdiag(
        values(map(_start_covariance, s.blocks, θ[keys(s.blocks)]))...
    )
end

# `Σ_k T^k V T'^k`, with the number of terms doubled on each pass. The number of
# passes is fixed, so that a recorded ReverseDiff tape holds for other values.
# It covers a transition with eigenvalues up to `1 - 1e-5`.
function _stationary_covariance(T, V, name)
    A, P = T, V
    for _ in 1:21
        P = P + A * P * permutedims(A)
        A = A * A
    end
    all(a -> abs(a) < 1.0e-8, A) || throw(
        ArgumentError(
            "the state of $name has no stationary distribution to start " *
                "from: give the covariance `cov` of the initial state"
        )
    )
    return P
end

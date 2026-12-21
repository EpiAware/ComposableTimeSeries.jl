@doc raw"""
    statespace(block, θ)

The linear Gaussian state-space form of `block` for parameter values `θ`,
as a named tuple of four arrays:

  - `T`, the ``m \times m`` transition;
  - `R`, the ``m \times r`` noise loading;
  - `Q`, the ``r \times r`` noise covariance;
  - `Z`, the length-``m`` observation vector,

for ``m`` states and ``r`` noise terms, with

```math
\alpha_t = T \alpha_{t-1} + R \eta_t, \quad
\eta_t \sim \mathrm{N}(0, Q), \quad
y_t = Z^\top \alpha_t.
```

The output at ``t`` already includes that step's noise.
A filter that updates the state before the noise enters, as in the
Durbin–Koopman form that StateSpaceModels.jl uses, starts from
``T \alpha_0`` with covariance ``T P_0 T^\top + R Q R^\top``.
There is no observation variance `H`: an irregular term is a state with no
memory, as [`WhiteNoise`](@ref) gives.
Other blocks raise an error that names the blocks with a state-space form.
The Kalman filter in a later step reads these arrays for the exact
likelihood.

# Arguments
- `block`: a block with a linear Gaussian state-space form.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).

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
            "$(_block_name(block)) has no state-space form yet; the " *
                "blocks with one are WhiteNoise, RandomWalk, AR with " *
                "noise, DummySeasonal, LocalTrend, Cycle, TrigSeasonal " *
                "and sums of them"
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

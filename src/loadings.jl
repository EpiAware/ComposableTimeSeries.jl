struct Loaded{B <: AbstractBlock} <: AbstractBlock
    block::B
    k::Int
    m::Int
end

@doc raw"""
    loadings(block, k, m)

The `k` series of `block` loaded onto `m` series:

```math
y_t = \Lambda x_t,
```

where ``x_t`` holds the `k` outputs of `block` at step ``t`` and
``\Lambda`` is the ``m \times k`` matrix of loadings.

A few latent factors loaded onto many series, plus noise for each series,
is a dynamic factor model, as [`DynamicFactorModel`](@ref) builds.
Its parameters are those of `block` and `Λ`, an `m × k` array on the real
line, and its draws and history are those of `block`.
It has no inverse, so its likelihood needs a filter and a state-space form of
`block`.
The scales of `Λ` and of the factors' noise are not separately identified;
fix one of them when fitting.

# Arguments
- `block`: a block whose output has `k` rows, such as [`VAR`](@ref).
- `k`: the number of series of `block`.
- `m`: the number of series it is loaded onto.

# Examples

```jldoctest
using ComposableTimeSeries: loadings, VAR, simulate
m = loadings(VAR(1, 1), 1, 2)
θ = (φ = fill(0.5, 1, 1, 1), σ = [1.0], Λ = reshape([1.0, 2.0], 2, 1))
simulate(m, θ, [1.0 0.0])

# output

2×2 Matrix{Float64}:
 1.0  0.5
 2.0  1.0
```
"""
function loadings(block::AbstractBlock, k::Integer, m::Integer)
    n = _nseries(block)
    k == n || throw(
        DimensionMismatch("the block has $n series, but `k` is $k")
    )
    return Loaded(block, Int(k), _series_count(m))
end

_own_prior(l::Loaded, k) = _default_prior(l.block, k)
function parameter_space(l::Loaded)
    return _merge(
        (parameter_space(l.block), (; Λ = as(Array, asℝ, l.m, l.k))),
        "the block and its loadings"
    )
end
nhistory(l::Loaded) = nhistory(l.block)
nnoise(l::Loaded) = nnoise(l.block)
noise_scale(l::Loaded, θ) = noise_scale(l.block, θ)
build(l::Loaded, θ) = build(l.block, θ)
_vector_state(::Loaded) = true
_runs_operators(::Loaded) = false

function _check_loadings(l::Loaded, θ)
    size(θ.Λ) == (l.m, l.k) || throw(
        DimensionMismatch(
            "`Λ` has size $(size(θ.Λ)); the block needs $((l.m, l.k))"
        )
    )
    return θ.Λ
end

function _simulate(l::Loaded, θ, ε, input, history, operators)
    Λ = _check_loadings(l, θ)
    x = _simulate(l.block, θ, ε, input, history, operators)
    return Λ * _as_rows(x)
end
function _resume(l::Loaded, θ, ε, input, history, operators)
    Λ = _check_loadings(l, θ)
    x, state = _resume(l.block, θ, ε, input, history, operators)
    return Λ * _as_rows(x), state
end

# A block over one series gives a vector: one row of a matrix over time.
_as_rows(x::AbstractVector) = permutedims(x)
_as_rows(x::AbstractMatrix) = x

function _innovations(::Loaded, θ, y, input, history, operators)
    return _needs_kalman("a block loaded onto more series")
end

function statespace(l::Loaded, θ)
    ss = statespace(l.block, θ)
    Λ = _check_loadings(l, θ)
    return merge(ss, (; Z = ss.Z * permutedims(Λ)))
end
_stationary_start(l::Loaded, θ) = _stationary_start(l.block, θ)

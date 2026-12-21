@doc raw"""
    Covariates(k; lags = 0)

The effect of `k` covariates, each with its own weights on lags 0 to
`lags`:

```math
y_t = \sum_{j=1}^{k} \sum_{l=0}^{L} \beta_{j,l} x_{j,t-l},
```

where ``L`` is `lags`.
The input is a `k × T` matrix of covariates, and the output one series.
It has no noise and no inverse, so on its own it has no likelihood; it
enters a model through [`regress`](@ref).

Parameters: `β`, a `k × (lags + 1)` matrix on the real line, lag 0 first.
The history is the last `lags` values of each covariate, a `k × lags`
matrix.

# Examples

```jldoctest
using ComposableTimeSeries: Covariates, simulate
x = [1.0 2.0 3.0; 0.0 1.0 0.0]
β = [1.0 0.5; 2.0 0.0]
simulate(Covariates(2; lags = 1), (; β), nothing; input = x)

# output

3-element Vector{Float64}:
 1.0
 4.5
 4.0
```
"""
struct Covariates <: AbstractBlock
    k::Int
    lags::Int
    function Covariates(k::Integer; lags::Integer = 0)
        k >= 1 || throw(ArgumentError("Covariates needs at least one"))
        return new(Int(k), _order(lags))
    end
end

parameters(c::Covariates) = (; β = as(Array, asℝ, c.k, c.lags + 1))
nstate(c::Covariates) = c.lags

function build(c::Covariates, θ)
    size(θ.β) == (c.k, c.lags + 1) || throw(
        ArgumentError("`β` must be $(c.k) × $(c.lags + 1)")
    )
    return (forward = Convolution(PerStratum(θ.β)), inverse = nothing)
end

# One lag convolution per covariate over `T` steps, then the sum over
# covariates.
function _covariate_effect(c::Covariates, x, history, op, T)
    x === nothing && throw(
        ArgumentError("covariates need the covariate matrix as the input")
    )
    x isa AbstractMatrix && size(x) == (c.k, T) || throw(
        ArgumentError(
            "the covariate input must be $(c.k) × $T, one row per covariate " *
                "and one column per step, got $(size(x))"
        )
    )
    return vec(sum(_run(op, x, _history(c, x, history)); dims = 1))
end

function _simulate(c::Covariates, θ, ε, input, history, operators)
    _noise(c, θ, ε)
    T = input === nothing ? 0 : size(input, 2)
    return _covariate_effect(c, input, history, operators.forward, T)
end

function _history(c::Covariates, x, ::Nothing)
    return fill!(similar(x, c.k, c.lags), 0)
end
function _history(c::Covariates, x, history)
    size(history) == (c.k, c.lags) || throw(
        ArgumentError(
            "the covariate history needs one row for each of $(c.k) " *
                "covariates and $(c.lags) columns, got $(size(history))"
        )
    )
    return history
end

struct Regression{B <: AbstractBlock, C <: Covariates} <: AbstractBlock
    block::B
    covariates::C
end

@doc raw"""
    regress(block, covariates)

A block plus the effect of covariates: regression with errors that follow
`block`.

```math
y_t = \eta_t + \sum_{j} \sum_{l} \beta_{j,l} x_{j,t-l},
```

where ``\eta_t`` is the output of `block`.
With an ARIMA block this is regression with ARIMA errors, the same model as
R's `arima(xreg = )`.
The model's input is the covariate matrix, and the inverse removes the
covariate effect before the inverse of `block`, so [`innovations`](@ref)
and [`loglik`](@ref) work when they work for `block`.
The parameters are those of `block` and `β`, and the history is a tuple of
the history of `block` and that of the covariates.

Three differences from R's `arima(xreg = )`:

  - [`loglik`](@ref) is conditional on the history, zeros by default, not
    R's exact likelihood from the Kalman filter, so values and estimates
    differ slightly in short series.
  - R adds an intercept when `d = 0`; here a constant is a covariate of
    ones.
  - The history of `block` is that of the errors ``\eta``, not of ``y``:
    to condition on observed values before the first step, subtract the
    covariate effect from them first.

# Arguments
- `block`: the block for the errors.
- `covariates`: a [`Covariates`](@ref) block.

# Examples

```jldoctest
using ComposableTimeSeries: regress, Covariates, AR, simulate
m = regress(AR(1), Covariates(1))
simulate(m, (φ = [0.5], σ = 1.0, β = fill(2.0, 1, 1)), [1.0, 0.0];
    input = [1.0 1.0])

# output

2-element Vector{Float64}:
 3.0
 2.5
```
"""
function regress(block::AbstractBlock, covariates::Covariates)
    block isa Covariates && throw(
        ArgumentError("the errors of a regression need a block, not covariates")
    )
    _takes_covariates(block) && throw(
        ArgumentError(
            "the block already takes covariates, so put them in one " *
                "regression: regress(block, Covariates(k1 + k2))"
        )
    )
    return Regression(block, covariates)
end

function parameters(r::Regression)
    return _merge(
        (parameters(r.block), parameters(r.covariates)),
        "the block and the covariates"
    )
end
nstate(r::Regression) = (nstate(r.block), nstate(r.covariates))
nnoise(r::Regression) = nnoise(r.block)
noise_scale(r::Regression, θ) = noise_scale(r.block, θ)
_noise_model(r::Regression) = _noise_model(r.block)
_default_noise(r::Regression) = _default_noise(r.block)
_takes_covariates(::Regression) = true
_vector_state(r::Regression) = _vector_state(r.block)
# The block's own operators ride along whole, so the errors can be any
# block, a sum included. A regression runs through its own `_simulate` and
# `_innovations`, which read both parts, so `forward` and `inverse` hold the
# same pair rather than single operators.
function build(r::Regression, θ)
    ops = (errors = build(r.block, θ), effect = build(r.covariates, θ).forward)
    return (forward = ops, inverse = ops)
end

_errors(ops) = ops.forward.errors

_split(::Nothing) = (nothing, nothing)
_split(history::Tuple{Any, Any}) = history
_split(history) = throw(
    ArgumentError(
        "the history of a regression is a tuple of the block's history " *
            "and the covariates' history"
    )
)

# Shared covariates for each row of a matrix of series.
_add_effect(η::AbstractVector, e) = η .+ e
_add_effect(η::AbstractMatrix, e) = η .+ permutedims(e)

function _simulate(r::Regression, θ, ε, input, history, operators)
    hb, hc = _split(history)
    η = _simulate(r.block, θ, ε, nothing, hb, _errors(operators))
    T = size(η, ndims(η))
    e = _covariate_effect(r.covariates, input, hc, operators.forward.effect, T)
    return _add_effect(η, e)
end

function _innovations(r::Regression, θ, y, input, history, operators)
    hb, hc = _split(history)
    T = size(y, ndims(y))
    e = _covariate_effect(r.covariates, input, hc, operators.forward.effect, T)
    η = _add_effect(y, -e)
    return _innovations(r.block, θ, η, nothing, hb, _errors(operators))
end

# A regression's covariate history is shared by replicated series, so only
# the history of its errors has one row per series.
function _check_history(r::Replicate{<:Regression}, history::Tuple)
    return (_check_rows(r, first(history)), last(history))
end

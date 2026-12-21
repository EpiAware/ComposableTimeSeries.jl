@doc raw"""
    Covariates(k; lags = 0)

The effect of `k` covariates, each with its own weights on lags 0 to
`lags`:

```math
y_t = \sum_{j=1}^{k} \sum_{l=0}^{L} \beta_{j,l} x_{j,t-l},
```

where ``L`` is `lags`.
The input is a `k × T` matrix of covariates, and the output one series.
It has no noise and no inverse, so it enters a model through
[`regress`](@ref).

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
    return (forward = _Effect(Convolution(PerStratum(θ.β))), inverse = nothing)
end

# One lag convolution per covariate, then their sum over covariates.
struct _Effect{C}
    op::C
end
_run(e::_Effect, x, history) = vec(sum(_run(e.op, x, history); dims = 1))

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
function build(r::Regression, θ)
    return (block = build(r.block, θ), covariates = build(r.covariates, θ))
end

_split(::Nothing) = (nothing, nothing)
_split(history::Tuple{Any, Any}) = history

function _effect(r::Regression, x, history, operators)
    x === nothing && throw(
        ArgumentError("a regression needs the covariates as its input")
    )
    h = _history(r.covariates, x, history)
    return _run(operators.covariates.forward, x, h)
end

function _simulate(r::Regression, θ, ε, input, history, operators)
    hb, hc = _split(history)
    η = _simulate(r.block, θ, ε, nothing, hb, operators.block)
    return η .+ _effect(r, input, hc, operators)
end

function _innovations(r::Regression, θ, y, input, history, operators)
    hb, hc = _split(history)
    η = y .- _effect(r, input, hc, operators)
    return _innovations(r.block, θ, η, nothing, hb, operators.block)
end

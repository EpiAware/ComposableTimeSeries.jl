@doc raw"""
    Covariates(k; max_lag = 0)

The effect of `k` covariates, each with its own weights on lags 0 to
`max_lag`:

```math
y_t = \sum_{j=1}^{k} \sum_{l=0}^{L} \beta_{j,l} x_{j,t-l},
```

where ``L`` is `max_lag`.
The input is a `k × T` matrix of covariates, and the output one series.
It has no noise and no inverse, so on its own it has no likelihood; it
enters a model through [`regress`](@ref).

Parameters: `β`, a `k × (max_lag + 1)` matrix on the real line, lag 0 first.
The history is the last `max_lag` values of each covariate, a `k × max_lag`
matrix.

# Examples

```jldoctest
using ComposableTimeSeries: Covariates, simulate
x = [1.0 2.0 3.0; 0.0 1.0 0.0]
β = [1.0 0.5; 2.0 0.0]
simulate(Covariates(2; max_lag = 1), (; β), nothing; input = x)

# output

3-element Vector{Float64}:
 1.0
 4.5
 4.0
```
"""
struct Covariates <: AbstractBlock
    k::Int
    max_lag::Int
    function Covariates(k::Integer; max_lag::Integer = 0)
        k >= 1 || throw(ArgumentError("Covariates needs at least one"))
        return new(Int(k), _order(max_lag))
    end
end

parameter_space(c::Covariates) = (; β = as(Array, asℝ, c.k, c.max_lag + 1))
nhistory(c::Covariates) = c.max_lag
_takes_covariates(::Covariates) = true

function build(c::Covariates, θ)
    size(θ.β) == (c.k, c.max_lag + 1) || throw(
        DimensionMismatch("`β` must be $(c.k) × $(c.max_lag + 1)")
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
        DimensionMismatch(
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
function _resume(c::Covariates, θ, ε, input, history, operators)
    y = _simulate(c, θ, ε, input, history, operators)
    return y, _last(input, _history(c, input, history))
end

function _history(c::Covariates, x, ::Nothing)
    return fill!(similar(x, c.k, c.max_lag), 0)
end
function _history(c::Covariates, x, history)
    size(history) == (c.k, c.max_lag) || throw(
        DimensionMismatch(
            "the covariate history needs one row for each of $(c.k) " *
                "covariates and $(c.max_lag) columns, got $(size(history))"
        )
    )
    return history
end

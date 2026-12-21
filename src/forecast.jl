@doc raw"""
    forecast(d, y, ε; input = nothing)

The steps after the series `y` under the bound model `d`, driven by the
standard draws `ε`.

The innovations of `y` give the model's state at its end, as
[`simulate`](@ref) with `record = ComposableRecurrences.Resume()` records
it, and the forecast continues from that state.
Draws of zero give the forecast without further noise; draws from the
noise model divided by [`noise_scale`](@ref) give a sample path.

# Arguments
- `d`: a model bound to its parameter values, `model(θ; ...)`.
- `y`: the observed series, as for `logpdf(d, y)`.
- `ε`: the standard draws for the steps ahead, as for [`simulate`](@ref).

# Keyword Arguments
- `input`: the input for the steps ahead, such as covariates, or
  `nothing`.

# Examples

```jldoctest
using ComposableTimeSeries: AR, forecast
d = AR(1)((φ = [0.5], σ = 1.0))
forecast(d, [1.0, 2.0], zeros(2))

# output

2-element Vector{Float64}:
 1.0
 0.5
```
"""
function forecast(d::BoundModel, y, ε; input = nothing)
    return _forecast(
        d.filter, d.model, d.θ, y, ε, d.input, d.history, d.operators, input
    )
end

function _forecast(
        ::Nothing, model::AbstractBlock, θ, y, ε, input, history, operators,
        future
    )
    e, _ = _innovations(model, θ, y, input, history, operators)
    z = _standard(model, θ, e)
    _, state = _resume(model, θ, z, input, history, operators)
    return _simulate(model, θ, ε, future, state, operators)
end
function _forecast(::Nothing, ::Observed, args...)
    throw(ArgumentError("forecasting an observed model is not supported yet"))
end
function _forecast(filter, model, args...)
    throw(
        ArgumentError(
            "forecasting a model bound to a filter is not supported yet"
        )
    )
end

# The standard draws behind the noise `e`; a block without noise has none.
function _standard(model, θ, e)
    return nnoise(model) == 0 ? nothing : e ./ noise_scale(model, θ)
end

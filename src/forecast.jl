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
    throw(
        ArgumentError(
            "an observed model forecasts from uniform draws: " *
                "forecast(d, y, ε, u)"
        )
    )
end

@doc raw"""
    forecast(d, y, ε, u; input = nothing)

The observations after `y` under the bound observed model `d`, from the
latent draws `ε` and the uniform draws `u`.

The latent draws bound to `d` give the state of the observed block at the
end of `y`, and the block continues from it with `ε`.
A feedback block, such as [`INGARCH`](@ref), takes its state from `y`
itself and continues with `ε = nothing`, each draw fed into the next mean.
Each step's observation is the quantile of its observation distribution at
that step's uniform draw, as for `simulate(observed, θ, ε, u)`.

# Arguments
- `d`: an observed model bound to its parameter values and latent draws,
  `observed(θ; latent)`.
- `y`: the observations, as for `logpdf(d, y)`.
- `ε`: the standard draws of the observed block for the steps ahead.
- `u`: one uniform draw in ``(0, 1)`` per step ahead.

# Keyword Arguments
- `input`: the input for the steps ahead, or `nothing`.

# Examples

```jldoctest
using ComposableTimeSeries: observe, link, RandomWalk, forecast
using Distributions: Poisson
counts = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
d = counts((; σ = 0.1); latent = zeros(3))
forecast(d, [1, 0, 2], zeros(2), [0.5, 0.9])

# output

2-element Vector{Int64}:
 1
 2
```
"""
function forecast(
        d::BoundModel{V, <:Observed}, y, ε, u; input = nothing
    ) where {V <: ArrayLikeVariate}
    o = d.model
    state = _observed_state(
        o.block, d.θ, y, d.latent, d.input, d.history, d.operators
    )
    return _simulate_observed(
        o.block, o.obs, d.θ, ε, u, input, state, d.operators
    )
end

# The state of an observed block at the end of the observations: from the
# latent draws, or, for a feedback block, from the observations themselves.
function _observed_state(block, θ, y, latent, input, history, operators)
    latent === nothing &&
        throw(ArgumentError("bind the latent draws, observed(θ; latent)"))
    return last(_resume(block, θ, latent, input, history, operators))
end
function _observed_state(
        b::_FeedbackBlock, θ, y, latent, input, history, operators
    )
    latent === nothing || throw(
        ArgumentError("an observed feedback block takes no latent draws")
    )
    return last(_resume(b, θ, nothing, y, history, operators))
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

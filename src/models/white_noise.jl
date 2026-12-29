@doc raw"""
    WhiteNoise()

Independent noise, ``y_t = u_t + \sigma \epsilon_t``, for the irregular
term of a structural model.

Parameters: `σ` positive, one number or a vector with one value per step.
For several series, with [`replicate`](@ref), a vector has one value per series.
A model with a value per step is scored by a filter, as [the GeneralisedFilters
page](@ref extension-generalised-filters) shows.
It keeps no history.

# Examples

```jldoctest
using ComposableTimeSeries: WhiteNoise, simulate
simulate(WhiteNoise(), (; σ = 2.0), [1.0, -1.0])

# output

2-element Vector{Float64}:
  2.0
 -2.0
```
"""
struct WhiteNoise <: AbstractBlock end

parameter_space(::WhiteNoise) = (; σ = asℝ₊)
nhistory(::WhiteNoise) = 0
nnoise(::WhiteNoise) = 1
_can_be_stationary(::WhiteNoise) = true
noise_scale(::WhiteNoise, θ) = θ.σ
function build(::WhiteNoise, θ)
    return (forward = Convolution([1]), inverse = Convolution([1]))
end

function statespace(::WhiteNoise, θ)
    return _scalar_statespace(fill(zero(eltype(θ.σ)), 1, 1), θ.σ)
end
# Noise that changes over time has no stationary distribution. The state has no
# memory, so what it starts from is never read.
function _stationary_start(::WhiteNoise, θ)
    σ = θ.σ isa Number ? θ.σ : zero(eltype(θ.σ))
    return fill(σ^2, 1, 1), true
end

# A scale per step fits one series only: with several, a vector has one scale
# per series.
function _noise(b::WhiteNoise, θ, ε::AbstractVector)
    θ.σ isa Number || _check_steps(θ.σ, ε, "draws")
    return _check_scale(θ.σ) .* ε
end

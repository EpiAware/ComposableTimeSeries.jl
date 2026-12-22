@doc raw"""
    WhiteNoise()

Independent noise, ``y_t = u_t + \sigma \epsilon_t``, for the irregular
term of a structural model.

Parameters: `σ` positive.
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

statespace(::WhiteNoise, θ) = _scalar_statespace(fill(zero(θ.σ), 1, 1), θ.σ)

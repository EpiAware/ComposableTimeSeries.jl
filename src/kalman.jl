@doc raw"""
    linear_gaussian(block, θ; cov, mean = zeros)

The linear Gaussian state-space model of `block` at parameter values `θ`,
as a GeneralisedFilters.jl model.
It needs GeneralisedFilters.jl to be loaded.

The model takes GeneralisedFilters.jl's Kalman filter and smoother,
`KalmanFilter()` and `KalmanSmoother()`, with the observations as a vector
of length-one vectors.
Its arrays come from [`statespace`](@ref), with the initial state
``\alpha_0 \sim \mathrm{N}(\text{mean}, \text{cov})`` and no observation
noise.
GeneralisedFilters.jl predicts the state and then observes it, the same
timing as [`statespace`](@ref).
For the log likelihood alone, pass the filter to [`loglik`](@ref):
`loglik(block, θ, y, KalmanFilter(); cov)`.

# Arguments
- `block`: a block with a state-space form.
- `θ`: the parameter values.

# Keyword Arguments
- `cov`: the covariance of the initial state, an ``m \times m`` matrix for
  ``m`` states.
- `mean`: the mean of the initial state, zeros by default.

# Examples

```jldoctest
using ComposableTimeSeries: LocalLevelModel, linear_gaussian
using GeneralisedFilters: KalmanFilter, marginal_loglikelihood
θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
model = linear_gaussian(LocalLevelModel(), θ; cov = [1.0 0.0; 0.0 0.0])
round(marginal_loglikelihood(model, KalmanFilter(), [[0.1], [0.4]]); digits = 4)

# output

-1.7764
```
"""
function linear_gaussian(block::AbstractBlock, θ; cov, mean = nothing)
    ss = statespace(block, θ)
    m = size(ss.T, 1)
    μ0 = mean === nothing ? zeros(eltype(ss.T), m) : mean
    length(μ0) == m || throw(
        ArgumentError("the initial mean needs $m values, one per state")
    )
    size(cov) == (m, m) || throw(
        ArgumentError("the initial covariance needs to be $m × $m")
    )
    return _linear_gaussian(ss, μ0, cov)
end

# Defined by the GeneralisedFilters.jl extension.
function _linear_gaussian(ss, mean, cov)
    throw(
        ArgumentError(
            "linear_gaussian needs GeneralisedFilters.jl: run " *
                "`using GeneralisedFilters` first"
        )
    )
end

@doc raw"""
    linear_gaussian(block, θ; cov, mean = zeros)

The linear Gaussian state-space model of `block` at parameter values `θ`,
as a GeneralisedFilters.jl model, so that its filters and smoothers apply.
It needs GeneralisedFilters.jl to be loaded.

The arrays come from [`statespace`](@ref), with the initial state
``\alpha_0 \sim \mathrm{N}(\text{mean}, \text{cov})`` and no observation
noise.
GeneralisedFilters.jl predicts the state and then observes it, the same
timing as [`statespace`](@ref), so the arrays are used as they are.

# Arguments
- `block`: a block with a state-space form.
- `θ`: the parameter values.
- `cov`: the covariance of the initial state, an ``m \times m`` matrix
  for ``m`` states.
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

@doc raw"""
    kalman_loglik(block, θ, y; cov, mean = zeros, filter = KalmanFilter())

The exact log likelihood of the series `y` under `block` at parameter
values `θ`, from a Kalman filter in GeneralisedFilters.jl.
It needs GeneralisedFilters.jl to be loaded.

It works for any block with a state-space form, including sums of blocks
and blocks with more noise terms than outputs, which have no
[`loglik`](@ref).
The model is [`linear_gaussian`](@ref) with the initial state
``\alpha_0 \sim \mathrm{N}(\text{mean}, \text{cov})``.

# Arguments
- `block`: a block with a state-space form.
- `θ`: the parameter values.
- `y`: the series, a vector.
- `cov`, `mean`: the initial state, as for [`linear_gaussian`](@ref).
- `filter`: a GeneralisedFilters.jl Kalman filter, `KalmanFilter()` by
  default.

# Examples

```jldoctest
using ComposableTimeSeries: LocalLevelModel, kalman_loglik
using GeneralisedFilters
θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
y = [0.1, 0.4]
round(kalman_loglik(LocalLevelModel(), θ, y; cov = [1.0 0.0; 0.0 0.0]);
    digits = 4)

# output

-1.7764
```
"""
function kalman_loglik(
        block::AbstractBlock, θ, y::AbstractVector; cov, mean = nothing,
        filter = nothing
    )
    model = linear_gaussian(block, θ; cov, mean)
    return _kalman_loglik(model, filter, y)
end

# Defined by the GeneralisedFilters.jl extension.
function _kalman_loglik end
function _linear_gaussian(ss, mean, cov)
    throw(
        ArgumentError(
            "the Kalman filter needs GeneralisedFilters.jl: run " *
                "`using GeneralisedFilters` first"
        )
    )
end

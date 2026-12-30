@doc raw"""
    linear_gaussian(block, θ; cov = nothing, mean = zeros)

The linear Gaussian state-space model of `block` at parameter values `θ`,
as a GeneralisedFilters.jl model.
It needs GeneralisedFilters.jl to be loaded.

The model takes GeneralisedFilters.jl's Kalman filter and smoother,
`KalmanFilter()` and `KalmanSmoother()`, with the observations as a vector
of length-one vectors.
With a noise scale per step the model holds one transition for each step.
Its arrays come from [`statespace`](@ref), with the initial state
``\alpha_0 \sim \mathrm{N}(\text{mean}, \text{cov})`` and no observation
noise.
For the log likelihood alone, bind the filter:
`logpdf(block(θ; filter = KalmanFilter()), y)`.
[The GeneralisedFilters page](@ref extension-generalised-filters) filters a
series with it.

# Arguments
- `block`: a block with a state-space form.
- `θ`: the parameter values.

# Keyword Arguments
- `cov`: the covariance of the initial state, an ``m \times m`` matrix for
  ``m`` states.
  By default it is that of the stationary distribution at `θ`, and a state
  without one, such as a random walk, needs `cov`.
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
@inline function linear_gaussian(
        block::AbstractBlock, θ; cov = nothing, mean = nothing
    )
    _check_parameters(block, θ)
    return _from_start(
        statespace(block, θ), block, θ, _plain(cov, "initial covariance"),
        _plain(mean, "initial mean")
    )
end

# The model of the state-space arrays `ss` from its initial state.
function _from_start(ss, block, θ, cov, mean)
    m = size(ss.T, 1)
    μ0 = mean === nothing ? zeros(eltype(ss.T), m) : mean
    length(μ0) == m || throw(
        DimensionMismatch("the initial mean needs $m values, one per state")
    )
    P0 = cov === nothing ? _start_covariance(block, θ) : cov
    size(P0) == (m, m) || throw(
        DimensionMismatch("the initial covariance needs to be $m × $m")
    )
    return _linear_gaussian(ss, μ0, P0)
end

# Defined by the GeneralisedFilters.jl extension.
function _linear_gaussian(ss, mean, cov)
    return _needs_generalised_filters("linear_gaussian")
end

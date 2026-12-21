@doc raw"""
    ComposableTimeSeriesGeneralisedFiltersExt

Builds GeneralisedFilters.jl linear Gaussian models from the
`statespace` arrays of a block, so that its filters and smoothers apply,
and scores a series with its Kalman filter through `loglik`.
"""
module ComposableTimeSeriesGeneralisedFiltersExt

using ComposableTimeSeries: ComposableTimeSeries, AbstractBlock,
    linear_gaussian
using GeneralisedFilters: AbstractFilter, marginal_loglikelihood,
    create_homogeneous_linear_gaussian_model

# The state noise is `R η` with covariance `R Q R'`; the output has no
# noise of its own, as an irregular term is a state. The initial state is
# copied so that the filter state owns its memory: Enzyme needs runtime
# activity when it starts from the caller's constant arrays.
function ComposableTimeSeries._linear_gaussian(
        ss::NamedTuple, mean::AbstractVector, cov::AbstractMatrix
    )
    T = eltype(ss.T)
    m = size(ss.T, 1)
    Q = ss.R * ss.Q * permutedims(ss.R)
    H = permutedims(ss.Z) .* one(T)
    return create_homogeneous_linear_gaussian_model(
        copy(mean), copy(cov), ss.T, zeros(T, m), Q, H, zeros(T, 1),
        zeros(T, 1, 1)
    )
end

@doc raw"""
    loglik(block, θ, y, filter; cov, mean = zeros)

The log likelihood of the series `y` under `block` at parameter values
`θ`, from GeneralisedFilters.jl's `KalmanFilter()`.

It works for any block with a state-space form, including sums of blocks
and blocks with more noise terms than outputs, which have no inverse.
The model is `linear_gaussian(block, θ; cov, mean)`, with the initial
state ``\alpha_0 \sim \mathrm{N}(\text{mean}, \text{cov})``.

# Arguments
- `block`: a block with a state-space form.
- `θ`: the parameter values.
- `y`: the series, a vector.
- `filter`: the filter, `KalmanFilter()`.

# Keyword Arguments
- `cov`, `mean`: the initial state, as for `linear_gaussian`.

# Examples

```jldoctest
using ComposableTimeSeries: LocalLevelModel, loglik
using GeneralisedFilters: KalmanFilter
θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
cov = [1.0 0.0; 0.0 0.0]
round(loglik(LocalLevelModel(), θ, [0.1, 0.4], KalmanFilter(); cov);
    digits = 4)

# output

-1.7764
```
"""
function ComposableTimeSeries.loglik(
        block::AbstractBlock, θ, y::AbstractVector, filter::AbstractFilter;
        cov, mean = nothing
    )
    model = linear_gaussian(block, θ; cov, mean)
    return marginal_loglikelihood(model, filter, [[yt] for yt in y])
end

end

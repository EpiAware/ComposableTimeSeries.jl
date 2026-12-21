@doc raw"""
    ComposableTimeSeriesGeneralisedFiltersExt

Builds GeneralisedFilters.jl linear Gaussian models from the
`statespace` arrays of a block, for exact log likelihoods by Kalman
filtering.
"""
module ComposableTimeSeriesGeneralisedFiltersExt

using ComposableTimeSeries: ComposableTimeSeries
using GeneralisedFilters: KalmanFilter, marginal_loglikelihood,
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

function ComposableTimeSeries._kalman_loglik(model, filter, y)
    observations = [[yt] for yt in y]
    return marginal_loglikelihood(
        model, something(filter, KalmanFilter()), observations
    )
end

end

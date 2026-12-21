@doc raw"""
    ComposableTimeSeriesGeneralisedFiltersExt

Builds GeneralisedFilters.jl linear Gaussian models from the
`statespace` arrays of a block, so that its filters and smoothers apply,
and scores a series with its Kalman filter through `logpdf`.
"""
module ComposableTimeSeriesGeneralisedFiltersExt

using ComposableTimeSeries: ComposableTimeSeries, linear_gaussian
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

# The log density of a bound model with a GeneralisedFilters.jl filter.
function ComposableTimeSeries._logpdf(
        filter::AbstractFilter, model, θ, y, noise, input, history,
        operators, latent, cov, mean
    )
    cov === nothing && throw(
        ArgumentError("a filter needs the initial covariance: bind `cov`")
    )
    ssm = linear_gaussian(model, θ; cov, mean)
    return marginal_loglikelihood(ssm, filter, [[yt] for yt in y])
end

end

@doc raw"""
    ComposableTimeSeriesGeneralisedFiltersExt

Builds GeneralisedFilters.jl linear Gaussian models from the
`statespace` arrays of a block, so that its filters and smoothers apply,
and scores a series with its Kalman filter through `logpdf`.
"""
module ComposableTimeSeriesGeneralisedFiltersExt

using ComposableTimeSeries: ComposableTimeSeries, AbstractBlock,
    linear_gaussian, statespace
using GeneralisedFilters: GeneralisedFilters, AbstractFilter,
    marginal_loglikelihood, create_homogeneous_linear_gaussian_model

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
    # One row per output: `Z` is a vector for one output, or a matrix with a
    # column per output.
    H = permutedims(ss.Z) .* one(T)
    k = size(H, 1)
    return create_homogeneous_linear_gaussian_model(
        copy(mean), copy(cov), ss.T, zeros(T, m), Q, H, zeros(T, k),
        zeros(T, k, k)
    )
end

# The observations as one vector per step.
_observations(y::AbstractVector) = [[yt] for yt in y]
_observations(y::AbstractMatrix) = [y[:, t] for t in axes(y, 2)]

# The log density of a bound model with a GeneralisedFilters.jl filter.
function ComposableTimeSeries._logpdf(
        filter::AbstractFilter, model, θ, y, noise, input, history,
        operators, latent, cov, mean
    )
    cov === nothing && throw(
        ArgumentError("a filter needs the initial covariance: bind `cov`")
    )
    ssm = linear_gaussian(model, θ; cov, mean)
    return marginal_loglikelihood(ssm, filter, _observations(y))
end

# The forecast of a bound model with a filter: the filtered state at the
# end of `y` starts the state-space form.
function ComposableTimeSeries._forecast(
        filter::AbstractFilter, model::AbstractBlock, θ, y, ε, input,
        history, operators, future, ε0, cov, mean
    )
    cov === nothing && throw(
        ArgumentError("a filter needs the initial covariance: bind `cov`")
    )
    future === nothing || throw(
        ArgumentError("a filtered forecast takes no input")
    )
    ssm = linear_gaussian(model, θ; cov, mean)
    state, _ = GeneralisedFilters.filter(ssm, filter, _observations(y))
    return ComposableTimeSeries._statespace_forecast(
        statespace(model, θ), state.μ, state.Σ, ε, ε0
    )
end

end

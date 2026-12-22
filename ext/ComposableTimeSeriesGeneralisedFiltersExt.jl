@doc raw"""
    ComposableTimeSeriesGeneralisedFiltersExt

Builds GeneralisedFilters.jl linear Gaussian models from the
`statespace` arrays of a block, so that its filters and smoothers apply,
and scores a series with its Kalman filter through `logpdf`.
"""
module ComposableTimeSeriesGeneralisedFiltersExt

using ComposableTimeSeries: ComposableTimeSeries, AbstractBlock,
    BoundModel, _stationary_start, linear_gaussian, statespace
using GeneralisedFilters: GeneralisedFilters, AbstractFilter,
    KalmanFilter, create_homogeneous_linear_gaussian_model, dyn, initialise,
    marginal_loglikelihood, obs, predict, prior, rts_backward_step, update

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
    P, exists = cov === nothing ? _stationary_start(model, θ) : (cov, true)
    # No stationary state has zero density at every series.
    exists || return convert(float(promote_type(eltype(P), eltype(y))), -Inf)
    ssm = linear_gaussian(model, θ; cov = P, mean)
    return marginal_loglikelihood(ssm, filter, _observations(y))
end

# The forecast of a bound model with a filter: the filtered state at the
# end of `y` starts the state-space form.
function ComposableTimeSeries._forecast(
        filter::AbstractFilter, model::AbstractBlock, θ, y, ε, input,
        history, operators, future, ε0, cov, mean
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

@doc raw"""
    GeneralisedFilters.filter(d, y)

The state of the bound model `d` at each step of the series `y` given the steps
up to it, as a vector of Gaussian states with a mean `μ` and covariance `Σ`.

# Arguments
- `d`: a model bound to a filter, `model(θ; filter = KalmanFilter())`.
- `y`: the observed series, as for `logpdf(d, y)`.
"""
GeneralisedFilters.filter(d::BoundModel, y) = last(_filter_pass(d, y))

@doc raw"""
    GeneralisedFilters.smooth(d, y)

The state of the bound model `d` at each step given the whole series `y`, as a
vector of Gaussian states with a mean `μ` and covariance `Σ`.

# Arguments
- `d`: a model bound to a filter, `model(θ; filter = KalmanFilter())`.
- `y`: the observed series, as for `logpdf(d, y)`.
"""
function GeneralisedFilters.smooth(d::BoundModel, y)
    dynamics, predicted, states = _filter_pass(d, y)
    for t in (length(states) - 1):-1:1
        states[t] = rts_backward_step(
            states[t], dynamics, states[t + 1], predicted[t + 1]
        )
    end
    return states
end

# The state at each step before and after its observation.
function _filter_pass(d, y)
    d.filter isa KalmanFilter || throw(
        ArgumentError("bind a Kalman filter: model(θ; filter = KalmanFilter())")
    )
    ssm = linear_gaussian(d.model, d.θ; d.cov, d.mean)
    ys, dynamics = _observations(y), dyn(ssm)
    start = initialise(prior(ssm), d.filter)
    predicted = [predict(dynamics, d.filter, 1, start, first(ys))]
    states = [first(update(obs(ssm), d.filter, 1, predicted[1], first(ys)))]
    for t in 2:length(ys)
        push!(predicted, predict(dynamics, d.filter, t, states[end], ys[t]))
        push!(
            states, first(update(obs(ssm), d.filter, t, predicted[t], ys[t]))
        )
    end
    return dynamics, predicted, states
end

end

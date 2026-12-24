@doc raw"""
    ComposableTimeSeriesGeneralisedFiltersExt

Builds GeneralisedFilters.jl linear Gaussian models from the
`statespace` arrays of a block, so that its filters and smoothers apply,
and scores a series with its Kalman filter through `logpdf`.
"""
module ComposableTimeSeriesGeneralisedFiltersExt

using ComposableTimeSeries: ComposableTimeSeries, AbstractBlock,
    BoundModel, LocalLevelModel, _check_noise_steps, _from_start,
    _stationary_start, statespace
using Distributions: logpdf
using GeneralisedFilters: GeneralisedFilters, AbstractFilter,
    GaussianPrior, KalmanFilter, LinearGaussianDynamics,
    LinearGaussianObservation, StateSpaceModel, TimeVaryingDynamics,
    TimeVaryingObservation, dyn, initialise, marginal_loglikelihood, obs,
    predict, prior, resolve, rts_backward_step, update
using LinearAlgebra: Diagonal
using PrecompileTools: @compile_workload
using StaticArrays: SMatrix, SVector

# The state noise is `R η` with covariance `R Q R'`; the output has no
# noise of its own, as an irregular term is a state. The initial state is
# copied so that the filter state owns its memory: Enzyme needs runtime
# activity when it starts from the caller's constant arrays.
function ComposableTimeSeries._linear_gaussian(
        ss::NamedTuple, mean::AbstractVector, cov::AbstractMatrix
    )
    T = eltype(ss.T)
    m = size(ss.T, 1)
    # One row per output: `Z` is a vector for one output, or a matrix with a
    # column per output.
    H = permutedims(ss.Z) .* one(T)
    k = size(H, 1)
    return StateSpaceModel(
        GaussianPrior(copy(mean), copy(cov)),
        _dynamics(ss.T, zeros(T, m), ss.R, ss.Q),
        LinearGaussianObservation(H, zeros(T, k), zeros(T, k, k))
    )
end
function _dynamics(T, b, R, Q::AbstractMatrix)
    return LinearGaussianDynamics(T, b, R * Q * permutedims(R))
end
# One transition for each step when the noise changes over time.
function _dynamics(T, b, R, Q)
    return TimeVaryingDynamics(
        _AtStep([_dynamics(T, b, R, Q[:, :, t]) for t in axes(Q, 3)])
    )
end

# The part of a model for each step, in the form GeneralisedFilters.jl calls.
struct _AtStep{P}
    parts::Vector{P}
end
(s::_AtStep)(ctx) = s.parts[ctx.t]

# The model that scores the series `y` from the state-space arrays `ss`.
function _model(ss, model, θ, y, cov, mean)
    _check_noise_steps(ss.Q, last(size(y)))
    return _from_start(
        merge(ss, (; Q = _observed_noise(ss.Q, y))), model, θ, cov, mean
    )
end

# A noise scale that is not finite is ignored on a step with no observation, as
# it may come from the observation. A unit scale stands in for it, since a zero
# one would leave the smoother a singular covariance.
_observed_noise(Q, y) = Q
_observed_noise(Q::AbstractMatrix, y::AbstractArray{>:Missing}) = Q
function _observed_noise(Q, y::AbstractArray{>:Missing})
    unseen = _unseen(y)
    return [
        unseen[t] && !isfinite(Q[i, j, t]) ? one(eltype(Q)) : Q[i, j, t]
            for i in axes(Q, 1), j in axes(Q, 2), t in axes(Q, 3)
    ]
end

# The number type of a series. Mooncake crashes on `nonmissingtype`.
_number(::AbstractArray{T}) where {T <: Real} = T
_number(::AbstractArray{Union{Missing, T}}) where {T <: Real} = T
_number(::AbstractArray{Missing}) = Bool

# Whether nothing was observed at each step.
_unseen(y::AbstractVector) = map(ismissing, y)
_unseen(y::AbstractMatrix) = vec(all(ismissing, y; dims = 1))

# The series as one vector per step, static when the model's observation matrix
# is, which Mooncake's rule for a step of the filter needs.
_steps(y::AbstractVector) = [[yt] for yt in y]
_steps(y::AbstractMatrix) = [y[:, t] for t in axes(y, 2)]
_steps(H::AbstractMatrix, y) = _steps(y)
_steps(::SMatrix{1}, y::AbstractVector) = map(SVector, y)
function _steps(::SMatrix{K}, y::AbstractMatrix) where {K}
    return [SVector{K}(view(y, :, t)) for t in axes(y, 2)]
end

# The model and the series the filter runs on. A missing value becomes a zero
# that loads on no state and has unit variance, so it leaves the state alone.
_complete(ssm, y) = ssm, _steps(obs(ssm).H, y)
function _complete(ssm, y::AbstractArray{>:Missing})
    o = obs(ssm)
    blank = zero(_number(y))
    filled = map(v -> ismissing(v) ? blank : v, y)
    parts = [_observe(o, s) for s in _steps(o.H, map(!ismissing, y))]
    observed = TimeVaryingObservation(_AtStep(parts))
    return StateSpaceModel(prior(ssm), dyn(ssm), observed), _steps(o.H, filled)
end
function _observe(o, seen)
    R = o.R + Diagonal(map(!, seen))
    return LinearGaussianObservation(seen .* o.H, o.c, R)
end

# The log likelihood, less what the zeros in place of missing values add to it.
function _loglikelihood(ssm, filter, y)
    completed, ys = _complete(ssm, y)
    ll = marginal_loglikelihood(completed, filter, ys)
    eltype(y) >: Missing || return ll
    return ll + count(ismissing, y) * log(2 * oftype(ll, π)) / 2
end

# The most states or series held in static arrays. The filter runs faster on
# them at 14 states too, but reverse-mode Enzyme then takes minutes to compile.
const _MOST_STATIC = 10

# Whether to score a model on static arrays, so that each step of the filter
# allocates nothing. Small models do, except with numbers that are not plain
# bits, as ReverseDiff's, which gain nothing.
function _fits_static(ssm, ::Type{E}) where {E}
    return isbitstype(E) && maximum(size(obs(ssm).H)) <= _MOST_STATIC
end

# Whether every value of the model is finite.
function _is_finite(ssm)
    return all(x -> all(isfinite, x), _arrays(ssm)) && _finite_noise(dyn(ssm))
end
_finite_noise(d) = true
function _finite_noise(d::TimeVaryingDynamics)
    return all(part -> all(isfinite, part.Q), d.f.parts)
end
# The arrays of the model at its first step.
function _arrays(ssm)
    p, d, o = prior(ssm), resolve(dyn(ssm), (; t = 1)), obs(ssm)
    return (p.μ0, p.Σ0, d.A, d.b, d.Q, o.H, o.c, o.R)
end

# Compiled for the sizes of a static model: `M` states and `K` series.
function _static_loglikelihood(
        ::Type{E}, ::Val{M}, ::Val{K}, ssm, filter, y
    ) where {E, M, K}
    p, o = prior(ssm), obs(ssm)
    static = StateSpaceModel(
        GaussianPrior(SVector{M, E}(p.μ0), SMatrix{M, M, E}(p.Σ0)),
        _static_dynamics(E, Val(M), dyn(ssm)),
        LinearGaussianObservation(
            SMatrix{K, M, E}(o.H), SVector{K, E}(o.c), SMatrix{K, K, E}(o.R)
        )
    )
    return _loglikelihood(static, filter, y)
end
function _static_dynamics(
        ::Type{E}, ::Val{M}, d::LinearGaussianDynamics
    ) where {E, M}
    return LinearGaussianDynamics(
        SMatrix{M, M, E}(d.A), SVector{M, E}(d.b), SMatrix{M, M, E}(d.Q)
    )
end
function _static_dynamics(
        ::Type{E}, m::Val, d::TimeVaryingDynamics
    ) where {E}
    return TimeVaryingDynamics(
        _AtStep([_static_dynamics(E, m, part) for part in d.f.parts])
    )
end

# The log density of a bound model with a GeneralisedFilters.jl filter.
function ComposableTimeSeries._logpdf(
        filter::AbstractFilter, model, θ, y, noise, input, history,
        operators, latent, cov, mean
    )
    P, exists = cov === nothing ? _stationary_start(model, θ) : (cov, true)
    Y = _number(y)
    # No stationary state has zero density at every series.
    exists || return convert(float(promote_type(eltype(P), Y)), -Inf)
    ssm = _model(statespace(model, θ), model, θ, y, P, mean)
    E = float(promote_type(map(eltype, _arrays(ssm))..., Y))
    # The Cholesky factorisation of a matrix that is not finite can throw.
    _is_finite(ssm) || return convert(E, NaN)
    _fits_static(ssm, E) || return _loglikelihood(ssm, filter, y)
    k, m = size(obs(ssm).H)
    return _static_loglikelihood(E, Val(m), Val(k), ssm, filter, y)::E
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
    ss, n = statespace(model, θ), last(size(y))
    _check_noise_steps(ss.Q, n + size(ε, 2))
    past = merge(ss, (; Q = _noise_steps(ss.Q, 1:n)))
    ahead = merge(ss, (; Q = _noise_steps(ss.Q, (n + 1):(n + size(ε, 2)))))
    ssm, ys = _complete(_model(past, model, θ, y, cov, mean), y)
    state, _ = GeneralisedFilters.filter(ssm, filter, ys)
    return ComposableTimeSeries._statespace_forecast(
        ahead, state.μ, state.Σ, ε, ε0
    )
end
_noise_steps(Q::AbstractMatrix, steps) = Q
_noise_steps(Q, steps) = Q[:, :, steps]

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
            states[t], resolve(dynamics, (; t = t + 1)), states[t + 1],
            predicted[t + 1]
        )
    end
    return states
end

# The state at each step before and after its observation.
function _filter_pass(d, y)
    d.filter isa KalmanFilter || throw(
        ArgumentError("bind a Kalman filter: model(θ; filter = KalmanFilter())")
    )
    ss = statespace(d.model, d.θ)
    ssm, ys = _complete(_model(ss, d.model, d.θ, y, d.cov, d.mean), y)
    dynamics = dyn(ssm)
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

# The first score of a model with two states.
@compile_workload begin
    d = LocalLevelModel()(
        (level = (; σ = 0.3), irregular = (; σ = 0.5));
        filter = KalmanFilter(), cov = [1.0 0.0; 0.0 0.0]
    )
    logpdf(d, [0.1, 0.4, 0.2])
end

end

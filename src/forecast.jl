@doc raw"""
    forecast(d, y, ε; input = nothing, ε0 = nothing)

The steps after the series `y` under the bound model `d`, driven by the
standard draws `ε`.

The last values of `y`, or for a moving average its last innovations, give the
model's state at the end of `y`, and the forecast continues from that state.
A model with coefficients that change over time raises an error, as its
coefficients end with `y`.
Draws of zero give the forecast without further noise; draws from the
noise model divided by [`noise_scale`](@ref) give a sample path.

A model bound to a filter, `model(θ; filter = KalmanFilter())` with
GeneralisedFilters.jl loaded, starts from its filtered state at the end of
`y`, ``\mu + L \epsilon_0`` with ``L L^\top`` its covariance, and steps its
[`statespace`](@ref) form.
Its draws `ε` are a matrix with one row per noise term of that form, and
standard normal `ε` and `ε0` give draws from the forecast distribution.
A noise scale with one value per step covers the steps of `y` and those ahead.

# Arguments
- `d`: a model bound to its parameter values, `model(θ; ...)`.
- `y`: the observed series, as for `logpdf(d, y)`.
- `ε`: the standard draws for the steps ahead, as for [`simulate`](@ref).

# Keyword Arguments
- `input`: the input for the steps ahead, such as covariates, or
  `nothing`.
- `ε0`: for a model bound to a filter, standard draws for the filtered
  state, one per state; zeros, the filtered mean, when `nothing`.

# Examples

```jldoctest
using ComposableTimeSeries: AR, forecast
d = AR(1)((φ = [0.5], σ = 1.0))
forecast(d, [1.0, 2.0], zeros(2))

# output

2-element Vector{Float64}:
 1.0
 0.5
```
"""
@inline function forecast(d::BoundModel, y, ε; input = nothing, ε0 = nothing)
    return _forecast_bound(d, y, ε, input, ε0)
end
# One method takes the draws or a number of steps, so that the call above is
# known when `ε` is an untyped global.
function _forecast_bound(d, y, ε, input, ε0)
    return _forecast(
        d.filter, d.model, d.θ, y, ε, d.input, d.history, d.operators, input,
        ε0, d.cov, d.mean
    )
end
function _forecast_bound(d, y, h::Integer, input, ε0)
    ε0 === nothing || throw(
        ArgumentError("a random path draws its own `ε0`: pass draws `ε` too")
    )
    return forecast(default_rng(), d, y, h; input)
end

function _forecast(
        ::Nothing, model::AbstractBlock, θ, y, ε, input, history, operators,
        future, ε0, cov, mean
    )
    ε0 === nothing || throw(
        ArgumentError("`ε0` draws a filtered state; bind a filter to use it")
    )
    _check_fixed(operators)
    series = _plain(y, "series")
    state = _end_state(model, θ, series, input, history, operators)
    return _simulate(
        model, θ, _plain(ε, "draws"), _plain(future, "input"), state, operators
    )
end
function _forecast(::Nothing, ::Observed, args...)
    throw(
        ArgumentError(
            "an observed model forecasts from uniform draws: " *
                "forecast(d, y, ε, u)"
        )
    )
end

@doc raw"""
    forecast(d, y, ε, u; input = nothing)

The observations after `y` under the bound observed model `d`, from the
latent draws `ε` and the uniform draws `u`.

The latent draws bound to `d` give the state of the observed block at the
end of `y`, and the block continues from it with `ε`.
A feedback block, such as [`INGARCH`](@ref), takes its state from `y`
itself and continues with `ε = nothing`, each draw fed into the next mean.
Each step's observation is the quantile of its observation distribution at
that step's uniform draw, as for `simulate(observed, θ, ε, u)`.

# Arguments
- `d`: an observed model bound to its parameter values and latent draws,
  `observed(θ; latent)`.
- `y`: the observations, as for `logpdf(d, y)`.
- `ε`: the standard draws of the observed block for the steps ahead.
- `u`: one uniform draw in ``(0, 1)`` per step ahead.

# Keyword Arguments
- `input`: the input for the steps ahead, or `nothing`.

# Examples

```jldoctest
using ComposableTimeSeries: observe, link, RandomWalk, forecast
using Distributions: Poisson
counts = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
d = counts((; σ = 0.1); latent = zeros(3))
forecast(d, [1, 0, 2], zeros(2), [0.5, 0.9])

# output

2-element Vector{Int64}:
 1
 2
```
"""
@inline function forecast(
        d::BoundModel{V, <:Observed}, y, ε, u; input = nothing
    ) where {V <: ArrayLikeVariate}
    o = d.model
    _check_fixed(d.operators)
    state = _observed_state(
        o.block, d.θ, _plain(y, "series"), d.latent, d.input, d.history,
        d.operators
    )
    return _simulate_observed(
        o.block, o, d.θ, _plain(ε, "draws"), _plain(u, "uniform draws"),
        _plain(input, "input"), state, d.operators
    )
end

# A kernel that changes over time covers the observed steps, and the forecast
# would read it again from the first of them.
_varies(op) = false
_varies(op::Union{Recurrence, Convolution}) = op.kernel isa TimeVarying
_varies(op::_Residual) = _varies(op.r)
_varies(ops::Union{Tuple, NamedTuple}) = any(_varies, values(ops))
function _check_fixed(operators)
    _varies(operators) && throw(
        ArgumentError(
            "a model with coefficients that change over time cannot be " *
                "forecast: call `simulate` with the coefficients of the " *
                "steps ahead and the recorded state as `history`"
        )
    )
    return nothing
end

@doc raw"""
    forecast([rng], d, y, h::Integer; input = nothing)

One random path of the `h` steps after the series `y` under the bound model
`d`.

It draws the noise from the model's noise distribution, and for a model bound
to a filter also the state at the end of `y`.
For an observed model it draws the noise of the block, then each observation.
`forecast(d, y, zeros(h))` gives the path with no further noise instead.

# Arguments
- `rng`: the random number generator, the default one when left out.
- `d`: a model bound to its parameter values, `model(θ; ...)`.
- `y`: the observed series, as for `logpdf(d, y)`.
- `h`: the number of steps ahead.

# Keyword Arguments
- `input`: the input for the steps ahead, such as covariates, or `nothing`.

# Examples

```jldoctest
using ComposableTimeSeries: AR, forecast
using Random: Xoshiro
d = AR(1)((φ = [0.5], σ = 1.0))
paths = [forecast(Xoshiro(i), d, [1.0, 2.0], 5) for i in 1:100]
length(paths[1])

# output

5
```
"""
@inline function forecast(
        rng::AbstractRNG, d::BoundModel, y, h::Integer; input = nothing
    )
    if d.filter === nothing
        ε = _draws(rng, d.model, d.θ, d.noise, h)
        return _forecast(
            nothing, d.model, d.θ, y, ε, d.input, d.history, d.operators,
            input, nothing, d.cov, d.mean
        )
    end
    ss = statespace(d.model, d.θ)
    ε, ε0 = randn(rng, size(ss.Q, 1), h), randn(rng, size(ss.T, 1))
    return forecast(d, y, ε; input, ε0)
end
@inline function forecast(
        rng::AbstractRNG, d::BoundModel{V, <:Observed}, y, h::Integer;
        input = nothing
    ) where {V <: ArrayLikeVariate}
    block = d.model.block
    ε = _draws(rng, block, d.θ, nothing, h)
    u = V === Multivariate ? rand(rng, h) : rand(rng, _nseries(block), h)
    return forecast(d, y, ε, u; input)
end

# The state of an observed block at the end of the observations: from the
# latent draws, or, for a feedback block, from the observations themselves.
function _observed_state(block, θ, y, latent, input, history, operators)
    latent === nothing && nnoise(block) > 0 &&
        throw(ArgumentError("bind the latent draws, observed(θ; latent)"))
    μ, state = _resume(block, θ, latent, input, history, operators)
    _check_steps(μ, y, "observations")
    return state
end
function _observed_state(
        b::_FeedbackBlock, θ, y, latent, input, history, operators
    )
    latent === nothing || throw(
        ArgumentError("an observed feedback block takes no latent draws")
    )
    return last(_resume(b, θ, nothing, y, history, operators))
end
# Defined for GeneralisedFilters.jl filters by its extension.
function _forecast(filter, model, args...)
    return _needs_generalised_filters("a filter")
end

# The steps of a state-space form from the state `μ + chol(Σ) ε0`, driven
# by the standard draws `ε`, one row per noise term: the state steps by
# `x_t = T x_{t-1} + R Q^{1/2} ε_t` and the output is `Z' x_t`.
function _statespace_forecast(ss, μ, Σ, ε, ε0)
    m = size(ss.T, 1)
    n = size(ss.Q, 1)
    ε isa AbstractMatrix && size(ε, 1) == n || throw(
        DimensionMismatch(
            "the draws need a matrix with $(_rows_text(n)), one per noise " *
                "term of the state-space form"
        )
    )
    x0 = _start(μ, Σ, ε0)
    drive = ss.R * _state_draws(ss.Q, ε)
    r = Recurrence(Pairwise(reshape(ss.T, m, m, 1)))
    x = r(; add = drive, history = x0)
    return _output(ss.Z, x)
end
_state_draws(Q::AbstractMatrix, ε) = psd_sqrt(Q) * ε
function _state_draws(Q, ε)
    _check_noise_steps(Q, size(ε, 2))
    return reduce(hcat, [psd_sqrt(Q[:, :, t]) * ε[:, t] for t in axes(ε, 2)])
end
_check_noise_steps(Q::AbstractMatrix, n) = nothing
function _check_noise_steps(Q, n)
    size(Q, 3) == n || throw(
        DimensionMismatch(
            "the noise scale has $(size(Q, 3)) steps, but the model needs $n"
        )
    )
    return nothing
end
# The starting state as a one-column matrix: the filtered mean, or the
# filtered mean plus a square root of its covariance times `ε0`. The
# square root is EpiAwareADTools' `psd_sqrt`, as the filtered covariance of
# an exactly observed state is singular.
_start(μ, Σ, ::Nothing) = reshape(copy(μ), length(μ), 1)
function _start(μ, Σ, ε0)
    m = length(μ)
    length(ε0) == m ||
        throw(DimensionMismatch("`ε0` needs $m values, one per state"))
    return reshape(μ .+ psd_sqrt(Σ) * ε0, m, 1)
end

_output(Z::AbstractVector, x) = vec(permutedims(Z) * x)
_output(Z::AbstractMatrix, x) = permutedims(Z) * x

# The history that the steps after the series `y` start from. A block without
# noise runs on its input. Any other reads `y` itself: running the block again
# on its innovations would lose an explosive series to rounding.
function _end_state(model, θ, y, input, history, operators)
    nnoise(model) == 0 || return _read_state(
        model, θ, y, input, history, operators
    )
    path, state = _resume(model, θ, nothing, input, history, operators)
    _check_steps(path, y, "series")
    return state
end

function _read_state(block, θ, y, input, history, operators)
    h = _history(block, y, history)
    return _read_history(operators.forward, operators.inverse, y, h)
end
# The history that an operator with output `y` carries on from, as
# `_forward_resume` gives it: its last outputs, or its last inputs.
_read_history(::Recurrence, inverse, y, history) = _last(y, history)
_read_history(::_Map, inverse, y, history) = history
function _read_history(forward, inverse, y, history)
    return _last(_invert(inverse, y, history), history)
end

function _invert(inverse, y, history)
    x, lj = _inverse(inverse, y, history)
    return _in_range(x, lj)
end

function _read_state(c::Chain, θ, y, input, history, operators)
    _check_inverse(c)
    hs = _histories(c, history)
    rest = Base.tail(c.blocks)
    h = map((b, hk) -> _history(b, y, hk), rest, Base.tail(hs))
    (; forward, inverse) = operators
    x, hr = _read_histories(Base.tail(forward), Base.tail(inverse), y, h)
    h1 = _read_state(
        first(c.blocks), θ, x, input, first(hs), _first_operators(c, operators)
    )
    return (h1, hr...)
end
# Also the input of the first operator, the output of the block before it.
_read_histories(::Tuple{}, ::Tuple{}, y, ::Tuple{}) = (y, ())
function _read_histories(forward, inverse, y, history)
    x, hs = _read_histories(
        Base.tail(forward), Base.tail(inverse), y, Base.tail(history)
    )
    f, g, h = first(forward), first(inverse), first(history)
    return _invert(g, x, h), (_read_history(f, g, x, h), hs...)
end

function _read_state(r::Replicate, θ, y, input, history, operators)
    return _read_state(
        r.block, θ, _rows(r, y), input, _check_history(r, history), operators
    )
end
function _read_state(r::Regression, θ, y, input, history, operators)
    hb, hc = _split(history)
    η = _remove_effect(r, y, input, hc, operators)
    sb = _read_state(r.block, θ, η, nothing, hb, _errors(operators))
    return sb, _last(input, _history(r.covariates, input, hc))
end
function _read_state(b::_VectorBlock, θ, y, input, history, operators)
    _check_vector_rows(b, y, "series")
    _check_vector_rows(b, history, "history")
    h = _history(b, y, history)
    return _read_history(operators.forward, operators.inverse, y, h)
end
_read_state(b::ETS, θ, y, input, history, operators) =
    last(_forward_resume(_filter_drive(b, y, input, history, operators)...))
# These have no inverse, and `_innovations` says so.
function _read_state(b::Union{Sum, Loaded, _StateBlock}, θ, y, args...)
    return _innovations(b, θ, y, args...)
end

@doc raw"""
    ETS(error, trend, season; period = 0)

An exponential smoothing model in innovations state-space form, with a
single noise term that drives both the output and the states,

```math
y_t = w' x_{t-1} + \epsilon_t, \quad x_t = F x_{t-1} + g \epsilon_t,
```

with ``\epsilon_t \sim N(0, \sigma^2)`` by default.
The state ``x_t`` holds the level ``\ell_t``, the slope ``b_t`` when
there is a trend, and the last `period` seasonal terms
``s_t, \dots, s_{t - m + 1}`` when there is a season, so that

```math
\begin{aligned}
y_t &= \ell_{t-1} + \phi b_{t-1} + s_{t-m} + \epsilon_t, \\
\ell_t &= \ell_{t-1} + \phi b_{t-1} + \alpha \epsilon_t, \\
b_t &= \phi b_{t-1} + \beta \epsilon_t, \\
s_t &= s_{t-m} + \gamma \epsilon_t.
\end{aligned}
```

The codes follow the ETS naming.
`error` must be `:A`, as only additive errors are supported.
`trend` is `:N` (none), `:A` (additive, ``\phi = 1``) or `:Ad` (damped).
`season` is `:N` (none) or `:A` (additive, with `period` at least 2).

It has an inverse, so `logpdf(model(θ), y)` gives its likelihood.
The draws and output are vectors; the history is the state before the
first step, a `k × 1` matrix with `k` states.
The likelihood is conditional on that state, which is zero unless
`history` is given, so centre the series or pass a history that starts the
level near the first value.
It cannot be replicated.
[`statespace`](@ref) gives its arrays, with the noise as an extra first
state.

Parameters: `α`, then `β` with a trend, `φ` with a damped trend and `γ`
with a season, each in ``(0, 1)``, and `σ` positive.
The usual extra limits, such as ``\beta < \alpha``, are not imposed.
The type is `ETS{trend, season}`: the error code, always `:A`, is not part
of it.

# Examples

```jldoctest
using ComposableTimeSeries: ETS, simulate
simulate(ETS(:A, :A, :N), (α = 0.5, β = 0.5, σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 1.0
 1.5
```
"""
struct ETS{T, S} <: AbstractBlock
    period::Int
end

function ETS(error::Symbol, trend::Symbol, season::Symbol; period::Integer = 0)
    error === :A || throw(
        ArgumentError(
            "only additive errors are supported; multiplicative forms are " *
                "tracked in ComposableTimeSeries.jl#6"
        )
    )
    trend in (:N, :A, :Ad) ||
        throw(ArgumentError("the trend must be :N, :A or :Ad"))
    season in (:N, :A) || throw(
        ArgumentError(
            "the season must be :N or :A; multiplicative seasons are " *
                "tracked in ComposableTimeSeries.jl#6"
        )
    )
    if season === :A
        period >= 2 ||
            throw(ArgumentError("a seasonal period must be at least 2"))
    else
        period == 0 ||
            throw(ArgumentError("a period needs a seasonal component"))
    end
    return ETS{trend, season}(Int(period))
end

_trend_parameters(::ETS{:N}) = (;)
_trend_parameters(::ETS{:A}) = (; β = as𝕀)
_trend_parameters(::ETS{:Ad}) = (β = as𝕀, φ = as𝕀)
_season_parameters(::ETS{T, :N}) where {T} = (;)
_season_parameters(::ETS{T, :A}) where {T} = (; γ = as𝕀)
function parameters(b::ETS)
    return merge(
        (; α = as𝕀), _trend_parameters(b), _season_parameters(b),
        (; σ = asℝ₊)
    )
end
nstate(::ETS) = 1
nnoise(::ETS) = 1
noise_scale(::ETS, θ) = θ.σ
_noise_model(::ETS) = _normal_noise
_default_noise(::ETS) = _normal_noise
_vector_state(::ETS) = true

_ntrend(::ETS{:N}) = 0
_ntrend(::ETS) = 1
_damping(::ETS{:Ad}, θ) = θ.φ
_damping(::ETS, θ) = one(θ.α)
_slope_gain(::ETS{:N}, θ) = zero(θ.α)
_slope_gain(::ETS, θ) = θ.β
_season_gain(::ETS{T, :N}, θ) where {T} = zero(θ.α)
_season_gain(::ETS{T, :A}, θ) where {T} = θ.γ

# The transition `F`, gain `g` and observation `w` of the state
# (level, slope, seasonal terms from newest to oldest), built element by
# element from the state layout.
function _ets_arrays(b::ETS, θ)
    k = _last_state(b)
    φ = _damping(b, θ)
    F = [_ets_transition(b, φ, i, j) for i in 1:k, j in 1:k]
    g = [_ets_gain(b, θ, i) for i in 1:k]
    w = [_ets_observation(b, φ, j) for j in 1:k]
    return F, g, w
end

_has_trend(b::ETS) = _ntrend(b) == 1
_first_season(b::ETS) = 2 + _ntrend(b)
_last_state(b::ETS) = 1 + _ntrend(b) + b.period

function _ets_transition(b::ETS, φ, i, j)
    o, z = one(φ), zero(φ)
    i == 1 && return j == 1 ? o : (_has_trend(b) && j == 2 ? φ : z)
    _has_trend(b) && i == 2 && return j == 2 ? φ : z
    i == _first_season(b) && return j == _last_state(b) ? o : z
    return j == i - 1 ? o : z
end

function _ets_gain(b::ETS, θ, i)
    i == 1 && return θ.α
    _has_trend(b) && i == 2 && return _slope_gain(b, θ)
    b.period > 0 && i == _first_season(b) && return _season_gain(b, θ)
    return zero(θ.α)
end

function _ets_observation(b::ETS, φ, j)
    o, z = one(φ), zero(φ)
    j == 1 && return o
    _has_trend(b) && j == 2 && return φ
    b.period > 0 && j == _last_state(b) && return o
    return z
end

function build(b::ETS, θ)
    F, g, w = _ets_arrays(b, θ)
    k = length(g)
    D = F - g * permutedims(w)
    # Each direction carries the gain and observation it projects with.
    return (
        forward = (
            states = Recurrence(Pairwise(reshape(F, k, k, 1))),
            gain = g, observation = w,
        ),
        inverse = (
            states = Recurrence(Pairwise(reshape(D, k, k, 1))),
            gain = g, observation = w,
        ),
    )
end

# The model takes no input, and its history is a matrix with one row per
# state.
function _check_ets(b::ETS, input, history)
    input === nothing ||
        throw(ArgumentError("an exponential smoothing model takes no input"))
    k = _last_state(b)
    history === nothing ||
        history isa AbstractMatrix && size(history, 1) == k || throw(
        ArgumentError(
            "the history needs a matrix with $(_rows_text(k)), one per state"
        )
    )
    return nothing
end

function _check_series(x, what)
    x isa AbstractVector ||
        throw(ArgumentError("$what of one series need a vector"))
    return nothing
end

# `w' x_{t-1}` for each step, with the history as the state before the first.
function _observe_previous(w, x, history)
    previous = hcat(history, x[:, 1:(end - 1)])
    return vec(permutedims(w) * previous)
end

# The noise, the drive of the states and their history.
function _ets_drive(b::ETS, θ, ε, input, history, operators)
    _check_ets(b, input, history)
    ε === nothing &&
        throw(ArgumentError("an exponential smoothing model needs draws"))
    _check_series(ε, "the draws")
    e = _noise(b, θ, ε)
    drive = operators.forward.gain .* permutedims(e)
    return e, drive, _history(b, drive, history)
end

function _simulate(b::ETS, θ, ε, input, history, operators)
    e, drive, h = _ets_drive(b, θ, ε, input, history, operators)
    op = operators.forward
    x = _forward(op.states, drive, h)
    return _observe_previous(op.observation, x, h) .+ e
end
function _resume(b::ETS, θ, ε, input, history, operators)
    e, drive, h = _ets_drive(b, θ, ε, input, history, operators)
    op = operators.forward
    x, state = _forward_resume(op.states, drive, h)
    return _observe_previous(op.observation, x, h) .+ e, state
end

function _innovations(b::ETS, θ, y, input, history, operators)
    _check_ets(b, input, history)
    _check_series(y, "the data")
    op = operators.inverse
    # A broadcast rather than a matrix product: Enzyme needs runtime
    # activity for the product of the gain with constant data.
    drive = op.gain .* permutedims(y)
    h = _history(b, drive, history)
    x = _forward(op.states, drive, h)
    return y .- _observe_previous(op.observation, x, h), false
end

# The state space form adds the noise as a first state, so that the
# output is a function of the current state: `z' x_t` holds the level
# and newest seasonal term, and `z' F = w'`.
function statespace(b::ETS, θ)
    F, g, w = _ets_arrays(b, θ)
    k = length(g)
    z = [Int(j == 1 || (b.period > 0 && j == _first_season(b))) for j in 1:k]
    T = _blockdiag(fill(zero(eltype(F)), 1, 1), F)
    R = reshape(vcat(one(eltype(g)) - sum(z .* g), g), k + 1, 1)
    return (T = T, R = R, Q = fill(θ.σ^2, 1, 1), Z = vcat(1, z))
end

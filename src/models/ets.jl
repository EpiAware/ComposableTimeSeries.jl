@doc raw"""
    ETS(error, trend, season; period = 0)

An exponential smoothing model in innovations state-space form, with a
single noise term that drives both the output and the states,

```math
y_t = w' x_{t-1} + \epsilon_t, \quad x_t = F x_{t-1} + g \epsilon_t,
```

with ``\epsilon_t \sim N(0, \sigma^2)`` by default.
The state ``x_t`` holds the level ``\ell_t``, the slope ``b_t`` when
there is a trend, and the last ``m`` seasonal terms
``s_t, \dots, s_{t - m + 1}`` when there is a season, with ``m`` equal to
`period`, so that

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
The draws and output are vectors.
The history is a matrix with a row for each of the level, slope and seasonal
term that the model has, and a column for each of the last `period` steps,
oldest first, or one column without a season.
Only the seasonal term is read from the columns before the last.
The likelihood is conditional on the history, which is zero unless given, so
centre the series or pass a history that starts the level near the first value.
It cannot be replicated.
[`statespace`](@ref) gives its arrays, with the noise as an extra first
state.

Parameters: `α`, then `β` with a trend, `φ` with a damped trend and `γ`
with a season, each in ``(0, 1)``, and `σ` positive.
The usual extra limits, such as ``\beta < \alpha``, are not imposed.

# Arguments
- `error`, `trend`, `season`: the ETS codes above.

# Keyword Arguments
- `period`: the length of the season, given only with a season.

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
        ArgumentError("only additive errors are supported")
    )
    trend in (:N, :A, :Ad) ||
        throw(ArgumentError("the trend must be :N, :A or :Ad"))
    season in (:N, :A) || throw(
        ArgumentError(
            "the season must be :N or :A; only additive seasons are supported"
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
function parameter_space(b::ETS)
    return merge(
        (; α = as𝕀), _trend_parameters(b), _season_parameters(b),
        (; σ = asℝ₊)
    )
end
nhistory(b::ETS) = max(b.period, 1)
nnoise(::ETS) = 1
noise_scale(::ETS, θ) = θ.σ
_vector_state(::ETS) = true

_ntrend(::ETS{:N}) = 0
_ntrend(::ETS) = 1
_damping(::ETS{:Ad}, θ) = θ.φ
_damping(::ETS, θ) = one(θ.α)

# The components: the level, the slope with a trend and the seasonal term with a
# season.
_has_season(::ETS{T, S}) where {T, S} = S === :A
_ncomponents(b::ETS) = 1 + _ntrend(b) + _has_season(b)

# Each component reads those of the step before through `F`, and the seasonal
# term also itself one season before, through `S`. The output reads the step
# before with weights `w` and the seasonal term of one season before, and `g` is
# the gain of the noise.
function _ets_arrays(b::ETS, θ)
    k = _ncomponents(b)
    φ = _damping(b, θ)
    o, z = one(φ), zero(φ)
    trend = _ntrend(b) == 1
    w = [i == 1 ? o : (trend && i == 2 ? φ : z) for i in 1:k]
    F = [i == 1 ? w[j] : (trend && i == j == 2 ? φ : z) for i in 1:k, j in 1:k]
    S = [_has_season(b) && i == j == k ? o : z for i in 1:k, j in 1:k]
    return F, S, w, collect(_gains(b, θ))
end
_gains(::ETS{:N, :N}, θ) = (θ.α,)
_gains(::ETS{:N, :A}, θ) = (θ.α, θ.γ)
_gains(::ETS{<:Any, :N}, θ) = (θ.α, θ.β)
_gains(::ETS{<:Any, :A}, θ) = (θ.α, θ.β, θ.γ)

# The recurrence with couplings `A` at lag 1 and `B` at one season. It reads
# those lags alone, so a step costs the same whatever the period.
_ets_recurrence(b::ETS{<:Any, :N}, A, B) =
    Recurrence(Pairwise(reshape(A, size(A)..., 1)))
_ets_recurrence(b::ETS{<:Any, :A}, A, B) =
    Recurrence(Lags([1, b.period], Pairwise(cat(A, B; dims = 3))))

function build(b::ETS, θ)
    F, S, w, g = _ets_arrays(b, θ)
    # Without the noise, the components follow from the output: the noise is
    # the output less what it reads.
    A = F .- g .* permutedims(w)
    B = S .- g .* permutedims(S[end, :])
    # Each direction carries the gain and weights it projects with.
    return (
        forward = (
            states = _ets_recurrence(b, F, S), gain = g, observation = w,
        ),
        inverse = (
            states = _ets_recurrence(b, A, B), gain = g, observation = w,
        ),
    )
end

# The model takes no input, and its history has one row per component.
function _check_ets(b::ETS, input, history)
    input === nothing ||
        throw(ArgumentError("an exponential smoothing model takes no input"))
    k = _ncomponents(b)
    history === nothing ||
        history isa AbstractMatrix && size(history, 1) == k || throw(
        DimensionMismatch(
            "the history needs a matrix with $(_rows_text(k)), one per " *
                "component"
        )
    )
    return nothing
end

# What the output reads at each step: the step before, and the seasonal term one
# season before. ReverseDiff cannot join a constant history with `hcat`.
function _observe_previous(b::ETS, w, x, history)
    past = cat(history, x; dims = 2)
    T, p = size(x, 2), size(history, 2)
    y = vec(permutedims(w) * past[:, p:(p + T - 1)])
    return _has_season(b) ? y .+ past[end, 1:T] : y
end

# The noise, the drive of the states and their history, inline as `_history` is.
@inline function _ets_drive(b::ETS, θ, ε, input, history, operators)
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
    return _observe_previous(b, op.observation, x, h) .+ e
end
function _resume(b::ETS, θ, ε, input, history, operators)
    e, drive, h = _ets_drive(b, θ, ε, input, history, operators)
    op = operators.forward
    x, state = _forward_resume(op.states, drive, h)
    return _observe_previous(b, op.observation, x, h) .+ e, state
end

# The recurrence that gives the states from the series, its drive and history,
# inline as `_history` is.
@inline function _filter_drive(b::ETS, y, input, history, operators)
    _check_ets(b, input, history)
    _check_series(y, "the data")
    op = operators.inverse
    # Enzyme needs runtime activity for a matrix product of the gain with
    # constant data, so this is a broadcast.
    drive = op.gain .* permutedims(y)
    return op.states, drive, _history(b, drive, history)
end
function _innovations(b::ETS, θ, y, input, history, operators)
    states, drive, h = _filter_drive(b, y, input, history, operators)
    x = _forward(states, drive, h)
    w = operators.inverse.observation
    return y .- _observe_previous(b, w, x, h), false
end

# The state-space form has the noise as its first state, so that the output is a
# function of the current state, then the level, the slope and the last `period`
# seasonal terms, newest first.
function statespace(b::ETS, θ)
    φ = _damping(b, θ)
    season = 2 + _ntrend(b)
    k = season - 1 + b.period
    F = [_ets_transition(b, φ, i, j, season, k) for i in 1:k, j in 1:k]
    gains = collect(_gains(b, θ))
    g = [i <= length(gains) ? gains[i] : zero(eltype(gains)) for i in 1:k]
    z = [Int(j == 1 || (_has_season(b) && j == season)) for j in 1:k]
    T = _blockdiag(fill(zero(eltype(F)), 1, 1), F)
    R = reshape(vcat(one(eltype(g)) - sum(z .* g), g), k + 1, 1)
    return (T = T, R = R, Q = fill(_check_scale(θ.σ)^2, 1, 1), Z = vcat(1, z))
end
# Seasonal terms shift down by one step, and the newest reads the oldest.
function _ets_transition(b::ETS, φ, i, j, season, k)
    o, z = one(φ), zero(φ)
    i < season && return j == i == 1 ? o : (j == 2 && season == 3 ? φ : z)
    return j == (i == season ? k : i - 1) ? o : z
end

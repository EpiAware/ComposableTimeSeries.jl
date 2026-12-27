# A block whose input is the observed series, so that an observed model of
# it feeds each observation back into the mean of the next.
# The mean on the scale of its recurrence is
#
#     m_t = ω + Σ_i α_i f(y_{t-i}) + Σ_j β_j m_{t-j},
#
# a `Convolution` of the past observations, through the feed map `f`,
# then a `Recurrence` on the mean; the output is `g(m_t)` for the mean map
# `g`.
# Each block gives `_feed` and `_unfeed`, the maps `f` and `g`.
abstract type _FeedbackBlock <: AbstractBlock end

_runs_operators(::_FeedbackBlock) = false
_feeds_back(::_FeedbackBlock) = true
nhistory(b::_FeedbackBlock) = (input = b.p, output = b.q)

function build(b::_FeedbackBlock, θ)
    α = _check_length(θ.α, b.p, "α")
    β = _check_length(_given(θ, Val(:β), 0), b.q, "β")
    # The convolution weights lag 0 by zero, so it reads past values only.
    return (
        forward = (
            input = Convolution(vcat(zero(eltype(α)), α)),
            output = Recurrence(β), intercept = θ.ω,
        ),
        inverse = nothing,
    )
end

function _check_feedback_order(p, q)
    p >= 1 || throw(
        ArgumentError("a feedback block needs at least one lag of its input")
    )
    return _order(p), _order(q)
end

function _check_feedback(b::_FeedbackBlock, ε, input)
    ε === nothing || throw(
        ArgumentError("a feedback block has no noise: pass `nothing`")
    )
    input === nothing && throw(
        ArgumentError("a feedback block needs the observed series as input")
    )
    _check_series(input, "the observations")
    return nothing
end

# The history is the last `p` observations and the last `q` values of the
# recurrence, of type `T`; zeros when none is given.
function _feedback_history(b::_FeedbackBlock, x, T, ::Nothing)
    return (
        input = fill!(similar(x, b.p), 0),
        output = fill!(similar(x, T, b.q), 0),
    )
end
# Copied inline for Enzyme, as in `_history`.
@inline function _feedback_history(b::_FeedbackBlock, x, T, history)
    _check_feedback_history(b, history)
    return map(copy, history)
end

function _check_feedback_history(b::_FeedbackBlock, history::NamedTuple)
    _check_keys(history, (:input, :output), "the history")
    _check_length(history.input, b.p, "history.input")
    _check_length(history.output, b.q, "history.output")
    return nothing
end
function _check_feedback_history(b::_FeedbackBlock, history)
    throw(
        ArgumentError(
            "the history of a feedback block is a named tuple " *
                "`(; input, output)`"
        )
    )
end

# The past observations through the feed map, plus the intercept: the
# drive of the recurrence. It returns the history too, so is inline as
# `_history` is.
@inline function _feedback_drive(b::_FeedbackBlock, operators, input, history)
    ops = operators.forward
    f = _feed(b)
    x = f.(input)
    T = promote_type(eltype(x), typeof(ops.intercept))
    h = _feedback_history(b, x, T, history)
    drive = _run(ops.input, x, f.(h.input)) .+ ops.intercept
    return drive, h
end

function _simulate(b::_FeedbackBlock, θ, ε, input, history, operators)
    _check_feedback(b, ε, input)
    drive, h = _feedback_drive(b, operators, input, history)
    return _unfeed(b).(_run(operators.forward.output, drive, h.output))
end

function _resume(b::_FeedbackBlock, θ, ε, input, history, operators)
    _check_feedback(b, ε, input)
    drive, h = _feedback_drive(b, operators, input, history)
    m, output = _forward_resume(operators.forward.output, drive, h.output)
    return _unfeed(b).(m), (input = _last(input, h.input), output)
end

function _innovations(b::_FeedbackBlock, θ, y, input, history, operators)
    throw(
        ArgumentError(
            "a feedback block has no noise; score its observations with " *
                "observe(block, obs)"
        )
    )
end

# == observations fed back ==

# The mean of an observed feedback block follows the observations
# themselves, not latent draws.
function _observed_mean(
        b::_FeedbackBlock, θ, y, latent, input, history, operators
    )
    latent === nothing || throw(
        ArgumentError("an observed feedback block takes no latent draws")
    )
    input === nothing || throw(
        ArgumentError(
            "an observed feedback block takes its input from the observations"
        )
    )
    return _simulate(b, θ, nothing, y, history, operators)
end

# A step that sets the second of the two values, the fed observation, from
# the first, the mean on the scale of the recurrence, and the uniform draw
# at that time.
struct _Draw{F, U}
    draw::F
    u::U
end
ComposableRecurrences.blocks(::_Draw) = (2, 0)
function ComposableRecurrences.step(::_Draw, θ, v, s)
    m = first(v)
    return (m, oftype(m, θ.draw(m, θ.u))), s
end

# The observation at a step with mean `m` on the scale of the recurrence and
# uniform draw `u`.
function _observation_draw(b::_FeedbackBlock, obs, θ, m, u)
    return quantile(obs(_unfeed(b)(m), θ), u)
end

# The weight of value `j` in value `i` at lag `l` of the coupled recurrence
# over the mean and the fed observation.
function _feedback_weight(α, β, i, j, l)
    z = zero(promote_type(eltype(α), eltype(β)))
    i == 1 || return z
    j == 1 && return l <= length(β) ? β[l] : z
    return l <= length(α) ? α[l] : z
end

# The last `n` values of `x`, with zeros before it when it is shorter.
_pad(x, n) = vcat(fill!(similar(x, n - length(x)), 0), x)

# Observations drawn from the uniform draws `u`, each fed back into the
# mean of the next, as one recurrence over the mean and the fed
# observation.
function _simulate_observed(
        b::_FeedbackBlock, o, θ, ε, u, input, history, operators
    )
    _check_series(u, "the uniform draws")
    ε === nothing || throw(
        ArgumentError("an observed feedback block takes no latent draws")
    )
    input === nothing || throw(
        ArgumentError("an observed feedback block takes no input")
    )
    obs = o.obs
    α, β, ω = θ.α, _given(θ, Val(:β), 0), θ.ω
    L = max(b.p, b.q)
    K = [_feedback_weight(α, β, i, j, l) for i in 1:2, j in 1:2, l in 1:L]
    T = promote_type(eltype(K), typeof(ω))
    n = length(u)
    drive = vcat(fill(T(ω), 1, n), zeros(T, 1, n))
    f = _feed(b)
    h = _feedback_history(b, u, T, history)
    start = permutedims(
        hcat(_pad(T.(h.output), L), _pad(T.(f.(h.input)), L))
    )
    draw = (m, v) -> f(_observation_draw(b, obs, θ, m, v))
    step = _Draw(draw, TimeVarying(u))
    r = Recurrence(Pairwise(K); modifiers = (step,))
    m = r(; add = drive, history = start)[1, :]
    return map((mt, ut) -> _observation_draw(b, obs, θ, mt, ut), m, u)
end

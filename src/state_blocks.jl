# A block whose state is a vector, stepped by one coupled recurrence over
# the states; its output is `Z` times the state. By default each state has
# its own noise term, scaled by `noise_scale`; a block with other state
# noise sets `nnoise` and `_noise_to_states`. With more noise terms than outputs
# it has no inverse.
abstract type _StateBlock <: AbstractBlock end

nstate(::_StateBlock) = 1
_vector_state(::_StateBlock) = true
_nstates(b::_StateBlock) = length(_observation(b))
nnoise(b::_StateBlock) = _nstates(b)
_noise_to_states(b::_StateBlock, θ, ε) = _noise(b, θ, ε)
function build(b::_StateBlock, θ)
    T = _transition(b, θ)
    m = size(T, 1)
    kernel = Pairwise(reshape(T, m, m, 1))
    return (forward = Recurrence(kernel), inverse = nothing)
end

# The noise of each state and the states' history.
function _state_noise(b::_StateBlock, θ, ε, input, history)
    input === nothing || throw(
        ArgumentError("a block with a vector state takes no input")
    )
    ε === nothing && throw(
        ArgumentError("a block with a vector state needs draws")
    )
    per = nnoise(b) == _nstates(b) ? "state" : "noise term"
    _check_states(ε, nnoise(b), "the draws", per)
    history === nothing ||
        _check_states(history, _nstates(b), "the history")
    u = _noise_to_states(b, θ, ε)
    return u, _history(b, u, history)
end

function _simulate(b::_StateBlock, θ, ε, input, history, operators)
    u, h = _state_noise(b, θ, ε, input, history)
    states = _forward(operators.forward, u, h)
    return vec(permutedims(_observation(b)) * states)
end
function _resume(b::_StateBlock, θ, ε, input, history, operators)
    u, h = _state_noise(b, θ, ε, input, history)
    states, state = _forward_resume(operators.forward, u, h)
    return vec(permutedims(_observation(b)) * states), state
end

# The draws and history of a block with a vector state are matrices with
# one row per state.
function _check_states(x, m, what, per = "state")
    x isa AbstractMatrix && size(x, 1) == m || throw(
        ArgumentError(
            "expected a matrix with $(_rows_text(m)), one per $per, " *
                "for $what"
        )
    )
    return nothing
end

const _MORE_NOISE = "a block with more noise terms than outputs"
function _innovations(::_StateBlock, θ, y, input, history, operators)
    return _needs_kalman(_MORE_NOISE)
end
_noise_model(::_StateBlock) = _needs_kalman(_MORE_NOISE)

function statespace(b::_StateBlock, θ)
    T = _transition(b, θ)
    σ = noise_scale(b, θ)
    m = size(T, 1)
    R = Matrix{eltype(T)}(I, m, m)
    return (T = T, R = R, Q = Diagonal(σ .^ 2) * R, Z = _observation(b))
end

@doc raw"""
    IntegratedRandomWalk(k)

An integrated random walk of order `k`: `k` states, each the running sum
of the next, with noise on the last,

```math
x_{i,t} = x_{i,t-1} + x_{i+1,t-1}, \quad i < k, \qquad
x_{k,t} = x_{k,t-1} + \sigma \epsilon_t,
```

with output ``x_{1,t}``.
Order 1 is a random walk, and order 2 is the discrete prior of a cubic
smoothing spline.
The draws are a `1 × T` matrix; the history is the states before the
first step, a `k × 1` matrix.
Its likelihood needs a filter: `model(θ; filter = KalmanFilter(), cov)`
with GeneralisedFilters.jl loaded.

Parameters: `σ` positive.

# Arguments
- `k`: the order, at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: IntegratedRandomWalk, simulate
simulate(IntegratedRandomWalk(2), (; σ = 1.0), [1.0 0.0 0.0 0.0])

# output

4-element Vector{Float64}:
 0.0
 1.0
 2.0
 3.0
```
"""
struct IntegratedRandomWalk <: _StateBlock
    k::Int
    function IntegratedRandomWalk(k::Integer)
        k >= 1 || throw(ArgumentError("the order must be at least 1, got $k"))
        return new(Int(k))
    end
end

parameters(::IntegratedRandomWalk) = (; σ = asℝ₊)
noise_scale(::IntegratedRandomWalk, θ) = θ.σ
nnoise(::IntegratedRandomWalk) = 1
_observation(b::IntegratedRandomWalk) = [i == 1 ? 1 : 0 for i in 1:(b.k)]
function _transition(b::IntegratedRandomWalk, θ)
    o, z = one(θ.σ), zero(θ.σ)
    return [j == i || j == i + 1 ? o : z for i in 1:(b.k), j in 1:(b.k)]
end

# The noise enters the last state only, through a `k × 1` loading.
function _noise_to_states(b::IntegratedRandomWalk, θ, ε)
    return _last_state(b) * _noise(b, θ, ε)
end
function _last_state(b::IntegratedRandomWalk)
    return [i == b.k ? 1 : 0 for i in 1:(b.k), _ in 1:1]
end

const _IRW = "an integrated random walk"
function _innovations(::IntegratedRandomWalk, θ, y, input, history, operators)
    return _needs_kalman(_IRW)
end
_noise_model(::IntegratedRandomWalk) = _needs_kalman(_IRW)

function statespace(b::IntegratedRandomWalk, θ)
    T = _transition(b, θ)
    R = reshape([i == b.k ? one(θ.σ) : zero(θ.σ) for i in 1:(b.k)], b.k, 1)
    return (T = T, R = R, Q = fill(θ.σ^2, 1, 1), Z = _observation(b))
end

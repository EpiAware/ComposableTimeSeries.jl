@doc raw"""
    RandomWalk()

A random walk:

```math
y_t = y_{t-1} + u_t,
```

where ``u_t`` is the input plus ``\sigma \epsilon_t``.

Parameters: `σ` positive.
The history is the last output.

# Examples

```jldoctest
using ComposableTimeSeries: RandomWalk, simulate
simulate(RandomWalk(), (; σ = 2.0), [1.0, -1.0]; history = [5.0])

# output

2-element Vector{Float64}:
 7.0
 5.0
```
"""
struct RandomWalk <: AbstractBlock end

parameter_space(::RandomWalk) = (; σ = asℝ₊)
nhistory(::RandomWalk) = 1
nnoise(::RandomWalk) = 1
noise_scale(::RandomWalk, θ) = θ.σ

function build(::RandomWalk, θ)
    return (forward = Recurrence([1]), inverse = Convolution([1, -1]))
end

statespace(::RandomWalk, θ) = _scalar_statespace(fill(one(θ.σ), 1, 1), θ.σ)

@doc raw"""
    AR(p; noise = true)

An autoregression of order `p`:

```math
y_t = \sum_{l=1}^{p} \phi_l y_{t-l} + u_t,
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `φ`, a vector of length `p` on the real line, and, with noise,
`σ` positive.
The history is the last `p` outputs.

# Examples

```jldoctest
using ComposableTimeSeries: AR, parameters
keys(parameters(AR(2)))

# output

(:φ, :σ)
```
"""
struct AR{N} <: AbstractBlock
    p::Int
end
AR(p::Integer; noise::Bool = true) = AR{noise}(p)

@doc raw"""
    MA(q; noise = true)

A moving average of order `q`:

```math
y_t = u_t + \sum_{l=1}^{q} \theta_l u_{t-l},
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `θ`, a vector of length `q` on the real line, and, with noise,
`σ` positive.
The history is the last `q` values of ``u``.

# Examples

```jldoctest
using ComposableTimeSeries: MA, simulate
simulate(MA(1), (θ = [0.5], σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 0.5
 0.0
```
"""
struct MA{N} <: AbstractBlock
    q::Int
end
MA(q::Integer; noise::Bool = true) = MA{noise}(q)

@doc raw"""
    Difference(d)

Differencing of order `d`, with no parameters and no noise.

The forward operator sums its input `d` times, and the inverse operator
differences its output `d` times:

```math
(1 - B)^d y_t = u_t,
```

where ``B`` is the backshift operator.
The history is the last `d` outputs.

# Examples

```jldoctest
using ComposableTimeSeries: Difference, simulate
simulate(Difference(1), (;), nothing; input = [1.0, 2.0, 3.0])

# output

3-element Vector{Float64}:
 1.0
 3.0
 6.0
```
"""
struct Difference <: AbstractBlock
    d::Int
end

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

const _Noisy = Union{AR{true}, MA{true}, RandomWalk}

parameters(b::AR{false}) = (; φ = as(Vector, asℝ, b.p))
parameters(b::AR{true}) = (; φ = as(Vector, asℝ, b.p), σ = asℝ₊)
parameters(b::MA{false}) = (; θ = as(Vector, asℝ, b.q))
parameters(b::MA{true}) = (; θ = as(Vector, asℝ, b.q), σ = asℝ₊)
parameters(::Difference) = (;)
parameters(::RandomWalk) = (; σ = asℝ₊)

nstate(b::AR) = b.p
nstate(b::MA) = b.q
nstate(b::Difference) = b.d
nstate(::RandomWalk) = 1

nnoise(::AbstractBlock) = 0
nnoise(::_Noisy) = 1

_scale(::_Noisy, θ) = θ.σ

function build(::AR, θ)
    return (
        forward = Recurrence(θ.φ),
        inverse = Convolution(vcat(one(eltype(θ.φ)), -θ.φ)),
    )
end

function build(::MA, θ)
    return (
        forward = Convolution(vcat(one(eltype(θ.θ)), θ.θ)),
        inverse = Recurrence(-θ.θ),
    )
end

function build(b::Difference, θ)
    c = [(-1)^k * binomial(b.d, k) for k in 0:(b.d)] .* 1.0
    return (forward = Recurrence(-c[2:end]), inverse = Convolution(c))
end

function build(::RandomWalk, θ)
    return (forward = Recurrence([1.0]), inverse = Convolution([1.0, -1.0]))
end

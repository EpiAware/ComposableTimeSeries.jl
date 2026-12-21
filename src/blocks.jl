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
The order `p` is at least 0; with `p = 0` the input passes through.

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
AR(p::Integer; noise::Bool = true) = AR{noise}(_order(p))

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
The order `q` is at least 0; with `q = 0` the input passes through.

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
MA(q::Integer; noise::Bool = true) = MA{noise}(_order(q))

@doc raw"""
    SeasonalAR(P, s; noise = true)

A seasonal autoregression of order `P` and period `s`:

```math
y_t = \sum_{k=1}^{P} \Phi_k y_{t-ks} + u_t,
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `Φ`, a vector of length `P` on the real line, and, with noise,
`σ` positive.
The history is the last `P s` outputs.
The order `P` is at least 0 and the period `s` at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalAR, simulate
simulate(SeasonalAR(1, 2), (Φ = [0.5], σ = 1.0), [1.0, 1.0, 0.0, 0.0])

# output

4-element Vector{Float64}:
 1.0
 1.0
 0.5
 0.5
```
"""
struct SeasonalAR{N} <: AbstractBlock
    P::Int
    s::Int
end
function SeasonalAR(P::Integer, s::Integer; noise::Bool = true)
    return SeasonalAR{noise}(_order(P), _period(s))
end

@doc raw"""
    SeasonalMA(Q, s; noise = true)

A seasonal moving average of order `Q` and period `s`:

```math
y_t = u_t + \sum_{k=1}^{Q} \Theta_k u_{t-ks},
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `Θ`, a vector of length `Q` on the real line, and, with noise,
`σ` positive.
The history is the last `Q s` values of ``u``.
The order `Q` is at least 0 and the period `s` at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalMA, simulate
simulate(SeasonalMA(1, 2), (Θ = [0.5], σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 0.0
 0.5
```
"""
struct SeasonalMA{N} <: AbstractBlock
    Q::Int
    s::Int
end
function SeasonalMA(Q::Integer, s::Integer; noise::Bool = true)
    return SeasonalMA{noise}(_order(Q), _period(s))
end

@doc raw"""
    Difference(d; period = 1)

Differencing of order `d` at lag `period`, with no parameters and no noise.

The forward operator sums its input `d` times at that lag, and the inverse
operator differences its output `d` times:

```math
(1 - B^s)^d y_t = u_t,
```

where ``B`` is the backshift operator and ``s`` the period.
The history is the last `d s` outputs.
The order `d` is at least 0, with `d = 0` passing the input through, and
the period at least 1.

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
    period::Int
    function Difference(d::Integer; period::Integer = 1)
        return new(_order(d), _period(period))
    end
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

function _order(n)
    n >= 0 || throw(ArgumentError("an order must be at least 0, got $n"))
    return Int(n)
end

function _period(s)
    s >= 1 || throw(ArgumentError("a period must be at least 1, got $s"))
    return Int(s)
end

function _check_length(x, n, name)
    length(x) == n || throw(
        ArgumentError("`$name` has length $(length(x)); the block needs $n")
    )
    return x
end

const _Noisy = Union{
    AR{true}, MA{true}, SeasonalAR{true}, SeasonalMA{true}, RandomWalk,
}

parameters(b::AR{false}) = (; φ = as(Vector, asℝ, b.p))
parameters(b::AR{true}) = (; φ = as(Vector, asℝ, b.p), σ = asℝ₊)
parameters(b::MA{false}) = (; θ = as(Vector, asℝ, b.q))
parameters(b::MA{true}) = (; θ = as(Vector, asℝ, b.q), σ = asℝ₊)
parameters(b::SeasonalAR{false}) = (; Φ = as(Vector, asℝ, b.P))
parameters(b::SeasonalAR{true}) = (; Φ = as(Vector, asℝ, b.P), σ = asℝ₊)
parameters(b::SeasonalMA{false}) = (; Θ = as(Vector, asℝ, b.Q))
parameters(b::SeasonalMA{true}) = (; Θ = as(Vector, asℝ, b.Q), σ = asℝ₊)
parameters(::Difference) = (;)
parameters(::RandomWalk) = (; σ = asℝ₊)

nstate(b::AR) = b.p
nstate(b::MA) = b.q
nstate(b::SeasonalAR) = b.P * b.s
nstate(b::SeasonalMA) = b.Q * b.s
nstate(b::Difference) = b.d * b.period
nstate(::RandomWalk) = 1

nnoise(::AbstractBlock) = 0
nnoise(::_Noisy) = 1

noise_scale(::_Noisy, θ) = θ.σ

# Lag coefficients `c` placed at every `s`-th lag, zero between them.
# The kernels stay dense: ComposableRecurrences' sparse `Lags` takes no empty
# lag list, so an order of 0 would change the kernel type, and it is a
# recurrence kernel only, while the inverses are convolutions.
_spread(c, s) = vec(permutedims(c) .* vcat(zeros(Int, s - 1), 1))

_autoregression(φ) = (
    forward = Recurrence(φ),
    inverse = Convolution(vcat(one(eltype(φ)), -φ)),
)
_moving_average(θ) = (
    forward = Convolution(vcat(one(eltype(θ)), θ)),
    inverse = Recurrence(-θ),
)

build(b::AR, θ) = _autoregression(_check_length(θ.φ, b.p, "φ"))
build(b::MA, θ) = _moving_average(_check_length(θ.θ, b.q, "θ"))
function build(b::SeasonalAR, θ)
    return _autoregression(_spread(_check_length(θ.Φ, b.P, "Φ"), b.s))
end
function build(b::SeasonalMA, θ)
    return _moving_average(_spread(_check_length(θ.Θ, b.Q, "Θ"), b.s))
end

function build(b::Difference, θ)
    # Integer coefficients keep the element type of the series.
    c = _spread([(-1)^k * binomial(b.d, k) for k in 1:(b.d)], b.period)
    return (forward = Recurrence(-c), inverse = Convolution(vcat(1, c)))
end

function build(::RandomWalk, θ)
    return (forward = Recurrence([1]), inverse = Convolution([1, -1]))
end

@doc raw"""
    AbstractBlock

A block: one part of a time series model, holding structure only.

A block maps an input series to an output series through
ComposableRecurrences operators, optionally adding its own noise to the
input first.
A block holds orders, periods and whether it has noise, never parameter
values.
A block runs on one series, a vector over time.

# Interface

  - [`parameters`](@ref): the parameters as a named tuple of
    TransformVariables.jl transformations, which map unconstrained values to
    the parameters and give the log Jacobian.
  - [`nstate`](@ref): the number of past values the block starts from.
  - [`nnoise`](@ref): the number of standard draws the block takes per step.
  - [`build`](@ref): the `forward` and `inverse` operators from parameter
    values.
  - [`noise_scale`](@ref): the scale on the standard draws, for a block with
    noise.

Every block implements `parameters`, `nstate`, `nnoise` and `build`; only a
block with noise implements `noise_scale`, and `build` may give
`inverse = nothing` for a block with no inverse.
[`simulate`](@ref), [`innovations`](@ref) and [`loglik`](@ref) work for
any block that implements these.
[`custom`](@ref) builds a block from operators without a new type.
"""
abstract type AbstractBlock end

@doc raw"""
    parameters(block)

The parameters of `block`, as a named tuple of TransformVariables
transformations from unconstrained values.

Each transformation fixes its shape in its type, so the parameters are
type stable when built inside a differentiated function.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, parameters
using TransformVariables: as, dimension
dimension(as(parameters(AR(2))))

# output

3
```
"""
function parameters end

@doc raw"""
    nstate(block)

The number of past values that `block` starts from.

The same values serve as history for both the forward and the inverse
operator.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, nstate
nstate(AR(3))

# output

3
```
"""
function nstate end

@doc raw"""
    nnoise(block)

The number of standard draws that `block` takes at each step.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, Difference, nnoise
(nnoise(AR(1)), nnoise(AR(1; noise = false)), nnoise(Difference(1)))

# output

(1, 0, 0)
```
"""
function nnoise end

@doc raw"""
    noise_scale(block, θ)

The scale that `block` puts on its standard draws, for parameter values
`θ`.

Only a block with noise defines it.

# Arguments
- `block`: a block with noise.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: AR, noise_scale
noise_scale(AR(1), (φ = [0.5], σ = 2.0))

# output

2.0
```
"""
function noise_scale end

@doc raw"""
    build(block, θ)

The ComposableRecurrences operators of `block` for parameter values `θ`, as
a named tuple of `forward` (input to output) and `inverse` (output to
input).

# Arguments
- `block`: the block.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: AR, build
keys(build(AR(1), (φ = [0.5], σ = 1.0)))

# output

(:forward, :inverse)
```
"""
function build end

@doc raw"""
    simulate(block, θ, ε; input = nothing, history = nothing,
        operators = build(block, θ))

The output of `block` with parameter values `θ`.

The block adds its noise, the standard draws `ε` times its scale, to
`input` and passes the sum through its forward operator.

# Arguments
- `block`: the block.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).
- `ε`: the standard draws, a vector with one per step, or `nothing`.
  A block without noise takes `nothing` and needs `input`.

# Keyword Arguments
- `input`: a series added to the noise before the forward operator, or
  `nothing`.
- `history`: the [`nstate`](@ref) values before the first step, oldest
  first; zeros of the series' type when `nothing`.
- `operators`: the operators to run, by default [`build`](@ref) of
  `block` and `θ`.
  To run on a device, pass them moved there with
  `Adapt.adapt(ArrayType, build(block, θ))`, as for any
  ComposableRecurrences operator.

# Examples

```jldoctest
using ComposableTimeSeries: AR, simulate
simulate(AR(1), (φ = [0.5], σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 0.5
 0.25
```
"""
@inline function simulate(
        block::AbstractBlock, θ, ε; input = nothing, history = nothing,
        operators = build(block, θ)
    )
    return _simulate(block, θ, ε, input, history, operators)
end

# The keyword functions are inlined and forward to positional ones, so no
# keyword named tuple holding constant data next to active values is ever
# built in memory: Enzyme cannot analyse one without runtime activity.
function _simulate(block, θ, ε, input, history, operators)
    u = _drive(_noise(block, θ, ε), input)
    return _forward(operators.forward, u, _history(block, u, history))
end

@doc raw"""
    innovations(block, θ, y; input = nothing, history = nothing,
        operators = build(block, θ))

The noise of `block` that gives output `y`, conditional on `history` and
`input`.

This passes `y` through the inverse operator and subtracts `input`.

# Arguments
- `block`: the block.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).
- `y`: the output series.

# Keyword Arguments
- `input`: a series subtracted after the inverse operator, or
  `nothing`.
- `history`: the [`nstate`](@ref) values before the first step, oldest
  first; zeros of the series' type when `nothing`.
- `operators`: the operators to run, by default [`build`](@ref) of
  `block` and `θ`.
  To run on a device, pass them moved there with
  `Adapt.adapt(ArrayType, build(block, θ))`, as for any
  ComposableRecurrences operator.

# Examples

```jldoctest
using ComposableTimeSeries: AR, innovations
innovations(AR(1), (φ = [0.5], σ = 1.0), [1.0, 0.5, 0.25])

# output

3-element Vector{Float64}:
 1.0
 0.0
 0.0
```
"""
@inline function innovations(
        block::AbstractBlock, θ, y; input = nothing, history = nothing,
        operators = build(block, θ)
    )
    return first(_innovations(block, θ, y, input, history, operators))
end

# The innovations and the log Jacobian of the map from the output to them.
function _innovations(block, θ, y, input, history, operators)
    u, lj = _inverse(operators.inverse, y, _history(block, y, history))
    return _undrive(u, input), lj
end

@doc raw"""
    loglik(block, θ, y[, noise]; input = nothing, history = nothing,
        operators = build(block, θ))

The log likelihood of `y` conditional on `history` and `input`.
The history is zeros unless given, so for a series that does not start
near zero, centre it or pass a history.

It is the noise density of the innovations, plus the log Jacobian of the
map from `y` to them, which is zero unless the block includes a
[`link`](@ref).

# Arguments
- `block`: a block with noise.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).
- `y`: the output series.
- `noise`: a function from `θ` to the distribution of the noise at each
  step, a Distributions.jl distribution or any object with a
  `Distributions.logpdf` method.
  A noise type from another package needs to extend `Distributions.logpdf`,
  so that package depends on Distributions.
  Only named models such as [`ARIMA`](@ref) give a default.

# Keyword Arguments
- `input`, `history`, `operators`: as for [`innovations`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: AR, loglik
using Distributions: Normal
y = [1.0, 0.5, 0.25]
loglik(AR(1), (φ = [0.5], σ = 1.0), y, θ -> Normal(0, θ.σ)) ≈
    sum(e -> -e^2 / 2 - log(2π) / 2, [1.0, 0.0, 0.0])

# output

true
```
"""
@inline function loglik(
        block::AbstractBlock, θ, y, noise = _noise_model(block);
        input = nothing, history = nothing, operators = build(block, θ)
    )
    e, lj = _innovations(block, θ, y, input, history, operators)
    d = noise(θ)
    return sum(x -> logpdf(d, x), e) + lj
end

_rows_text(k) = k == 1 ? "1 row" : "$k rows"

function _noise_model(block)
    throw(ArgumentError("pass a noise model: this block has no default"))
end

# A block with more noise terms than outputs has no inverse, so its
# likelihood waits for the Kalman filter; `loglik` reports this before
# asking for a noise model.
function _needs_kalman(what)
    throw(
        ArgumentError(
            "$what has no inverse; its likelihood needs the Kalman filter " *
                "(ComposableTimeSeries.jl#10)"
        )
    )
end

_noise(block, θ, ::Nothing) = nothing
function _noise(block, θ, ε)
    nnoise(block) > 0 || throw(
        ArgumentError("this block has no noise: pass `nothing` for its draws")
    )
    return noise_scale(block, θ) .* ε
end

_drive(::Nothing, ::Nothing) = throw(
    ArgumentError("a block without noise needs an input series")
)
_drive(u, ::Nothing) = u
_drive(::Nothing, input) = input
_drive(u, input) = u .+ input

_undrive(u, ::Nothing) = u
_undrive(u, input) = u .- input

# The starting values: zeros of the series' type when no history is given.
# A matrix of series gets one row of starting values per series.
function _history(block, x, ::Nothing)
    return fill!(similar(x, Base.front(size(x))..., nstate(block)), 0)
end
function _history(block, x, history)
    n = size(history, ndims(history))
    n == nstate(block) || throw(
        ArgumentError(
            "the history has $n values per series; " *
                "the block needs $(nstate(block))"
        )
    )
    return history
end

# Operators run in order forwards and in reverse order backwards, each with
# its own history; a single operator is a chain of one.
_forward(op, x, history) = _run(op, x, history)
_forward(::Tuple{}, x, ::Tuple{}) = x
function _forward(ops::Tuple, x, history::Tuple)
    y = _forward(first(ops), x, first(history))
    return _forward(Base.tail(ops), y, Base.tail(history))
end
# Backwards, each step also gives the log Jacobian of its map, zero for the
# linear operators, whose maps have a unit diagonal.
_inverse(op, y, history) = (_run(op, y, history), _logjac(op, y))
_inverse(::Tuple{}, y, ::Tuple{}) = (y, false)
function _inverse(ops::Tuple, y, history::Tuple)
    x, l1 = _inverse(Base.tail(ops), y, Base.tail(history))
    u, l2 = _inverse(first(ops), x, first(history))
    return u, l1 + l2
end
_logjac(op, y) = false

_run(op::Recurrence, x, history) = op(; add = x, history)
_run(op::Convolution, x, history) = op(x; history)

nnoise(::AbstractBlock) = 0

_normal_noise(θ) = Normal(0, θ.σ)

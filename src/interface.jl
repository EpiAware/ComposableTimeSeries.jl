@doc raw"""
    AbstractBlock

A block: one part of a time series model, holding structure only.

A block maps an input series to an output series through
ComposableRecurrences operators, optionally adding its own noise to the
input first.
A block holds orders, periods and whether it has noise, never parameter
values.

# Interface

  - [`parameters`](@ref): the parameters as a named tuple of
    TransformVariables transformations.
  - [`nstate`](@ref): the number of past values the block starts from.
  - [`nnoise`](@ref): the number of standard draws the block takes per step.
  - [`build`](@ref): the `forward` and `inverse` operators from parameter
    values.
  - `_scale(block, θ)`: the scale on the standard draws, for a block with
    noise.

[`simulate`](@ref), [`innovations`](@ref) and [`loglik`](@ref) work for
any block that implements these.
"""
abstract type AbstractBlock end

@doc raw"""
    parameters(block)

The parameters of `block`, as a named tuple of TransformVariables
transformations from unconstrained values.

Each transformation fixes its shape in its type, so the parameters are
type stable when built inside a differentiated function.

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
"""
function nstate end

@doc raw"""
    nnoise(block)

The number of standard draws that `block` takes at each step.
"""
function nnoise end

@doc raw"""
    build(block, θ)

The ComposableRecurrences operators of `block` for parameter values `θ`, as
a named tuple of `forward` (input to output) and `inverse` (output to
input).
"""
function build end

@doc raw"""
    simulate(block, θ, ε; input = nothing, history = nothing,
        operators = build(block, θ))

The output of `block` with parameter values `θ`.

The block adds its noise, the standard draws `ε` times its scale, to
`input` and passes the sum through its forward operator.
For a block without noise, `ε` is `nothing` and `input` is required.
`history` holds the [`nstate`](@ref) values before the first step, oldest
first; zeros of the series' type when left out.
To run on a device, pass `operators` moved there with
`Adapt.adapt(ArrayType, build(block, θ))`, as for any ComposableRecurrences
operator.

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
function simulate(
        block::AbstractBlock, θ, ε; input = nothing, history = nothing,
        operators = build(block, θ)
    )
    u = _drive(_noise(block, θ, ε), input)
    return _run(operators.forward, u, _history(block, u, history))
end

@doc raw"""
    innovations(block, θ, y; input = nothing, history = nothing,
        operators = build(block, θ))

The noise of `block` that gives output `y`, conditional on `history` and
`input`.

This passes `y` through the inverse operator and subtracts `input`.
`history` and `operators` are as for [`simulate`](@ref).
"""
function innovations(
        block::AbstractBlock, θ, y; input = nothing, history = nothing,
        operators = build(block, θ)
    )
    u = _run(operators.inverse, y, _history(block, y, history))
    return _undrive(u, input)
end

@doc raw"""
    loglik(block, θ, y, noise; input = nothing, history = nothing,
        operators = build(block, θ))

The log likelihood of `y` conditional on `history` and `input`.

`noise` maps the parameter values `θ` to the distribution of the noise at
each step, any object with a `DensityInterface.logdensityof` method, such
as a Distributions.jl distribution.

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
function loglik(
        block::AbstractBlock, θ, y, noise; input = nothing, history = nothing,
        operators = build(block, θ)
    )
    e = innovations(block, θ, y; input, history, operators)
    d = noise(θ)
    return sum(x -> logdensityof(d, x), e)
end

_noise(block, θ, ::Nothing) = nothing
_noise(block, θ, ε) = _scale(block, θ) .* ε

_drive(::Nothing, ::Nothing) = throw(
    ArgumentError("a block without noise needs an input series")
)
_drive(u, ::Nothing) = u
_drive(::Nothing, input) = input
_drive(u, input) = u .+ input

_undrive(u, ::Nothing) = u
_undrive(u, input) = u .- input

# The starting values: zeros of the series' type when no history is given.
_history(block, x, ::Nothing) = fill!(similar(x, nstate(block)), 0)
_history(block, x, history) = history

_run(op::Recurrence, x, history) = op(; add = x, history)
_run(op::Convolution, x, history) = op(x; history)

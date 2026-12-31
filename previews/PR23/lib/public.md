# Public API — ComposableTimeSeries.jl

    ComposableTimeSeries

Composable time series models built from small blocks.

Each block is a light specification of one part of a model, such as
autoregression or differencing. Verbs combine blocks into larger models, and
named models such as ARIMA are constructors over blocks and verbs. All
computation runs through the operators in ComposableRecurrences.

# Examples

```jldoctest
using ComposableTimeSeries: AR, simulate
simulate(AR(1), (φ = [0.5], σ = 1.0), [1.0, 0.0])

# output

2-element Vector{Float64}:
 1.0
 0.5
```

## `AR`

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

## `AbstractBlock`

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

[`simulate`](@ref), [`innovations`](@ref) and [`loglik`](@ref) work for
any block that implements these.

## `Difference`

    Difference(d)

Differencing of order `d`, with no parameters and no noise.

The forward operator sums its input `d` times, and the inverse operator
differences its output `d` times:

```math
(1 - B)^d y_t = u_t,
```

where ``B`` is the backshift operator.
The history is the last `d` outputs.
The order `d` is at least 0; with `d = 0` the input passes through.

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

## `MA`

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

## `RandomWalk`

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

## `build`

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

## `innovations`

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

## `loglik`

    loglik(block, θ, y, noise; input = nothing, history = nothing,
        operators = build(block, θ))

The log likelihood of `y` conditional on `history` and `input`.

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

## `nnoise`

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

## `noise_scale`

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

## `nstate`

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

## `parameters`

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

## `simulate`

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

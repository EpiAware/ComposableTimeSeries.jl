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

## `ARIMA`

    ARIMA(p, d, q)

An ARIMA model: a moving average of order `q`, then an autoregression of
order `p`, then `d` sums.

```math
\phi(B) (1 - B)^d y_t = \theta(B) \sigma \epsilon_t,
```

where ``\phi(B) = 1 - \sum_l \phi_l B^l`` and
``\theta(B) = 1 + \sum_l \theta_l B^l``.
This is `chain(MA(q), AR(p; noise = false), Difference(d))`, with
`Normal(0, σ)` as the default noise model for [`loglik`](@ref).

Parameters: `θ` (length `q`), `σ` positive and `φ` (length `p`).

# Arguments
- `p`: the order of the autoregression.
- `d`: the order of differencing.
- `q`: the order of the moving average.

# Examples

```jldoctest
using ComposableTimeSeries: ARIMA, simulate, loglik
θ = (θ = [0.3], σ = 1.0, φ = [0.5])
y = simulate(ARIMA(1, 1, 1), θ, [1.0, 0.0, 0.0])
loglik(ARIMA(1, 1, 1), θ, y) ≈ -1 / 2 - 3 * log(2π) / 2

# output

true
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

## `SARIMA`

    SARIMA((p, d, q), (P, D, Q), s)

A seasonal ARIMA model with period `s`:

```math
\phi(B) \Phi(B^s) (1 - B)^d (1 - B^s)^D y_t =
    \theta(B) \Theta(B^s) \sigma \epsilon_t.
```

This is `chain(MA(q), SeasonalMA(Q, s; noise = false),
AR(p; noise = false), SeasonalAR(P, s; noise = false), Difference(d),
Difference(D; period = s))`, with `Normal(0, σ)` as the default noise model
for [`loglik`](@ref).

Parameters: `θ`, `σ`, `Θ`, `φ` and `Φ`.

# Arguments
- `(p, d, q)`: the non-seasonal orders.
- `(P, D, Q)`: the seasonal orders.
- `s`: the period.

# Examples

```jldoctest
using ComposableTimeSeries: SARIMA, parameters
keys(parameters(SARIMA((1, 0, 1), (1, 1, 0), 12)))

# output

(:θ, :σ, :Θ, :φ, :Φ)
```

## `SeasonalAR`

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

## `SeasonalMA`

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

## `add`

    add(; blocks...)

The sum of named blocks, each run on the same input with its own noise.

Its parameters, draws and history are named tuples with one entry per
block, keyed by the block names.
A sum has no inverse, so [`innovations`](@ref) and [`loglik`](@ref) raise
an error for it until the Kalman filter arrives.

# Keyword Arguments
- `blocks`: the blocks, each under its own name.

# Examples

```jldoctest
using ComposableTimeSeries: add, RandomWalk, AR, simulate
m = add(level = RandomWalk(), cycle = AR(1))
θ = (level = (; σ = 1.0), cycle = (φ = [0.5], σ = 1.0))
simulate(m, θ, (level = [1.0, 0.0], cycle = [1.0, 0.0]))

# output

2-element Vector{Float64}:
 2.0
 1.5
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

## `chain`

    chain(blocks...)

The blocks in series: each block's output is the next block's input.

Only the first block may have noise, so the chain is again a block whose
noise enters at the start.
Its parameters are those of its blocks, merged into one named tuple; two
blocks with a parameter of the same name raise an error.
Its history is a tuple with one history per block, each as for that block.
The chain keeps the default noise model of its first block, if it has one.

# Arguments
- `blocks`: the blocks, first to last.

# Examples

```jldoctest
using ComposableTimeSeries: chain, MA, AR, Difference, parameters
keys(parameters(chain(MA(1), AR(1; noise = false), Difference(1))))

# output

(:θ, :σ, :φ)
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

## `link`

    link(block, f)

The output of `block` passed through `f` at each step.

The inverse applies `InverseFunctions.inverse(f)`, so `f` needs one, as
`exp` and `log` have.

# Arguments
- `block`: the block.
- `f`: the function applied to each output.

# Examples

```jldoctest
using ComposableTimeSeries: link, RandomWalk, simulate
simulate(link(RandomWalk(), exp), (; σ = 1.0), [0.0, 1.0])

# output

2-element Vector{Float64}:
 1.0
 2.718281828459045
```

## `loglik`

    loglik(block, θ, y[, noise]; input = nothing, history = nothing,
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

## `observe`

    observe(block, obs; parameters = (;))

Observations of the output of `block`.

`obs(μ, θ)` gives the distribution of the observation at a step whose
output is `μ`: a Distributions.jl distribution or any object with
`Distributions.logpdf` and `Distributions.quantile` methods.
The observed model's parameters are those of `block` merged with
`parameters`, the observation model's own transformations.

Simulate with `simulate(observed, θ, ε, u)`, where `u` are uniform draws
passed through the observation quantile, and score with
`loglik(observed, θ, y, ε)`, the log density of `y` given the output from
draws `ε`.
Both take the keyword arguments of [`simulate`](@ref).

# Arguments
- `block`: the block whose output is observed.
- `obs`: a function from an output and the parameters to a distribution.

# Keyword Arguments
- `parameters`: a named tuple of TransformVariables transformations for
  the observation model.

# Examples

```jldoctest
using ComposableTimeSeries: observe, link, RandomWalk, simulate
using Distributions: Poisson
m = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
simulate(m, (; σ = 1.0), [0.0, 1.0], [0.5, 0.5])

# output

2-element Vector{Int64}:
 1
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

## `replicate`

    replicate(block, n)

`n` series of `block` with shared parameters, run as the rows of one call.

Draws, inputs, outputs and history are matrices with one row per series.

# Arguments
- `block`: the block each series follows.
- `n`: the number of series.

# Examples

```jldoctest
using ComposableTimeSeries: replicate, AR, simulate
simulate(replicate(AR(1), 2), (φ = [0.5], σ = 1.0), [1.0 0.0; 2.0 0.0])

# output

2×2 Matrix{Float64}:
 1.0  0.5
 2.0  1.0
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

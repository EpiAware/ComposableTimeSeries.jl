@doc raw"""
    AbstractBlock

A block: one part of a time series model, holding structure only.

A block maps an input series to an output series through
ComposableRecurrences operators, optionally adding its own noise to the
input first.
A block holds orders, periods and whether it has noise, never parameter
values.
A series is a vector over time, and several series are a matrix with one row
per series.

# Interface

  - [`parameter_space`](@ref): the parameters as a named tuple of
    TransformVariables.jl transformations, which map unconstrained values to
    the parameters and give the log Jacobian.
  - [`nhistory`](@ref): the number of past values the block starts from.
  - [`nnoise`](@ref): the number of standard draws the block takes per step.
  - [`build`](@ref): the `forward` and `inverse` operators from parameter
    values.
  - [`noise_scale`](@ref): the scale on the standard draws, for a block with
    noise.

Every block implements `parameter_space`, `nhistory` and `build`, which may
give `inverse = nothing` for a block with no inverse.
A block with noise also implements `nnoise` and `noise_scale`.
[`simulate`](@ref), [`innovations`](@ref) and the distribution
`block(θ)`, with `logpdf` and `rand`, work for any block that implements
these.
[`custom`](@ref) builds a block from operators without a new type.
"""
abstract type AbstractBlock end

@doc raw"""
    parameter_space(block)

The parameters of `block`, as a named tuple of TransformVariables
transformations from unconstrained values.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, parameter_space
using TransformVariables: as, dimension
dimension(as(parameter_space(AR(2))))

# output

3
```
"""
function parameter_space end

@doc raw"""
    nhistory(block)

The number of past values that `block` starts from.

The same values serve as history for both the forward and the inverse
operator.
A block made of other blocks gives a tuple or named tuple with one entry per
part.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, nhistory
nhistory(AR(3))

# output

3
```
"""
function nhistory end

@doc raw"""
    nnoise(block)

The number of standard draws that `block` takes at each step.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, Differencing, nnoise
(nnoise(AR(1)), nnoise(AR(1; noise = false)), nnoise(Differencing(1)))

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
  [`parameter_space`](@ref).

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
  [`parameter_space`](@ref).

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
        operators = nothing, record = nothing)

The output of `block` with parameter values `θ`.

The block adds its noise, the standard draws `ε` times its scale, to
`input` and passes the sum through its forward operator.
With `record = ComposableRecurrences.Resume()` it returns `(; y, state)`,
where `state` is the history the steps after `y` start from.
Passing `state` as `history` continues the series, as one call over both
ranges would.

# Arguments
- `block`: the block.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameter_space`](@ref).
  One with no values, such as `θ` of an `ARIMA(1, 0, 0)`, can be left out.
- `ε`: the standard draws, a vector with one per step, or `nothing`.
  With `nothing` the block adds no noise, needs `input`, and the noise scale can
  be left out of `θ`.

# Keyword Arguments
- `input`: a series added to the noise before the forward operator, or
  `nothing`.
- `history`: the [`nhistory`](@ref) values before the first step, oldest
  first; zeros of the series' type when `nothing`.
  A model of several blocks takes a tuple with one for each, without those that
  start from no past values.
  When only one does, its history can be given alone, unless that is a tuple
  itself, as for a regression.
- `operators`: the operators to run, by default [`build`](@ref) of
  `block` and `θ`.
  To run on a device, pass them moved there with
  `Adapt.adapt(ArrayType, build(block, θ))`, as for any
  ComposableRecurrences operator.
- `record`: `nothing` for the output alone, or
  `ComposableRecurrences.Resume()` for the output and its state.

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

```jldoctest
using ComposableTimeSeries: AR, simulate
using ComposableRecurrences: Resume
θ = (φ = [0.5], σ = 1.0)
(; state) = simulate(AR(1), θ, [1.0, 0.0]; record = Resume())
simulate(AR(1), θ, [0.0]; history = state)

# output

1-element Vector{Float64}:
 0.25
```
"""
@inline function simulate(
        block::AbstractBlock, θ, ε; input = nothing, history = nothing,
        operators = nothing, record = nothing
    )
    _check_parameters(block, θ, ε)
    ops = operators === nothing ? build(block, θ) : operators
    h = _attach_history(block, history)
    return _record(
        block, θ, _plain(ε, "draws"), _plain(input, "input"), h, ops, record
    )
end

# The keyword functions forward to positional ones, which take the input,
# history and operators as separate arguments. They are inlined here and in the
# other files, as Enzyme forward otherwise gives a wrong gradient with no error
# when one of these is an untyped global.
function _record(block, θ, ε, input, history, operators, ::Nothing)
    return _simulate(block, θ, ε, input, history, operators)
end
function _record(block, θ, ε, input, history, operators, ::Resume)
    y, state = _resume(block, θ, ε, input, history, operators)
    return (; y, state)
end

function _simulate(block, θ, ε, input, history, operators)
    u = _drive(_noise(block, θ, ε), input)
    return _forward(operators.forward, u, _history(block, u, history))
end

# The output and the history the steps after it start from.
function _resume(block, θ, ε, input, history, operators)
    u = _drive(_noise(block, θ, ε), input)
    return _forward_resume(operators.forward, u, _history(block, u, history))
end

@doc raw"""
    innovations(block, θ, y; input = nothing, history = nothing,
        operators = nothing)

The noise of `block` that gives output `y`, conditional on `history` and
`input`.

This passes `y` through the inverse operator and subtracts `input`.

# Arguments
- `block`: the block.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameter_space`](@ref).
- `y`: the output series.

# Keyword Arguments
- `input`: a series subtracted after the inverse operator, or
  `nothing`.
- `history`: the [`nhistory`](@ref) values before the first step, oldest
  first; zeros of the series' type when `nothing`.
- `operators`: the operators to run, as for [`simulate`](@ref).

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
        operators = nothing
    )
    _check_parameters(block, θ)
    ops = operators === nothing ? build(block, θ) : operators
    h = _attach_history(block, history)
    e, lj = _innovations(
        block, θ, _plain(y, "series"), _plain(input, "input"), h, ops
    )
    return _in_range(e, lj)
end

# A log Jacobian of `-Inf` marks a value outside the range of a link.
function _in_range(x, lj)
    return _unless(lj == -Inf, x) do
        throw(
            DomainError(
                "the series", "a value is outside the range of the model's link"
            )
        )
    end
end

# The innovations and the log Jacobian of the map from the output to them.
function _innovations(block, θ, y, input, history, operators)
    u, lj = _inverse(operators.inverse, y, _history(block, y, history))
    return _undrive(u, input), lj
end

_rows_text(k) = k == 1 ? "1 row" : "$k rows"

# A block with more noise terms than outputs has no inverse, so its
# likelihood needs a filter.
function _needs_kalman(what)
    throw(
        ArgumentError(
            "$what has no inverse; bind a filter, e.g. " *
                "model(θ; filter = KalmanFilter()), after loading " *
                "GeneralisedFilters"
        )
    )
end

function _needs_generalised_filters(what)
    throw(
        ArgumentError(
            "$what needs GeneralisedFilters.jl: run " *
                "`using GeneralisedFilters` first"
        )
    )
end

function _check_series(x, what)
    x isa AbstractVector ||
        throw(ArgumentError("$what of one series need a vector"))
    return nothing
end

# `map` over series of different lengths would stop at the shorter one.
function _check_steps(μ, x, what)
    size(μ) == size(x) || throw(
        DimensionMismatch(
            "the $what have size $(size(x)), but the model gives $(size(μ))"
        )
    )
    return nothing
end

_noise(block, θ, ::Nothing) = nothing
function _noise(block, θ, ε)
    nnoise(block) > 0 || throw(
        ArgumentError("this block has no noise: pass `nothing` for its draws")
    )
    return _scale(block, θ, ε) .* ε
end

# The noise scale for the draws or the noise `x`: one number, or one for each
# state of a block or each series in the rows of `x`. A vector for one series
# would be read as one scale per step.
function _scale(block, θ, x)
    σ = noise_scale(block, θ)
    σ isa Number || _vector_state(block) || _check_series_scale(σ, x)
    return _check_scale(σ)
end
# A number that Reactant traces, a `Number` and not a `Real`, has no value while
# the program is compiled, so comparing it gives no `Bool`. The program cannot
# stop at a bad value and gives `NaN`, and a choice works out both results.
_unless(stop, bad::Bool, x) = bad ? stop() : x
_unless(stop, bad, x) = _nan_if(bad, x)
_nan_if(bad, x) = _nan_if.(bad, x)
_nan_if(bad, x::Number) = ifelse(bad, oftype(float(x), NaN), x)
_either(condition::Bool, yes, no) = condition ? yes() : no()
_either(condition, yes, no) = ifelse(condition, yes(), no())

_check_series_scale(σ, x) = throw(
    DimensionMismatch("the noise scale of this block is one number")
)
function _check_series_scale(σ, x::AbstractMatrix)
    size(σ) == (size(x, 1),) || throw(
        DimensionMismatch(
            "the noise scale is one number, or one for each of " *
                "$(size(x, 1)) series"
        )
    )
    return nothing
end
function _check_scale(σ)
    return _unless(σ isa Number ? σ < 0 : any(<(0), σ), σ) do
        throw(DomainError(σ, "a noise scale cannot be negative"))
    end
end

_drive(::Nothing, ::Nothing) = throw(
    ArgumentError("a block without noise needs an input series")
)
_drive(u, ::Nothing) = u
_drive(::Nothing, input) = input
function _drive(u, input)
    _check_input(input, u)
    return u .+ input
end

_undrive(u, ::Nothing) = u
function _undrive(u, input)
    _check_input(input, u)
    return u .- input
end
function _check_input(input, u)
    size(input) == size(u) || throw(
        DimensionMismatch(
            "the input has size $(size(input)), but the series has size " *
                "$(size(u))"
        )
    )
    return nothing
end

# The starting values: zeros of the series' type when no history is given.
# A matrix of series gets one row of starting values per series.
function _history(block, x, ::Nothing)
    return fill!(similar(x, Base.front(size(x))..., nhistory(block)), 0)
end
# The history is copied, as Enzyme needs runtime activity for a constant of
# the caller. The copy is made inline, as Enzyme forward takes the values of a
# constant that a call returns for its derivative.
@inline function _history(block, x, history)
    _check_history_length(block, history)
    return copy(history)
end

function _check_history_length(block, history)
    n = size(history, ndims(history))
    n == nhistory(block) || throw(
        DimensionMismatch(
            "the history has $n values per series; " *
                "the block needs $(nhistory(block))"
        )
    )
    return nothing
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

# Forwards, each operator also gives the history the steps after it start
# from: the last outputs of a recurrence, as `Resume` records them, or the
# last inputs of an operator that reads past inputs.
function _forward_resume(op::Recurrence, x, history)
    (; y, state) = op(; add = x, history, record = Resume())
    isempty(state.states) || throw(
        ArgumentError("a recurrence with modifiers cannot resume a block")
    )
    return y, copy(state.history)
end
_forward_resume(op, x, history) = (_run(op, x, history), _last(x, history))
_forward_resume(::Tuple{}, x, ::Tuple{}) = (x, ())
function _forward_resume(ops::Tuple, x, history::Tuple)
    y, h = _forward_resume(first(ops), x, first(history))
    z, hs = _forward_resume(Base.tail(ops), y, Base.tail(history))
    return z, (h, hs...)
end

# The history followed by `x`. ReverseDiff cannot join a constant history with
# `hcat`, and `cat` is slow.
_join_steps(history, x::AbstractVector) = vcat(history, x)
function _join_steps(history, x::AbstractMatrix)
    return reshape(vcat(vec(history), vec(x)), size(x, 1), :)
end

# The last values of the history followed by `x`, as many as the history
# has.
function _last(x, history)
    n, p = size(x, ndims(x)), size(history, ndims(x))
    return _join_steps(
        _steps_at(history, (n + 1):p), _steps_at(x, (max(n - p, 0) + 1):n)
    )
end
_steps_at(x::AbstractVector, steps) = x[steps]
_steps_at(x::AbstractMatrix, steps) = x[:, steps]

nnoise(::AbstractBlock) = 0

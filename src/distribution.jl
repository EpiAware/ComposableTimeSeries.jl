struct BoundModel{V <: ArrayLikeVariate, M, P, L, N, I, H, F, C, U, O, X, R} <:
    Distribution{V, Continuous}
    model::M
    θ::P
    n::L
    noise::N
    input::I
    history::H
    filter::F
    cov::C
    mean::U
    operators::O
    latent::X
    priors::R
end

function _bound(
        V, model, θ, n, noise, input, history, filter, cov, mean, ops, latent,
        priors
    )
    return BoundModel{
        V, typeof(model), typeof(θ), typeof(n), typeof(noise),
        typeof(input), typeof(history), typeof(filter), typeof(cov),
        typeof(mean), typeof(ops), typeof(latent), typeof(priors),
    }(
        model, θ, n, noise, input, history, filter, cov, mean, ops, latent,
        priors
    )
end

# The same distribution at new parameter values.
function _rebind(d::BoundModel{V}, θ) where {V}
    return _bound(
        V, d.model, θ, d.n, d.noise, _own(d.input), _own(d.history),
        d.filter, _own(d.cov), _own(d.mean), _build(d.model, θ),
        _own(d.latent), d.priors
    )
end

# Enzyme needs runtime activity when constant arrays sit next to active
# parameter values, so the rebound model owns copies of the arrays.
_own(x) = x
_own(x::AbstractArray) = copy(x)
_build(model, θ) = build(model, θ)
_build(o::Observed, θ) = build(o.block, θ)

@doc raw"""
    (model::AbstractBlock)(θ; length = nothing, input = nothing,
        history = nothing, noise = nothing, filter = nothing, cov = nothing,
        mean = nothing, operators = nothing, priors = nothing)

The distribution of the series under `model` with parameter values `θ`.
This binds the model to `θ` and to any keywords given.

The result works with Distributions.jl: `logpdf(d, y)` and
`loglikelihood(d, y)` score a series, and `rand(d)` draws one.
The log density is that of the noise at each step, from the inverse of the
model, plus the log Jacobian of the map from the series to the noise,
which is zero unless the model includes a [`link`](@ref).
It is conditional on `history`, zeros by default, so for a series that does
not start near zero, centre it or pass a history.
A [`replicate`](@ref) model is a distribution over a matrix with one row
per series.

A model without an inverse, such as a sum of blocks, is scored by a filter:
with GeneralisedFilters.jl loaded, pass `filter = KalmanFilter()`.
The filter starts from the stationary distribution of the state, worked out
at `θ`.
Values with no such distribution, as for an explosive [`AR`](@ref), have a log
density of `-Inf`.
A state without one at any values, such as a random walk, needs the covariance
`cov` of the initial state, and optionally its `mean`.
Such a model has normal noise, and takes no `noise`, `input`, `history` or
`operators`.
The series may hold `missing` where nothing was observed, and the filter carries
its state over such a step.
[The GeneralisedFilters page](@ref extension-generalised-filters) has an
example.

With Enzyme.jl, an array whose elements have no single type of number, such as
`Vector{Real}`, needs `set_runtime_activity`, or converting with `Float64.(x)`
before the gradient.

In a Turing.jl model, `y ~ model(θ; length)` samples the series, as [the
Bijectors page](@ref extension-bijectors) shows.

# Arguments
- `θ`: the parameter values, a named tuple with the keys of
  [`parameter_space`](@ref).
  One with no values, such as `θ` of an `ARIMA(1, 0, 0)`, can be left out.
  Other names raise an error, except with `noise`, which can read parameters of
  its own.

# Keyword Arguments
- `length`: the number of steps, needed for `rand` without an input.
- `input`, `history`, `operators`: as for [`simulate`](@ref), with the
  operators from [`build`](@ref) when `nothing`.
- `noise`: a function from `θ` to the distribution of the noise at each
  step, a Distributions.jl distribution or any object with
  `DensityInterface.logdensityof` and `rand(rng, dist, dims...)` methods.
  By default it is normal with scale `σ`, independent across series.
  A gradient with ForwardDiff.jl is `NaN` for a `σ` below about `1e-154` when
  `σ` itself is the variable; use its log, as `parameter_space` does.
- `filter`, `cov`, `mean`: a filter and the initial state, for a model
  without an inverse.
- `priors`: priors for fitting with InferenceAdapters.jl, a named
  tuple with some of the keys of `θ`: a distribution for a scalar, and a
  distribution or an array of them for an array.
  Parameters without a prior are held fixed.
  [The InferenceAdapters page](@ref extension-inference-adapters)
  has an example.

# Examples

```jldoctest
using ComposableTimeSeries: ARIMA
using Distributions: logpdf
d = ARIMA(1, 0, 0)((σ = 1.0, φ = [0.5]))
logpdf(d, [1.0, 0.5, 0.25]) ≈ -3 * log(2π) / 2 - 1 / 2

# output

true
```
"""
@inline function (model::AbstractBlock)(
        θ; length = nothing, input = nothing, history = nothing,
        noise = nothing, filter = nothing, cov = nothing, mean = nothing,
        operators = nothing, priors = nothing
    )
    _check_filter(filter, noise, input, history, operators, cov, mean)
    # A noise model can read parameters of its own.
    _check_parameters(model, θ, (), noise !== nothing)
    _check_priors(priors, θ)
    noise === nothing || !_correlated(model) || throw(
        ArgumentError(
            "a model with correlated noise takes no `noise`, which would " *
                "replace the correlation"
        )
    )
    ops = operators === nothing ? build(model, θ) : operators
    return _bound(
        _variate(model), model, θ, _steps(length, input), noise,
        _plain(input, "input"), _attach_history(model, history), filter,
        _plain(cov, "initial covariance"), _plain(mean, "initial mean"), ops,
        nothing, priors
    )
end

# A filter scores the state-space form from its initial state, so it reads
# none of the keywords of the inverse, and the inverse reads no initial state.
function _check_filter(::Nothing, noise, input, history, operators, cov, mean)
    cov === nothing && mean === nothing || throw(
        ArgumentError("`cov` and `mean` start a filter: bind `filter` too")
    )
    return nothing
end
function _check_filter(filter, noise, input, history, operators, cov, mean)
    all(isnothing, (noise, input, history, operators)) || throw(
        ArgumentError(
            "a model with a filter takes no `noise`, `input`, `history` or " *
                "`operators`: its noise is normal and it starts from `mean` " *
                "and `cov`"
        )
    )
    return nothing
end

# A prior under a name that is not a parameter would leave that parameter
# fixed without a message.
function _check_priors(priors, θ)
    priors === nothing && return nothing
    (priors isa NamedTuple) == (θ isa NamedTuple) || throw(
        ArgumentError(
            "priors follow the parameter values: a named tuple for a block, " *
                "and a distribution, or an array of them, for a parameter"
        )
    )
    θ isa NamedTuple || return nothing
    for k in keys(priors)
        haskey(θ, k) || throw(
            ArgumentError(
                "there is a prior for `$k`, but the parameters are " *
                    join(("`$p`" for p in keys(θ)), ", ")
            )
        )
        _check_priors(priors[k], θ[k])
    end
    return nothing
end

@doc raw"""
    (observed::Observed)(θ; latent = nothing, length = nothing,
        input = nothing, history = nothing,
        operators = nothing, priors = nothing)

The distribution of the observations under an [`observe`](@ref) model,
conditional on the latent draws `latent`.

`logpdf(d, y)` is the log density of `y` given the output from `latent`,
and `rand(d)` draws observations through the observation quantile, with
fresh latent draws when `latent` is `nothing`.
The other keywords are as for a model without observations.
"""
@inline function (o::Observed)(
        θ; latent = nothing, length = nothing, input = nothing,
        history = nothing, operators = nothing, priors = nothing
    )
    _check_parameters(o, θ)
    _check_priors(priors, θ)
    ops = operators === nothing ? build(o.block, θ) : operators
    return _bound(
        _variate(o.block), o, θ, _steps(length, input), nothing,
        _plain(input, "input"), _attach_history(o, history), nothing, nothing,
        nothing, ops, _plain(latent, "latent draws"), priors
    )
end

_steps(n::Integer, input) = Int(n)
_steps(::Nothing, ::Nothing) = nothing
_steps(::Nothing, input) = size(input, ndims(input))

# Series are vectors, except for a replicated model or a vector block, with
# one row per series.
_variate(block) = Multivariate
_variate(::Replicate) = Matrixvariate
_variate(::_VectorBlock) = Matrixvariate
_variate(c::Chain) = _variate(first(c.blocks))
_variate(r::Regression) = _variate(r.block)
_variate(::Loaded) = Matrixvariate
_variate(s::Sum) = _variate(first(s.blocks))

function _length(d::BoundModel)
    d.n === nothing && throw(
        ArgumentError("bind the number of steps, model(θ; length), to draw")
    )
    return d.n
end

Base.length(d::BoundModel{Multivariate}) = _length(d)
Base.size(d::BoundModel{Matrixvariate}) = (_nseries(d.model), _length(d))

_nseries(block) = 1
_nseries(r::Replicate) = r.n
_nseries(b::_VectorBlock) = b.m
_nseries(c::Chain) = _nseries(first(c.blocks))
_nseries(r::Regression) = _nseries(r.block)
_nseries(o::Observed) = _nseries(o.block)
_nseries(l::Loaded) = l.m
_nseries(s::Sum) = _nseries(first(s.blocks))

# == log density ==

# The fields go to the kernel as separate arguments, so the bound model,
# which holds constant data next to the parameters, is not passed on. Inlined,
# it is never built; Enzyme needs runtime activity if it is.
@inline function Distributions.logpdf(
        d::BoundModel{Multivariate}, y::AbstractVector{<:Real}
    )
    _check_scored(d.n, y)
    return _logpdf(
        d.filter, d.model, d.θ, _plain(y, "series"), d.noise, d.input,
        d.history, d.operators, d.latent, d.cov, d.mean
    )
end
@inline function Distributions.logpdf(
        d::BoundModel{Matrixvariate}, y::AbstractMatrix{<:Real}
    )
    _check_scored(d.n, y)
    return _logpdf(
        d.filter, d.model, d.θ, _plain(y, "series"), d.noise, d.input,
        d.history, d.operators, d.latent, d.cov, d.mean
    )
end

# Only a filter scores a series with steps that were not observed. The numbers
# that Reactant traces, each a `Number` and not a `Real`, come here too.
const _MissingOrNumber = Union{Missing, Number}
@inline function Distributions.logpdf(
        d::BoundModel{Multivariate}, y::AbstractVector{<:_MissingOrNumber}
    )
    return _logpdf_maybe_missing(d, y)
end
@inline function Distributions.logpdf(
        d::BoundModel{Matrixvariate}, y::AbstractMatrix{<:_MissingOrNumber}
    )
    return _logpdf_maybe_missing(d, y)
end
@inline function _logpdf_maybe_missing(d, y)
    d.filter === nothing && Missing <: eltype(y) && throw(
        ArgumentError(
            "a series with missing values needs a filter: " *
                "model(θ; filter = KalmanFilter())"
        )
    )
    _check_scored(d.n, y)
    return _logpdf(
        d.filter, d.model, d.θ, y, d.noise, d.input, d.history,
        d.operators, d.latent, d.cov, d.mean
    )
end

function _check_scored(n, y)
    isempty(y) && throw(ArgumentError("there are no observations to score"))
    T = size(y, ndims(y))
    n === nothing || n == T || throw(
        DimensionMismatch("the model has $n steps, but the series has $T")
    )
    return nothing
end

function _logpdf(
        ::Nothing, model, θ, y, noise, input, history, operators, latent,
        cov, mean
    )
    e, lj = _innovations(model, θ, y, input, history, operators)
    noise === nothing && nnoise(model) == 0 && throw(
        ArgumentError(
            "this block has no noise, so it gives a series no density"
        )
    )
    ℓ = _noise_density(model, θ, noise, e) + lj
    # A value outside the range of a link has no density.
    return _either(lj == -Inf, () -> oftype(ℓ, -Inf), () -> ℓ)
end

function _logpdf(
        ::Nothing, o::Observed, θ, y, noise, input, history, operators,
        latent, cov, mean
    )
    μ = _observed_mean(o.block, θ, y, latent, input, history, operators)
    _check_steps(μ, y, "observations")
    return _observation_sum(o.obs, θ, μ, y, _own_names(o))
end
# The names of the parameters of the observation model.
_own_names(::Observed{B, O, P}) where {B, O, P} = Val(fieldnames(P))

# The log density of the observations, summed over the steps in a loop,
# which Enzyme differentiates without runtime activity. The GPUArraysCore
# extension has methods for device arrays, for which `names` picks the arrays
# in `θ` that `obs` can read.
function _observation_sum(obs, θ, μ, y, names)
    ℓ = zero(logdensityof(obs(first(μ), θ), first(y)))
    for t in eachindex(y, μ)
        ℓ += logdensityof(obs(μ[t], θ), y[t])
    end
    return ℓ
end

# Defined for GeneralisedFilters.jl filters by its extension.
function _logpdf(
        filter, model, θ, y, noise, input, history, operators, latent, cov,
        mean
    )
    return _needs_generalised_filters("a filter")
end

# == draws ==

function Base.rand(rng::AbstractRNG, d::BoundModel)
    n = _length(d)
    d.filter === nothing || return _rand_statespace(rng, d, n)
    ε = _draws(rng, d.model, d.θ, d.noise, n)
    return _simulate(d.model, d.θ, ε, d.input, d.history, d.operators)
end

function Base.rand(
        rng::AbstractRNG, d::BoundModel{V, <:Observed}
    ) where {V <: ArrayLikeVariate}
    o = d.model
    n = _length(d)
    ε = d.latent === nothing ? _draws(rng, o.block, d.θ, nothing, n) :
        d.latent
    return _rand_observed(
        rng, o.block, o, d.θ, ε, n, d.input, d.history, d.operators
    )
end

# Distributions.jl draws several series, and into an array, through `_rand!`.
function Distributions._rand!(
        rng::AbstractRNG, d::BoundModel{Multivariate}, x::AbstractVector{<:Real}
    )
    return copyto!(x, rand(rng, d))
end
function Distributions._rand!(
        rng::AbstractRNG, d::BoundModel{Matrixvariate},
        x::AbstractMatrix{<:Real}
    )
    return copyto!(x, rand(rng, d))
end

# A path of the model a filter scores: normal noise, from an initial state
# drawn from `mean` and `cov`.
function _rand_statespace(rng, d, n)
    ss = statespace(d.model, d.θ)
    μ = d.mean === nothing ? zeros(eltype(ss.T), size(ss.T, 1)) : d.mean
    ε, ε0 = randn(rng, size(ss.Q, 1), n), randn(rng, length(μ))
    P = d.cov === nothing ? _start_covariance(d.model, d.θ) : d.cov
    return _statespace_forecast(ss, μ, P, ε, ε0)
end

# Observations through the observation quantile at uniform draws; a
# feedback block draws them in turn, each feeding the next mean.
function _rand_observed(rng, block, o, θ, ε, n, input, history, operators)
    μ = _simulate(block, θ, ε, input, history, operators)
    return map(m -> quantile(o.obs(m, θ), rand(rng)), μ)
end
function _rand_observed(
        rng, b::_FeedbackBlock, o, θ, ε, n, input, history, operators
    )
    return _simulate_observed(
        b, o, θ, ε, rand(rng, n), input, history, operators
    )
end

# Standard draws in the shape the block takes, or, with a noise model, noise
# drawn from it and divided by the scale, so `simulate` gives it back.
function _draws(rng, block, θ, noise, n)
    nnoise(block) == 0 && return _no_draws(block, n)
    noise === nothing && return randn(rng, _draw_size(block, n)...)
    return _noise_draws(rng, block, noise(θ), n) ./ noise_scale(block, θ)
end

# What a block without noise takes in place of draws for `n` steps.
_no_draws(block, n) = nothing
_no_draws(c::Chain, n) =
    _no_draws(first(c.blocks), _input_steps(Base.tail(c.blocks), n))
_no_draws(r::Regression, n) = _no_draws(r.block, n)
_no_draws(r::Replicate, n) = _no_draws(r.block, n)
_no_draws(l::Loaded, n) = _no_draws(l.block, n)

function _draws(rng, c::Chain{<:Tuple{Sum, Vararg}}, θ, noise, n)
    steps = _input_steps(Base.tail(c.blocks), n)
    return _draws(rng, first(c.blocks), θ, noise, steps)
end
function _draws(rng, s::Sum, θ, noise, n)
    return map(
        (b, t) -> _draws(rng, b, t, nothing, n), s.blocks, θ[keys(s.blocks)]
    )
end

# The noise at each step is a number, or, for a block with vector noise
# such as a VAR, a vector scored and drawn by a multivariate noise model.
_vector_noise(block) = false
_vector_noise(::_VectorBlock{true}) = true
_vector_noise(c::Chain) = _vector_noise(first(c.blocks))
_vector_noise(r::Regression) = _vector_noise(r.block)
function _noise_density(model, θ, noise, e)
    dist = noise(θ)
    return _density_sum(dist, _vector_noise(model) ? eachcol(e) : e)
end
function _noise_density(model, θ, ::Nothing, e)
    σ = _scale(model, θ, e)
    # In closed form over the whole series, as one distribution per step is
    # slow.
    q = _sum_squares(e, σ)
    return -(q + length(e) * log(2 * oftype(q, π))) / 2 - _sum_log(σ, e)
end
_sum_log(σ::Number, e) = length(e) * log(_above_zero(σ))
_sum_log(σ, e) = size(e, 2) * sum(s -> log(_above_zero(s)), σ)
# The GPUArraysCore extension has methods of these for device arrays.
_sum_squares(e, σ::Number) = _over_squared(sum(abs2, e), σ)
function _sum_squares(e, σ)
    s = _above_zero.(σ)
    return sum(abs2, e ./ s)
end
# The slope of `inv(σ)` divides by the square of the scale, which rounds to zero
# sooner than the scale does. That of the log divides by the scale alone.
function _over_squared(q, σ)
    s = exp(-log(_above_zero(σ)))
    return q * s * s
end
# At a scale of zero the density is `NaN` without this.
_above_zero(σ) = max(σ, floatmin(_precision(σ)))
_density_sum(dist, x) = sum(v -> logdensityof(dist, v), x)

function _noise_draws(rng, block, dist, n)
    _vector_noise(block) && return rand(rng, dist, n)
    return rand(rng, dist, _draw_size(block, n)...)
end

_draw_size(block, n) = (n,)
_draw_size(b::_StateBlock, n) = (nnoise(b), n)
_draw_size(r::Replicate, n) = (r.n, last(_draw_size(r.block, n)))
_draw_size(b::_VectorBlock, n) = (b.m, n)
_draw_size(c::Chain, n) =
    _draw_size(first(c.blocks), _input_steps(Base.tail(c.blocks), n))
_draw_size(r::Regression, n) = _draw_size(r.block, n)
_draw_size(l::Loaded, n) = _draw_size(l.block, n)

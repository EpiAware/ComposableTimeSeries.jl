@doc raw"""
    ComposableTimeSeriesInferenceAdaptersExt

The InferenceAdapters.jl fit protocol for models with parameter
values: one row per scalar parameter, with the priors given when the model
is bound, so `to_logdensity` gives a LogDensityProblems.jl
object.
`to_wren(model; length, priors)` and `to_turing(model; length, priors)` give a
model as a part of a larger one, which draws its parameters and its path.
"""
module ComposableTimeSeriesInferenceAdaptersExt

using ComposableTimeSeries: ComposableTimeSeries, AR, AbstractBlock,
    BoundModel, Chain, Correlated, Observed, Regression, Replicate, Sum,
    TrigSeasonal, nnoise, noise_scale, parameter_space, simulate,
    _PartialAutocorrelations, _PartialCorrelations, _correlation_factor,
    _default_prior, _draw_size, _durbin_levinson, _input_steps, _model_prior,
    _no_draws, _partials, _stationary_start, _sum_log, _sum_squares, _support
using Distributions: Beta, Distribution, LKJCholesky, Normal,
    UnivariateDistribution, mean, median, product_distribution
using InferenceAdapters: InferenceAdapters
using EpiAwareADTools: psd_sqrt
using FillArrays: Fill
using LinearAlgebra: LowerTriangular
using TransformVariables: dimension
import InferenceAdapters: model_priors, parameter_rows, reconstruct_rows

# A chain that starts with a sum has the parameters, draws and history of that
# sum, so its methods below pass on to it.
const _SumFirst = Chain{<:Tuple{Sum, Vararg}}

# The prior for one parameter or element, if any.
_prior(::Nothing, k) = nothing
_prior(priors::NamedTuple, k) = haskey(priors, k) ? priors[k] : nothing
_element_prior(::Nothing, i) = nothing
_element_prior(p::AbstractArray, i) = p[i]
_element_prior(p, i) = p

# An array of priors covers every element of its parameter.
_check_prior(prior, θ, name) = nothing
function _check_prior(prior::AbstractArray, θ, name)
    size(prior) == size(θ) && !any(isnothing, prior) || throw(
        ArgumentError(
            "the priors for `$name` need one distribution per element, " *
                "or one distribution for all"
        )
    )
    return nothing
end

# Coefficient `j` of `p` is a sum of `binomial(p, j)` products of partial
# autocorrelations, each in (-1, 1).
function ComposableTimeSeries._support(t::_PartialAutocorrelations)
    upper = [float(binomial(t.p, j)) for j in 1:t.p]
    return -upper, upper
end

# The parameters that have a prior on their partial values, each in (-1, 1),
# in place of one on their elements, which depend on each other.
const _Partial = Union{_PartialAutocorrelations, _PartialCorrelations}

# A prior on stationary or invertible coefficients is one on their partial
# autocorrelations, the last coefficient of each order from 1 to `p`. Any
# values of these in (-1, 1) give coefficients inside the region, and for one
# coefficient it is the coefficient itself.
function _check_partial(t, p, name)
    minimum(p) >= -1 && maximum(p) <= 1 || throw(
        ArgumentError(
            "the prior on `$name` is for its $(_partial_text(t)), which " *
                "lie in (-1, 1): truncate it, as in truncated(prior, -1, 1)"
        )
    )
    return nothing
end
_partial_text(::_PartialAutocorrelations) = "partial autocorrelations"
_partial_text(::_PartialCorrelations) = "partial correlations"
function _partial_rows!(out, name, θ, t, prior)
    r = _partial_values(t, θ)
    priors = _partial_priors(t, prior)
    _check_prior(priors, r, name)
    for i in eachindex(r)
        p = _element_prior(priors, i)
        p === nothing || _check_partial(t, p, name)
        key = length(r) > 1 ? "$name.partial[$i]" : _only_name(t, name)
        push!(out, _row(key, r[i], p, (-1.0, 1.0)))
    end
    return out
end
_partial_values(t::_PartialAutocorrelations, θ) = t.sign .* _partials(t, θ)
_from_partials(t::_PartialAutocorrelations, r) =
    t.sign .* _durbin_levinson(t.sign .* r)
_only_name(::_PartialAutocorrelations, name) = "$name[1]"

_partial_values(t::_PartialCorrelations, U) = _partials(t, U)
_from_partials(t::_PartialCorrelations, r) =
    _correlation_factor(t.n, r, sqrt.((1 .- r) .* (1 .+ r)))
_only_name(::_PartialCorrelations, name) = "$name[1,2]"

# With an LKJ prior on the matrix the partial correlations are independent, and
# each has a beta distribution on (-1, 1) (Lewandowski et al. 2009).
_partial_priors(t, prior) = prior
function _partial_priors(t::_PartialCorrelations, prior::LKJCholesky)
    prior.d == t.n || throw(
        DimensionMismatch(
            "the prior is for a correlation matrix of $(prior.d) rows, and " *
                "the noise has $(t.n)"
        )
    )
    return [
        2 * Beta(b, b) - 1 for j in 2:t.n
            for b in prior.η .+ (t.n - 1 .- (1:(j - 1))) ./ 2
    ]
end

# Rows in the order of the parameter values, with dotted names for nested
# blocks and indices for arrays.
function _rows!(out, name, θ::NamedTuple, t, priors)
    for k in keys(θ)
        key = name == "" ? string(k) : string(name, ".", k)
        _rows!(out, key, θ[k], getproperty(t, k), _prior(priors, k))
    end
    return out
end
function _rows!(out, name, θ::AbstractArray, t, prior)
    # An element of the factor means little on its own, with a prior or not.
    if t isa _PartialCorrelations || t isa _Partial && prior !== nothing
        return _partial_rows!(out, name, θ, t, prior)
    end
    _check_prior(prior, θ, name)
    lower, upper = _support(t)
    for i in CartesianIndices(θ)
        key = string(name, "[", join(Tuple(i), ","), "]")
        p = _element_prior(prior, i)
        push!(out, _row(key, θ[i], p, (_bound(lower, i), _bound(upper, i))))
    end
    return out
end
# An array for a scalar parameter, as for replicated series with their own
# values, shares one support.
_bound(x::Real, i) = x
_bound(x::AbstractArray, i) = x[i]
function _rows!(out, name, θ::Real, t, prior)
    return push!(out, _row(name, θ, prior, _support(t)))
end
_row(name, value, prior, support) =
    (; name = Symbol(name), value, prior, support)

# A bound model has only the priors that the user gave. The rows of a path can
# have those of the model as well.
function parameter_rows(d::BoundModel)
    rows = _rows!(Any[], "", d.θ, parameter_space(d.model), d.priors)
    return map(rows) do row
        row.prior === nothing ? row : (; row..., default = false)
    end
end

# The estimated parameters that take their prior from their block, such as the
# weights of an `HSGP`.
function model_priors(d::BoundModel)
    rows = _own_rows!(
        Any[], "", d.model, d.θ, parameter_space(d.model), d.priors
    )
    return Symbol[row.name for row in rows]
end
function _own_rows!(out, name, model, θ, t, priors)
    for k in keys(θ)
        prior = _prior(priors, k)
        if θ[k] isa NamedTuple
            _own_rows!(
                out, "$name$k.", _part(model, k), θ[k], getproperty(t, k), prior
            )
        elseif prior !== nothing && _default_prior(model, k) !== nothing
            _rows!(out, "$name$k", θ[k], getproperty(t, k), prior)
        end
    end
    return out
end
_part(s::Sum, k) = s.blocks[k]
_part(c::_SumFirst, k) = _part(first(c.blocks), k)
_part(m::Union{Observed, Regression}, k) = _part(m.block, k)

# Whether each parameter is estimated, as a type, with the shape of `θ`: a
# prior covers a whole parameter, so an array is estimated or fixed as one.
# Those estimated by their partial values are marked by their transformation.
# Julia works out the names as it compiles, whatever their number.
@generated function _estimated(θ::NamedTuple{K}, priors, t) where {K}
    flags = map(K) do k
        name = QuoteNode(k)
        :(_estimated(getfield(θ, $name), _prior(priors, $name), t.$k))
    end
    return :(NamedTuple{K}(($(flags...),)))
end
_estimated(::Union{Real, AbstractArray}, ::Nothing, t) = Val(false)
_estimated(::Union{Real, AbstractArray}, prior, t) = Val(true)
_estimated(::AbstractArray, ::Nothing, ::_Partial) = Val(false)
_estimated(::AbstractArray, prior, t::_Partial) = t

# The parameter values with estimated ones taken in order from `x`,
# starting at `j`, and the next unread position.
function _take(θ::NamedTuple{K}, flags::NamedTuple, x, j) where {K}
    vals, k = _take_tuple(values(θ), values(flags), x, j)
    return NamedTuple{K}(vals), k
end
_take_tuple(::Tuple{}, ::Tuple{}, x, j) = (), j
function _take_tuple(θs::Tuple, flags::Tuple, x, j)
    a, k = _take(first(θs), first(flags), x, j)
    rest, l = _take_tuple(Base.tail(θs), Base.tail(flags), x, k)
    return (a, rest...), l
end
_take(θ::Real, ::Val{false}, x, j) = θ, j
# A fixed array is copied, so the rebuilt parameters own their memory rather
# than sharing the template's constant arrays next to estimated values.
_take(θ::AbstractArray, ::Val{false}, x, j) = copy(θ), j
_take(::Real, ::Val{true}, x, j) = x[j], j + 1
function _take(θ::AbstractArray, ::Val{true}, x, j)
    n = length(θ)
    return reshape(x[j:(j + n - 1)], size(θ)), j + n
end

function _take(θ::AbstractArray, t::_Partial, x, j)
    n = dimension(t)
    return _from_partials(t, x[j:(j + n - 1)]), j + n
end

function reconstruct_rows(d::BoundModel, x::AbstractVector)
    flags = _estimated(d.θ, d.priors, parameter_space(d.model))
    θ, _ = _take(d.θ, flags, x, 1)
    return ComposableTimeSeries._rebind(d, θ)
end

# == a model as a part of a larger one ==

# A path of `n` steps, whose parameters and standard draws `z` have priors, as
# its `history` can. `leaves` has a `Leaf` for each, under the name of its block
# in a sum. A `Stationary` path draws its first values. With `Centred`, `z`
# holds the steps themselves, whose density depends on the noise scale.
struct Path{Stationary, Centred, B, L <: NamedTuple}
    model::B
    leaves::L
    n::Int
end
Path{S, C}(model, leaves, n) where {S, C} =
    Path{S, C, typeof(model), typeof(leaves)}(model, leaves, n)
Base.show(io::IO, p::Path) = print(io, p.model, "; length = ", p.n)

# One parameter: its size, the values that hold it fixed or `nothing`, its
# prior and support, and its transformation if it is given by partial values.
struct Leaf{N, F, P, T}
    size::Dims{N}
    fixed::F
    prior::P
    support::Tuple{Float64, Float64}
    partial::T
end
# The history of a block, held as it is given.
struct Given{H}
    history::H
end

@doc raw"""
    to_wren(model; length, priors, history = nothing, centred = false)
    to_turing(model; length, priors, history = nothing, centred = false)

A series as a part of a larger Wren.jl or Turing.jl model, which draws the
parameters and the steps of `model` and returns its path.

Write `walk = trend ~ part` in Wren, or `trend ~ to_submodel(part)` in Turing.
Build the part once, outside the larger model, and pass it in.
The parameters are named after it, as in `trend.σ`, and so are the standard
draws, `trend.z`.
In a sum of blocks each has names of its own, as in `trend.walk.σ`.

A path starts at a fixed value, and has one step fewer than its length:

- A random walk starts at its `history`, zero unless given.
- An autoregression, an ARIMA or an ETS takes its first step from its `history`
  without noise, so it starts at zero unless one is given.
  With `history = :stationary` an [`AR`](@ref ComposableTimeSeries.AR) starts
  anywhere in its stationary distribution.
- An [`HSGP`](@ref ComposableTimeSeries.HSGP) has no first step, and varies
  around zero.

# Arguments
- `model`: any model with noise of its own, or an `HSGP`.

# Keyword Arguments
- `length`: the number of values in the path.
- `priors`: a named tuple with a distribution for each parameter, or a number to
  hold it fixed.
  An array gives one for each element, or for the scale of each series of a
  [`replicate`](@ref ComposableTimeSeries.replicate).
  Priors on stationary or invertible coefficients are on their partial
  autocorrelations, in (-1, 1).
  A prior on the `U` of [`correlate`](@ref ComposableTimeSeries.correlate) is an
  `LKJCholesky`, or one on its partial correlations, in (-1, 1).
  The `delay` of [`Changepoints`](@ref ComposableTimeSeries.Changepoints) and
  the weights of an `HSGP` have a prior already.
- `history`: the values before the first step, as for
  [`simulate`](@ref ComposableTimeSeries.simulate), or `:stationary`.
  With a distribution in place of each value the path draws its start, as
  `trend.history`.
- `centred`: whether the sampler draws the steps themselves, with their scale,
  in place of standard draws that are scaled afterwards.
  Both have the same posterior, and `trend.z` then holds the steps.
  Use `true` where the data say much about each step, such as many counts a
  day, and leave it `false` where they say little.
  If a fit has divergent draws, try the other one.

# Examples

```julia
part = to_wren(RandomWalk(); length = 60, priors = (; σ = Exponential(0.2)))
```
"""
InferenceAdapters.to_wren(model::AbstractBlock; kwargs...) =
    InferenceAdapters.to_wren(_path(model; kwargs...))
InferenceAdapters.to_turing(model::AbstractBlock; kwargs...) =
    InferenceAdapters.to_turing(_path(model; kwargs...))

function _path(
        model; length::Integer, priors = (;), history = nothing,
        centred::Bool = false
    )
    length >= 2 || throw(ArgumentError("a path needs at least two steps"))
    _check_start(model, history)
    stationary = history === :stationary
    free = stationary ? length : length - 1
    leaves = _leaves(
        model, priors, stationary ? nothing : history, length, free, ""
    )
    centred && _check_steps(model, leaves)
    return Path{stationary, centred}(model, leaves, Int(length))
end
_check_steps(s::Sum, leaves) = map(_check_steps, s.blocks, leaves)
_check_steps(c::_SumFirst, leaves) =
    _check_steps(first(c.blocks), leaves)
function _check_steps(model, leaves)
    haskey(leaves, :z) || throw(
        ArgumentError(
            "`centred` needs a model that takes a step at a time, and " *
                "$model has no steps"
        )
    )
    return nothing
end
_check_start(model, history) = nothing
_check_start(::AR{true}, history::Symbol) = _check_start(history)
function _check_start(model, history::Symbol)
    _check_start(history)
    throw(ArgumentError("only an `AR` with noise can start `:stationary`"))
end
_check_start(history::Symbol) = history === :stationary || throw(
    ArgumentError("`history` holds past values or is `:stationary`")
)

function _leaves(s::Sum, priors, history, n, free, name)
    _check_names(priors, keys(s.blocks), name)
    starts = history === nothing ? (;) : history
    return map(s.blocks, NamedTuple{keys(s.blocks)}(keys(s.blocks))) do b, k
        start = get(starts, k, nothing)
        _leaves(b, get(priors, k, (;)), start, n, free, "$name$k.")
    end
end
function _leaves(c::_SumFirst, priors, history, n, free, name)
    rest = Base.tail(c.blocks)
    all(b -> isempty(parameter_space(b)), rest) || throw(
        ArgumentError(
            "a part cannot have a block with parameters after a sum of blocks"
        )
    )
    steps = _input_steps(rest, n)
    return _leaves(
        first(c.blocks), priors, history, steps, steps - (n - free), name
    )
end
# `free` steps of the `n` have a draw.
function _leaves(model, priors, history, n, free, name)
    space = parameter_space(model)
    # A parameter with no values, such as `θ` of an `ARIMA(1, 1, 0)`, is left
    # out.
    used = filter(k -> dimension(space[k]) > 0, keys(space))
    draws = _path_draws(model, n, free)
    _check_names(priors, (used..., keys(draws)...), name)
    leaves = map(k -> _leaf(model, space[k], k, priors, name), used)
    return merge(NamedTuple{used}(leaves), _start_leaf(history), draws)
end
# A prior for each past value in place of the values. A chain has a history for
# each block.
_start_leaf(::Nothing) = (;)
_start_leaf(history) = (; history = _history_leaf(history))
_history_leaf(history) = Given(history)
_history_leaf(history::Tuple) = map(_history_leaf, history)
function _history_leaf(history::AbstractArray)
    any(h -> h isa Distribution, history) || return Given(history)
    all(h -> h isa UnivariateDistribution, history) || throw(
        ArgumentError(
            "`history` has a number for every past value, or a distribution " *
                "for every one"
        )
    )
    return Leaf(size(history), nothing, history, _LINE, nothing)
end
function _check_names(priors, names, name)
    priors isa NamedTuple || throw(
        ArgumentError(
            "`priors` is a named tuple, as in `(; σ = Exponential(1))`"
        )
    )
    for k in keys(priors)
        k in names || throw(
            ArgumentError(
                "there is a prior for `$name$k`, and the model has " *
                    join(("`$name$k`" for k in names), ", ", " and ")
            )
        )
    end
    return nothing
end

function _path_draws(model, n, free)
    if nnoise(model) == 0
        _no_draws(model, n) === nothing && throw(
            ArgumentError(
                "$model has no noise of its own, so it has no path without " *
                    "an input"
            )
        )
        return (;)
    end
    # A step with no draw is one fewer for the first block, whatever follows.
    size = _draw_size(model, n)
    size = (Base.front(size)..., last(size) - (n - free))
    return (; z = Leaf(size, nothing, _LINE_PRIOR, _LINE, nothing))
end
const _LINE = (-Inf, Inf)
const _LINE_PRIOR = Normal()

# Each of several series can have its own scale, or length scale of an `HSGP`,
# and so can each harmonic of a seasonal.
_own_size(model, k) = ()
_own_size(r::Replicate, k) = k in (:σ, :ℓ) ? (r.n,) : ()
_own_size(b::TrigSeasonal, k) = (length(b.harmonics),)
_own_size(c::Correlated, k) = _own_size(c.block, k)
_own_kind(model) = "series"
_own_kind(::TrigSeasonal) = "harmonics"
_own_kind(c::Correlated) = _own_kind(c.block)

function _leaf(model, t, k, priors, name)
    partial = t isa _Partial ? t : nothing
    lower, upper = partial === nothing ? _support(t) : (-1.0, 1.0)
    size = partial === nothing ? Base.size(lower) : (dimension(t),)
    support = (minimum(lower), maximum(upper))
    prior = _partial_priors(t, get(() -> _default_prior(model, k), priors, k))
    prior === nothing && throw(
        ArgumentError(
            "`$name$k` needs a prior, or a number to hold it fixed, in `priors`"
        )
    )
    if size == () && prior isa AbstractArray
        size = _own_size(model, k)
        size == Base.size(prior) || throw(
            DimensionMismatch(
                "`$name$k` takes one prior" * (
                    size == () ? "" :
                        ", or one for each of $(size[1]) $(_own_kind(model))"
                )
            )
        )
    end
    fixed = _fixed_values(prior, size, "$name$k")
    if fixed === nothing
        each = prior isa AbstractArray ? prior : (prior,)
        partial === nothing || foreach(p -> _check_partial(partial, p, k), each)
        return Leaf(size, nothing, prior, support, partial)
    end
    return Leaf(size, _shaped(partial, fixed, size), nothing, support, partial)
end
_fixed_values(prior, size, name) = nothing
_fixed_values(x::Real, ::Tuple{}, name) = float(x)
_fixed_values(x::Real, size, name) = fill(float(x), size)
function _fixed_values(x::AbstractArray{<:Real}, size, name)
    Base.size(x) == size || throw(
        DimensionMismatch(
            "`$name` has size $(Base.size(x)), and the model needs $size"
        )
    )
    return collect(float(x))
end

function parameter_rows(p::Path)
    return _leaf_rows!(Any[], "", p.leaves)
end
function _leaf_rows!(out, name, leaves::NamedTuple)
    foreach(k -> _leaf_rows!(out, "$name$k.", leaves[k]), keys(leaves))
    return out
end
function _leaf_rows!(out, name, leaves::Tuple)
    foreach(i -> _leaf_rows!(out, "$(chop(name))$i.", leaves[i]), keys(leaves))
    return out
end
_leaf_rows!(out, name, ::Given) = out
function _leaf_rows!(out, name, l::Leaf)
    l.fixed === nothing || return out
    prior = _joint(l.prior, l.size)
    return push!(
        out, _row(chop(name), _centre(l.prior, l.size), prior, l.support)
    )
end
# The steps of a path as well.
model_priors(p::Path) = _own_leaves!(Symbol[], "", p.model, p.leaves)
function _own_leaves!(out, name, s::Sum, leaves)
    foreach(keys(leaves)) do k
        _own_leaves!(out, "$name$k.", s.blocks[k], leaves[k])
    end
    return out
end
_own_leaves!(out, name, c::_SumFirst, leaves) =
    _own_leaves!(out, name, first(c.blocks), leaves)
function _own_leaves!(out, name, model, leaves)
    for (k, l) in pairs(leaves)
        l isa Leaf && l.fixed === nothing || continue
        _model_prior(model, k) && push!(out, Symbol(name, k))
    end
    return out
end

# The prior of every element together, and a value to start from. One
# distribution is shared by the elements, and an array has one for each.
_joint(prior, size) = isempty(size) ? prior : _joint_array(prior, prod(size))
# Not a vector of distributions, unless they are normal: Enzyme refuses the
# density of its product.
_joint_array(prior::UnivariateDistribution, n) =
    product_distribution(Fill(prior, n))
_joint_array(prior::AbstractArray, n) = product_distribution(prior...)
_joint_array(prior::AbstractArray{<:Normal}, n) =
    product_distribution(vec(prior))
_joint_array(prior, n) = prior
_centre(prior, size) =
    isempty(size) ? median(prior) : _centre_array(prior, prod(size))
_centre_array(prior::UnivariateDistribution, n) = fill(median(prior), n)
_centre_array(prior::AbstractArray, n) = map(median, vec(prior))
_centre_array(prior, n) = mean(prior)

function reconstruct_rows(
        p::Path{Stationary, Centred}, x::AbstractVector
    ) where {Stationary, Centred}
    read, _ = _read(p.leaves, x, firstindex(x))
    θ = Centred ? _standardised(p.model, read) : read
    Stationary && return _stationary_path(p.model, _parameters(p.model, θ), θ.z)
    return simulate(
        p.model, _parameters(p.model, θ), _path_z(p.model, θ, p.n);
        history = _path_history(p.model, θ)
    )
end
_standardised(s::Sum, θ) = map(_standardised, s.blocks, θ)
_standardised(c::_SumFirst, θ) = _standardised(first(c.blocks), θ)
_standardised(model, θ) =
    merge(θ, (; z = _over(θ.z, noise_scale(model, _parameters(model, θ)))))
_over(z, σ) = z ./ σ
_over(z, S::AbstractMatrix) = LowerTriangular(S) \ z
# The row of the steps has the standard normal prior of the draws, which this
# replaces with their own density.
function InferenceAdapters.extra_logprior(
        p::Path{<:Any, true}, path, x, state
    )
    θ, _ = _read(p.leaves, x, firstindex(x))
    return _steps_logpdf(p.model, θ)
end
_steps_logpdf(s::Sum, θ) = sum(map(_steps_logpdf, s.blocks, θ))
_steps_logpdf(c::_SumFirst, θ) = _steps_logpdf(first(c.blocks), θ)
function _steps_logpdf(model, θ)
    σ = noise_scale(model, _parameters(model, θ))
    return (sum(abs2, θ.z) - _sum_squares(θ.z, σ)) / 2 - _sum_log(σ, θ.z)
end
function _read(leaves::NamedTuple{K}, x, i) where {K}
    θ, j = _read(values(leaves), x, i)
    return NamedTuple{K}(θ), j
end
_read(::Tuple{}, x, i) = (), i
function _read(leaves::Tuple, x, i)
    θ, j = _read(first(leaves), x, i)
    rest, k = _read(Base.tail(leaves), x, j)
    return (θ, rest...), k
end
# A fixed array is copied, as Enzyme needs runtime activity for a constant one
# beside the parameters.
_read(g::Given, x, i) = g.history, i
_read(l::Leaf{0}, x, i) = l.fixed, i
_read(l::Leaf, x, i) = copy(l.fixed), i
_read(::Leaf{0, Nothing}, x, i) = x[i], i + 1
function _read(l::Leaf{N, Nothing}, x, i) where {N}
    n = prod(l.size)
    v = x[i:(i + n - 1)]
    return _shaped(l.partial, v, l.size), i + n
end
_shaped(t::_Partial, v, size) = _from_partials(t, v)
_shaped(::Nothing, v, ::Dims{1}) = v
_shaped(::Nothing, v, size) = reshape(v, size)
_shaped(::Nothing, v::Real, ::Tuple{}) = v

_parameters(model, θ) =
    Base.structdiff(θ, (z = nothing, history = nothing))
_parameters(s::Sum, θ) = map(_parameters, s.blocks, θ)
_parameters(c::_SumFirst, θ) = _parameters(first(c.blocks), θ)
_path_history(model, θ) = get(θ, :history, nothing)
_path_history(s::Sum, θ) = map(_path_history, s.blocks, θ)
_path_history(c::_SumFirst, θ) = _path_history(first(c.blocks), θ)
_path_z(model, θ, n) = haskey(θ, :z) ? _from_zero(θ.z) : n
_path_z(s::Sum, θ, n) = map((b, t) -> _path_z(b, t, n), s.blocks, θ)
_path_z(c::_SumFirst, θ, n) =
    _path_z(first(c.blocks), θ, _input_steps(Base.tail(c.blocks), n))
# The first values of an autoregression from their joint stationary
# distribution, and the rest after them.
function _stationary_path(model, θ, z)
    p = model.p
    covariance, _ = _stationary_start(model, θ)
    start = psd_sqrt(covariance) * z[1:p]
    return vcat(start, simulate(model, θ, z[(p + 1):end]; history = start))
end
# The first draw is zero, so that a path starts from its history.
_from_zero(z::AbstractVector) = vcat(zero(eltype(z)), z)
_from_zero(z::AbstractMatrix) = hcat(zeros(eltype(z), size(z, 1)), z)

end

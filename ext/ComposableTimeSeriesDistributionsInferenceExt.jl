@doc raw"""
    ComposableTimeSeriesDistributionsInferenceExt

The DistributionsInference.jl fit protocol for models with parameter
values: one row per scalar parameter, with the priors given when the model
is bound, so `distribution_to_logdensity` gives a LogDensityProblems.jl
object.
"""
module ComposableTimeSeriesDistributionsInferenceExt

using ComposableTimeSeries: ComposableTimeSeries, BoundModel, parameter_space,
    _PartialAutocorrelations, _durbin_levinson, _partials
using TransformVariables: as, dimension, transform
import DistributionsInference: parameter_rows, reconstruct_rows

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

# The support of each element: the image of ±Inf under its transformation.
function _support(t)
    x = as((; value = t))
    n = dimension(x)
    lower, upper = transform(x, fill(-Inf, n)), transform(x, fill(Inf, n))
    return lower.value, upper.value
end
# Coefficient `j` of `p` is a sum of `binomial(p, j)` products of partial
# autocorrelations, each in (-1, 1).
function _support(t::_PartialAutocorrelations)
    upper = [float(binomial(t.p, j)) for j in 1:t.p]
    return -upper, upper
end

# A prior on stationary or invertible coefficients is one on their partial
# autocorrelations, the last coefficient of each order from 1 to `p`. Any
# values of these in (-1, 1) give coefficients inside the region, and for one
# coefficient it is the coefficient itself.
function _check_partial(p, name)
    minimum(p) >= -1 && maximum(p) <= 1 || throw(
        ArgumentError(
            "the prior on `$name` is for its partial autocorrelations, which " *
                "lie in (-1, 1): truncate it, as in truncated(prior, -1, 1)"
        )
    )
    return nothing
end
function _partial_rows!(out, name, θ, t, prior)
    r = t.sign .* _partials(t, θ)
    for i in 1:t.p
        p = _element_prior(prior, i)
        _check_partial(p, name)
        key = t.p == 1 ? "$name[1]" : "$name.partial[$i]"
        push!(out, _row(key, r[i], p, (-1.0, 1.0)))
    end
    return out
end
_from_partials(t, r) = t.sign .* _durbin_levinson(t.sign .* r)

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
    _check_prior(prior, θ, name)
    t isa _PartialAutocorrelations && prior !== nothing &&
        return _partial_rows!(out, name, θ, t, prior)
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

function parameter_rows(d::BoundModel)
    return _rows!(Any[], "", d.θ, parameter_space(d.model), d.priors)
end

# Whether each parameter is estimated, as a type, with the shape of `θ`: a
# prior covers a whole parameter, so an array is estimated or fixed as one.
# Estimated partial autocorrelations are marked by their transformation.
function _estimated(θ::NamedTuple{K}, priors, t) where {K}
    flags = ntuple(
        i -> _estimated(θ[K[i]], _prior(priors, K[i]), getproperty(t, K[i])),
        Val(length(K))
    )
    return NamedTuple{K}(flags)
end
_estimated(::Union{Real, AbstractArray}, ::Nothing, t) = Val(false)
_estimated(::Union{Real, AbstractArray}, prior, t) = Val(true)
_estimated(::AbstractArray, ::Nothing, ::_PartialAutocorrelations) = Val(false)
_estimated(::AbstractArray, prior, t::_PartialAutocorrelations) = t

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

function _take(θ::AbstractArray, t::_PartialAutocorrelations, x, j)
    n = length(θ)
    return _from_partials(t, x[j:(j + n - 1)]), j + n
end

function reconstruct_rows(d::BoundModel, x::AbstractVector)
    flags = _estimated(d.θ, d.priors, parameter_space(d.model))
    θ, _ = _take(d.θ, flags, x, 1)
    return ComposableTimeSeries._rebind(d, θ)
end

end

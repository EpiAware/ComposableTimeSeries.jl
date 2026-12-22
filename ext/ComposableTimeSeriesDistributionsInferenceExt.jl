@doc raw"""
    ComposableTimeSeriesDistributionsInferenceExt

The DistributionsInference.jl fit protocol for models with parameter
values: one row per scalar parameter, with the priors given when the model
is bound, so `distribution_to_logdensity` gives a LogDensityProblems.jl
object.
"""
module ComposableTimeSeriesDistributionsInferenceExt

using ComposableTimeSeries: ComposableTimeSeries, BoundModel, parameter_space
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

# Rows in the order of the parameter values, with dotted names for nested
# blocks and indices for arrays; supports are the images of ±Inf under the
# parameter transformations.
function _rows!(out, name, θ::NamedTuple, lower, upper, priors)
    for k in keys(θ)
        key = name == "" ? string(k) : string(name, ".", k)
        _rows!(out, key, θ[k], lower[k], upper[k], _prior(priors, k))
    end
    return out
end
function _rows!(out, name, θ::AbstractArray, lower, upper, prior)
    _check_prior(prior, θ, name)
    for i in CartesianIndices(θ)
        key = string(name, "[", join(Tuple(i), ","), "]")
        p = _element_prior(prior, i)
        _rows!(out, key, θ[i], lower[i], upper[i], p)
    end
    return out
end
function _rows!(out, name, θ::Real, lower, upper, prior)
    row = (
        name = Symbol(name), value = θ, prior = prior,
        support = (lower, upper),
    )
    return push!(out, row)
end

function parameter_rows(d::BoundModel)
    t = as(parameter_space(d.model))
    lower = transform(t, fill(-Inf, dimension(t)))
    upper = transform(t, fill(Inf, dimension(t)))
    return _rows!(Any[], "", d.θ, lower, upper, d.priors)
end

# Whether each parameter is estimated, as a type, with the shape of `θ`: a
# prior covers a whole parameter, so an array is estimated or fixed as one.
function _estimated(θ::NamedTuple{K}, priors) where {K}
    flags = ntuple(
        i -> _estimated(θ[K[i]], _prior(priors, K[i])), Val(length(K))
    )
    return NamedTuple{K}(flags)
end
_estimated(::Union{Real, AbstractArray}, ::Nothing) = Val(false)
_estimated(::Union{Real, AbstractArray}, prior) = Val(true)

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

function reconstruct_rows(d::BoundModel, x::AbstractVector)
    θ, _ = _take(d.θ, _estimated(d.θ, d.priors), x, 1)
    return ComposableTimeSeries._rebind(d, θ)
end

end

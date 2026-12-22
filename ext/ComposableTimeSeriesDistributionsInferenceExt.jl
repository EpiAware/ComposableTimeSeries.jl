@doc raw"""
    ComposableTimeSeriesDistributionsInferenceExt

The DistributionsInference.jl fit protocol for models with parameter
values: one row per scalar parameter, with the priors given when the model
is bound, so `distribution_to_logdensity` gives a LogDensityProblems.jl
object.
"""
module ComposableTimeSeriesDistributionsInferenceExt

using ComposableTimeSeries: ComposableTimeSeries, BoundModel, parameter_space,
    _PartialAutocorrelations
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

# The region of stationary or invertible coefficients is (-1, 1) for one
# coefficient. For more it is not a product of intervals, so priors on them
# would allow values outside it.
_check_region(t, prior, name) = nothing
_check_region(::_PartialAutocorrelations, ::Nothing, name) = nothing
function _check_region(t::_PartialAutocorrelations, prior, name)
    if t.p == 1
        p = _element_prior(prior, 1)
        minimum(p) >= -1 && maximum(p) <= 1 && return nothing
        throw(
            ArgumentError(
                "the prior on `$name` allows values outside (-1, 1), the " *
                    "stationary or invertible region: truncate it, as in " *
                    "truncated(prior, -1, 1)"
            )
        )
    end
    throw(
        ArgumentError(
            "a prior on `$name` cannot keep it in the stationary or " *
                "invertible region: build the block without `stationary` or " *
                "`invertible`, or hold `$name` fixed"
        )
    )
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
    _check_prior(prior, θ, name)
    _check_region(t, prior, name)
    lower, upper = _support(t)
    for i in CartesianIndices(θ)
        key = string(name, "[", join(Tuple(i), ","), "]")
        p = _element_prior(prior, i)
        push!(out, _row(key, θ[i], p, (lower[i], upper[i])))
    end
    return out
end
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

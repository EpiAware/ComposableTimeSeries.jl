@doc raw"""
    ComposableTimeSeriesGPUArraysCoreExt

Scores and draws series held on a GPU device, and moves the basis of an
[`HSGP`](@ref ComposableTimeSeries.HSGP) to the device of its weights.
"""
module ComposableTimeSeriesGPUArraysCoreExt

using ComposableTimeSeries: ComposableTimeSeries, _above_zero, _convert,
    _over_squared, _precision
import ComposableTimeSeries: _density_sum, _move, _observation_quantiles,
    _observation_sum, _sum_squares, _times
using DensityInterface: logdensityof
using Distributions: Truncated, UnivariateDistribution, params, quantile
using GPUArraysCore: AbstractGPUArray
using LinearAlgebra: LowerTriangular

function _density_sum(dist, x::AbstractGPUArray)
    return sum(_broadcast(logdensityof, dist, x))
end
function _observation_sum(obs, θ, μ::AbstractGPUArray, y, names)
    density = (θ, m, v) -> logdensityof(obs(m, θ), v)
    return sum(_observe(density, θ, names, μ, y))
end
function _observation_quantiles(obs, θ, μ::AbstractGPUArray, u, names)
    draw = (θ, m, v) -> quantile(obs(m, θ), v)
    return _observe(draw, θ, names, μ, u)
end
# Enzyme.jl follows a sum over a CUDA array only when it maps no function.
_sum_squares(e::AbstractGPUArray, σ::Real) =
    _over_squared(sum(abs2.(e)), σ)
_sum_squares(e::AbstractGPUArray, σ::AbstractVector) =
    sum(abs2.(e ./ _above_zero.(_move(σ, e))))
# The matrix has a row for each series, so it is inverted on the host. A device
# has no triangular solve for the dual numbers of ForwardDiff.
_sum_squares(e::AbstractGPUArray, S::AbstractMatrix) =
    sum(abs2.(_times(inv(LowerTriangular(Matrix(S))), e)))
_times(L, ε::AbstractGPUArray) = _move(Matrix(L), ε) * ε

# An array already on the device stays there, and may need another precision.
_move(x::AbstractGPUArray, like::AbstractGPUArray) =
    _convert(_precision(like), x)
function _move(x::AbstractArray, like::AbstractGPUArray)
    host = Array(_convert(_precision(like), x))
    return copyto!(similar(like, eltype(host), size(host)), host)
end

function _observe(f, θ, names, arrays...)
    x = _readable(θ, names)
    # A function that can only stop has no result type.
    T = Base.promote_op(f, typeof(x), map(eltype, arrays)...)
    T === Union{} && throw(
        ArgumentError(
            "the observation model has no result for these parameters: on a " *
                "device it can read the numbers in `θ`, and the vectors " *
                "named in the `parameter_space` given to `observe`"
        )
    )
    return _broadcast(f, x, arrays...)
end

# An array in the parameters that the observation model does not name.
struct _NotNamed end
# The parameters as a kernel can hold them, which rules out a host array. A
# tuple of every array would need a kernel argument for each value, and a model
# can have thousands, so only the arrays the observation model names are kept.
_readable(θ, ::Val{names}) where {names} =
    merge(map(_leave_out, θ), map(_fix, θ[names]))
_leave_out(x) = x
_leave_out(x::AbstractArray) = _NotNamed()
_leave_out(x::NamedTuple) = map(_leave_out, x)
_fix(x) = x
_fix(x::AbstractVector) = Tuple(Array(x))
_fix(x::AbstractArray) = throw(
    ArgumentError(
        "on a device the parameters of an observation model are numbers and " *
            "vectors, got a $(join(size(x), " × ")) array"
    )
)

# `f(x, a, b...)` at each value `a, b...` of the arrays. Mooncake.jl follows
# only the numbers and arrays that a broadcast takes as arguments, so the
# numbers in `x` go in one by one, and each kernel puts `x` together again.
function _broadcast(f, x, arrays...)
    numbers, shape = _split(x)
    return broadcast(_Rebuild(f, shape), numbers..., arrays...)
end
struct _Rebuild{F, S} <: Function
    f::F
    shape::S
end
function (r::_Rebuild)(values...)
    x, rest = _join(r.shape, values)
    return r.f(x, rest...)
end

# What is left of a value without its numbers: `F` makes it from its parts.
struct _Shape{F, P <: Tuple}
    parts::P
end
struct _Number end
struct _Constant{T}
    value::T
end

_split(x) = (), _Constant(x)
_split(x::Real) = (x,), _Number()
_split(x::Tuple) = _split(tuple, x)
_split(x::NamedTuple{K}) where {K} = _split(NamedTuple{K}, values(x))
function _split(d::UnivariateDistribution)
    p = params(d)
    # Otherwise `params` does not rebuild it.
    length(p) == fieldcount(typeof(d)) || return (), _Constant(d)
    return _split(Base.typename(typeof(d)).wrapper, p)
end
# It is built again from every field, as its parameters are not enough.
_split(d::Truncated) =
    _split(Truncated, ntuple(i -> getfield(d, i), Val(fieldcount(typeof(d)))))
function _split(F, parts::Tuple)
    halves = map(_split, parts)
    shapes = map(last, halves)
    numbers = foldl((a, b) -> (a..., b...), map(first, halves); init = ())
    return numbers, _Shape{F, typeof(shapes)}(shapes)
end

# The value, and the numbers it did not use.
_join(::_Number, numbers) = first(numbers), Base.tail(numbers)
_join(c::_Constant, numbers) = c.value, numbers
function _join(shape::_Shape{F}, numbers) where {F}
    parts, rest = _join(shape.parts, numbers)
    return _make(F, parts), rest
end
_join(::Tuple{}, numbers) = (), numbers
function _join(shapes::Tuple, numbers)
    x, left = _join(first(shapes), numbers)
    xs, rest = _join(Base.tail(shapes), left)
    return (x, xs...), rest
end
_make(::Type{F}, parts) where {F <: NamedTuple} = F(parts)
_make(F, parts) = F(parts...)

end

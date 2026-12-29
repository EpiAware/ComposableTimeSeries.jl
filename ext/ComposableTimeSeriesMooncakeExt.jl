@doc raw"""
    ComposableTimeSeriesMooncakeExt

Marks the stored basis of an [`HSGP`](@ref ComposableTimeSeries.HSGP), and the
making of it, as constant for Mooncake.jl, so that a gradient does no work for
either.
"""
module ComposableTimeSeriesMooncakeExt

using ComposableTimeSeries: _Basis, _Grid, _Harmonics, _Knots, _basis_for,
    _combine, _fixed_grid, _frequencies, _in_gradient, _path, _spline_basis,
    _store, _sum, _summed, _table, _values
using LinearAlgebra: dot, mul!
using Mooncake: Mooncake, @foldable, @is_primitive, @zero_derivative, CoDual,
    Dual, IEEEFloat, MinimalCtx, NoRData, NoTangent, primal, tangent,
    zero_fcodual

@foldable Mooncake.tangent_type(::Type{<:_Basis}) = NoTangent
@foldable Mooncake.tangent_type(::Type{<:_Grid{true}}) = NoTangent
@is_primitive MinimalCtx Tuple{typeof(_in_gradient), AbstractFloat}
function Mooncake.frule!!(
        ::Dual{typeof(_in_gradient)}, ::Dual{<:AbstractFloat}
    )
    return Dual(true, NoTangent())
end
function Mooncake.rrule!!(
        ::CoDual{typeof(_in_gradient)}, c::CoDual{<:AbstractFloat}
    )
    return zero_fcodual(true), _ -> (NoRData(), zero(primal(c)))
end
@zero_derivative MinimalCtx Tuple{
    typeof(_store), Union{_Grid{true}, _Harmonics, _Knots},
}
# A boundary that Mooncake can follow is a float, and never comes here.
@zero_derivative MinimalCtx Tuple{typeof(_fixed_grid), Vararg}
@zero_derivative MinimalCtx Tuple{typeof(_spline_basis), Int, Int, Int}
@zero_derivative MinimalCtx Tuple{typeof(_frequencies), Type, _Basis, Any}
@zero_derivative MinimalCtx Tuple{typeof(_sum), _Basis, Any}
@zero_derivative MinimalCtx Tuple{typeof(_basis_for), Any, Any, _Basis}

# The derivative of a basis in its half width `L`, from
# `φ_j = sin(j a) / √L` with `a = π (x + L) / 2L`. Following the loop that fills
# the basis is slow.
function _table_slope(m, N, L)
    slope = Matrix{Float64}(undef, m, N)
    for t in 1:N
        x = t - (N + 1) / 2
        s, c = sincos(π * (x + L) / (2L))
        turn = -π * x / (2L^2)
        sin_j, cos_j = s, c
        for j in 1:m
            slope[j, t] = (j * cos_j * turn - sin_j / (2L)) / sqrt(L)
            sin_j, cos_j = sin_j * c + cos_j * s, cos_j * c - sin_j * s
        end
    end
    return slope
end
@is_primitive MinimalCtx Tuple{typeof(_table), Int, Int, Float64}
function Mooncake.frule!!(
        ::Dual{typeof(_table)}, m::Dual{Int}, N::Dual{Int}, L::Dual{Float64}
    )
    size = primal(m), primal(N), primal(L)
    return Dual(_table(size...), tangent(L) .* _table_slope(size...))
end
function Mooncake.rrule!!(
        ::CoDual{typeof(_table)}, m::CoDual{Int}, N::CoDual{Int},
        L::CoDual{Float64}
    )
    size = primal(m), primal(N), primal(L)
    table = zero_fcodual(_table(size...))
    function table_pullback(::NoRData)
        dL = dot(tangent(table), _table_slope(size...))
        return NoRData(), NoRData(), NoRData(), dL
    end
    return table, table_pullback
end

# The path is linear in the weights.
const _Table = Union{typeof(_values), typeof(_summed)}
const _Weights{T <: IEEEFloat} = Union{Vector{T}, Matrix{T}}
@is_primitive MinimalCtx Tuple{
    typeof(_path), _Weights, _Table, _Basis, UnitRange{Int},
}

function Mooncake.frule!!(
        ::Dual{typeof(_path)}, weights::Dual{<:_Weights}, table::Dual{<:_Table},
        basis::Dual{<:_Basis}, steps::Dual{UnitRange{Int}}
    )
    Φ = _basis_at(map(primal, (table, basis, steps, weights))...)
    return Dual(_combine(primal(weights), Φ), _combine(tangent(weights), Φ))
end

function Mooncake.rrule!!(
        ::CoDual{typeof(_path)}, weights::CoDual{<:_Weights},
        table::CoDual{<:_Table}, basis::CoDual{<:_Basis},
        steps::CoDual{UnitRange{Int}}
    )
    Φ = _basis_at(map(primal, (table, basis, steps, weights))...)
    path = zero_fcodual(_combine(primal(weights), Φ))
    function path_pullback(::NoRData)
        _add_pullback!(tangent(weights), tangent(path), Φ)
        return ntuple(_ -> NoRData(), Val(5))
    end
    return path, path_pullback
end

_basis_at(table, basis, steps, weights) =
    view(_basis_for(weights, table, basis), :, steps)
_add_pullback!(dw::Vector, dp, Φ) = mul!(dw, Φ, dp, true, true)
_add_pullback!(dw::Matrix, dp, Φ) = mul!(dw, dp, transpose(Φ), true, true)

end

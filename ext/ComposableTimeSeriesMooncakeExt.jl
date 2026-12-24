@doc raw"""
    ComposableTimeSeriesMooncakeExt

Marks the stored basis of an [`HSGP`](@ref ComposableTimeSeries.HSGP) as
constant for Mooncake.jl, so that a gradient does no work for it.
"""
module ComposableTimeSeriesMooncakeExt

using ComposableTimeSeries: _Basis, _Grid, _combine, _frequencies, _path,
    _store, _sum, _summed, _values
using LinearAlgebra: mul!
using Mooncake: Mooncake, @foldable, @is_primitive, @zero_derivative, CoDual,
    Dual, MinimalCtx, NoRData, NoTangent, primal, tangent, zero_fcodual

@foldable Mooncake.tangent_type(::Type{<:_Basis}) = NoTangent
@zero_derivative MinimalCtx Tuple{typeof(_store), _Grid}
@zero_derivative MinimalCtx Tuple{typeof(_frequencies), _Basis}
@zero_derivative MinimalCtx Tuple{typeof(_values), _Basis}
@zero_derivative MinimalCtx Tuple{typeof(_summed), _Basis}
@zero_derivative MinimalCtx Tuple{typeof(_sum), _Basis, Any}

# The path is linear in the weights.
const _Table = Union{typeof(_values), typeof(_summed)}
const _Weights = Union{Vector{Float64}, Matrix{Float64}}
@is_primitive MinimalCtx Tuple{
    typeof(_path), _Weights, _Table, _Basis, UnitRange{Int},
}

function Mooncake.frule!!(
        ::Dual{typeof(_path)}, weights::Dual{<:_Weights}, table::Dual{<:_Table},
        basis::Dual{<:_Basis}, steps::Dual{UnitRange{Int}}
    )
    Φ = _steps_of(table, basis, steps)
    return Dual(_combine(primal(weights), Φ), _combine(tangent(weights), Φ))
end

function Mooncake.rrule!!(
        ::CoDual{typeof(_path)}, weights::CoDual{<:_Weights},
        table::CoDual{<:_Table}, basis::CoDual{<:_Basis},
        steps::CoDual{UnitRange{Int}}
    )
    Φ = _steps_of(table, basis, steps)
    path = zero_fcodual(_combine(primal(weights), Φ))
    function path_pullback(::NoRData)
        _add_pullback!(tangent(weights), tangent(path), Φ)
        return ntuple(_ -> NoRData(), Val(5))
    end
    return path, path_pullback
end

function _steps_of(table, basis, steps)
    return view(primal(table)(primal(basis)), :, primal(steps))
end
_add_pullback!(dw::Vector, dp, Φ) = mul!(dw, Φ, dp, true, true)
_add_pullback!(dw::Matrix, dp, Φ) = mul!(dw, dp, transpose(Φ), true, true)

end

@doc raw"""
    ComposableTimeSeriesEnzymeCoreExt

Marks the stored basis of an [`HSGP`](@ref ComposableTimeSeries.HSGP) as
constant for Enzyme.jl, so that it can differentiate a function that holds one.
"""
module ComposableTimeSeriesEnzymeCoreExt

using ComposableTimeSeries: _Basis
using EnzymeCore: EnzymeRules

EnzymeRules.inactive_type(::Type{<:_Basis}) = true

end

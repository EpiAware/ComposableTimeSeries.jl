@doc raw"""
    ComposableTimeSeriesEnzymeCoreExt

Marks the stored basis of an [`HSGP`](@ref ComposableTimeSeries.HSGP) as
constant for Enzyme.jl, so that it can differentiate a function that holds one
or a Wren.jl model that takes one.
"""
module ComposableTimeSeriesEnzymeCoreExt

using ComposableTimeSeries: ComposableTimeSeries, AbstractBlock, _Basis,
    _Grid, _frequencies, _move_constant, _store, _sum, _summed, _values
using EnzymeCore: Const, EnzymeRules, within_autodiff

EnzymeRules.inactive_type(::Type{<:_Basis}) = true
ComposableTimeSeries._in_gradient(::AbstractFloat) = within_autodiff()
EnzymeRules.inactive(::typeof(_store), ::_Grid{true}) = nothing
EnzymeRules.inactive(::typeof(_frequencies), ::Type, ::_Basis, series) = nothing
EnzymeRules.inactive(::typeof(_values), ::_Basis) = nothing
EnzymeRules.inactive(::typeof(_summed), ::_Basis) = nothing
EnzymeRules.inactive(::typeof(_sum), ::_Basis, args...) = nothing
EnzymeRules.inactive(::typeof(_move_constant), args...) = nothing

# Wren copies the arguments of a model for Enzyme, which has no rule in forward
# mode for a constant copy of a constant.
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, f::Const{typeof(deepcopy)},
        ::Type{<:Const}, block::Const{<:AbstractBlock}
    )
    return EnzymeRules.needs_primal(config) ? f.val(block.val) : nothing
end

end

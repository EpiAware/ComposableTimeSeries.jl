@doc raw"""
    ComposableTimeSeriesAdaptExt

Moves the operators of a covariate effect to a device with
`Adapt.adapt`, as for any ComposableRecurrences operator.
"""
module ComposableTimeSeriesAdaptExt

using Adapt: Adapt, adapt
using ComposableTimeSeries: ComposableTimeSeries

function Adapt.adapt_structure(to, e::ComposableTimeSeries._Effect)
    return ComposableTimeSeries._Effect(adapt(to, e.op))
end

end

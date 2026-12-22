@doc raw"""
    ComposableTimeSeriesGPUArraysCoreExt

Scores observations held on a GPU device in one reduction.
"""
module ComposableTimeSeriesGPUArraysCoreExt

using ComposableTimeSeries: ComposableTimeSeries
using DensityInterface: logdensityof
using GPUArraysCore: AbstractGPUArray

function ComposableTimeSeries._observation_sum(obs, θ, μ::AbstractGPUArray, y)
    return sum(map((m, v) -> logdensityof(obs(m, θ), v), μ, y))
end

end

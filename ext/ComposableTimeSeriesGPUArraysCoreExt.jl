@doc raw"""
    ComposableTimeSeriesGPUArraysCoreExt

Scores observations held on a GPU device in one reduction, and moves the basis
of an [`HSGP`](@ref ComposableTimeSeries.HSGP) to the device of its weights.
"""
module ComposableTimeSeriesGPUArraysCoreExt

using ComposableTimeSeries: ComposableTimeSeries
using DensityInterface: logdensityof
using GPUArraysCore: AbstractGPUArray

function ComposableTimeSeries._observation_sum(obs, θ, μ::AbstractGPUArray, y)
    return sum(map((m, v) -> logdensityof(obs(m, θ), v), μ, y))
end

function ComposableTimeSeries._move(Φ, β::AbstractGPUArray)
    return copyto!(similar(β, eltype(Φ), size(Φ)), Matrix(Φ))
end

end

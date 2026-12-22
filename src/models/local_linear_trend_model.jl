@doc raw"""
    LocalLinearTrendModel(; damped = false)

A local linear trend model: a [`LocalTrend`](@ref) plus irregular noise,
`add(trend = LocalTrend(; damped), irregular = WhiteNoise())`.
With `damped = true` it is the damped trend model.

Parameters: `trend = (; σ_level, σ_slope)`, with `φ` when damped, and
`irregular = (; σ)`.

# Examples

```jldoctest
using ComposableTimeSeries: LocalLinearTrendModel, parameter_space
keys(parameter_space(LocalLinearTrendModel(; damped = true)))

# output

(:trend, :irregular)
```
"""
function LocalLinearTrendModel(; damped::Bool = false)
    return add(trend = LocalTrend(; damped), irregular = WhiteNoise())
end

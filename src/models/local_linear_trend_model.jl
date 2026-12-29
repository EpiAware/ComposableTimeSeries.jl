@doc raw"""
    LocalLinearTrendModel(; damped = false)

A local linear trend model: a [`LocalTrend`](@ref) plus irregular noise,
`add(trend = LocalTrend(; damped), irregular = WhiteNoise())`.

Parameters: `trend = (; σ_level, σ_slope)`, with `φ` when damped, and
`irregular = (; σ)`.

# Keyword Arguments
- `damped`: whether the slope shrinks towards zero at each step.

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

@doc raw"""
    BasicStructuralModel(s; seasonal = DummySeasonal(s))

The basic structural model: a local linear trend, a seasonal of period `s`
and irregular noise,
`add(trend = LocalTrend(), season = seasonal, irregular = WhiteNoise())`.
Pass `seasonal = TrigSeasonal(s)` for the trigonometric form.

Parameters: `trend = (; σ_level, σ_slope)`, `season = (; σ)` and
`irregular = (; σ)`.

# Arguments
- `s`: the seasonal period.

# Keyword Arguments
- `seasonal`: the seasonal block.

# Examples

```jldoctest
using ComposableTimeSeries: BasicStructuralModel, parameter_space
keys(parameter_space(BasicStructuralModel(12)))

# output

(:trend, :season, :irregular)
```
"""
function BasicStructuralModel(s::Integer; seasonal = DummySeasonal(s))
    return add(
        trend = LocalTrend(), season = seasonal, irregular = WhiteNoise()
    )
end

@doc raw"""
    LocalLevelModel()

A local level model: a random walk level plus irregular noise,
`add(level = RandomWalk(), irregular = WhiteNoise())`.

Parameters: `level = (; σ)` and `irregular = (; σ)`.

# Examples

```jldoctest
using ComposableTimeSeries: LocalLevelModel, parameter_space
keys(parameter_space(LocalLevelModel()))

# output

(:level, :irregular)
```
"""
LocalLevelModel() = add(level = RandomWalk(), irregular = WhiteNoise())

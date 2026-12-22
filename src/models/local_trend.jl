@doc raw"""
    LocalTrend(; damped = false)

A local linear trend: a level and a slope, each with its own noise,

```math
\mu_t = \mu_{t-1} + \beta_{t-1} + \sigma_\mu \epsilon_{1,t}, \quad
\beta_t = \phi \beta_{t-1} + \sigma_\beta \epsilon_{2,t},
```

with output ``\mu_t``, and ``\phi = 1`` unless `damped = true`.
The draws are a `2 × T` matrix, level first; the history is the level and
slope before the first step, a `2 × 1` matrix.
It has no inverse, so its likelihood needs a filter:
`model(θ; filter = KalmanFilter(), cov)` with GeneralisedFilters.jl
loaded.

Parameters: `σ_level` and `σ_slope` positive, and with damping `φ` in
``(0, 1)``.
As for [`AR`](@ref), `φ` is limited only by its transformation, so a value
set directly above one gives an explosive path without an error.

# Examples

```jldoctest
using ComposableTimeSeries: LocalTrend, simulate
ε = [0.0 0.0 0.0; 1.0 0.0 0.0]
simulate(LocalTrend(), (σ_level = 1.0, σ_slope = 1.0), ε)

# output

3-element Vector{Float64}:
 0.0
 1.0
 2.0
```
"""
struct LocalTrend{D} <: _StateBlock end
LocalTrend(; damped::Bool = false) = LocalTrend{damped}()

parameter_space(::LocalTrend{false}) = (σ_level = asℝ₊, σ_slope = asℝ₊)
parameter_space(::LocalTrend{true}) = (σ_level = asℝ₊, σ_slope = asℝ₊, φ = as𝕀)
noise_scale(::LocalTrend, θ) = [θ.σ_level, θ.σ_slope]
_damping(::LocalTrend{false}, θ) = one(θ.σ_slope)
_damping(::LocalTrend{true}, θ) = θ.φ
function _transition(b::LocalTrend, θ)
    φ = _damping(b, θ)
    return [one(φ) one(φ); zero(φ) φ]
end
_observation(::LocalTrend) = [1, 0]

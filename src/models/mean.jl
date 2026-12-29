@doc raw"""
    Mean()

A mean added to the series: ``y_t = \mu + x_t`` for the input ``x``.

It has no noise, so it follows another block in a [`chain`](@ref), as
`chain(AR(1), Mean())`.
[`ARIMA`](@ref) and [`SARIMA`](@ref) take `mean = true` for one.

Parameter: `μ`, on the real line.

# Examples

```jldoctest
using ComposableTimeSeries: AR, Mean, chain, simulate
model = chain(AR(1), Mean())
simulate(model, (φ = [0.5], σ = 1.0, μ = 10.0), [1.0, 0.0])

# output

2-element Vector{Float64}:
 11.0
 10.5
```
"""
struct Mean <: AbstractBlock end

parameter_space(::Mean) = (; μ = asℝ)
nhistory(::Mean) = 0
build(::Mean, θ) = (forward = _Shift(θ.μ), inverse = _Shift(-θ.μ))

struct _Shift{T <: Number}
    by::T
end
_run(s::_Shift, x, history) = x .+ s.by
_forward_resume(s::_Shift, x, history) = (_run(s, x, history), history)
_read_history(::_Shift, inverse, y, history) = history

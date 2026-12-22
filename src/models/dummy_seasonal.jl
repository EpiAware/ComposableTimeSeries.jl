@doc raw"""
    DummySeasonal(s)

A dummy seasonal of period `s`, whose last `s` values sum to the noise:

```math
\gamma_t = -\sum_{j=1}^{s-1} \gamma_{t-j} + u_t,
```

where ``u_t`` is the input plus ``\sigma \epsilon_t``.

Parameters: `σ` positive.
The history is the last `s - 1` values.

# Examples

```jldoctest
using ComposableTimeSeries: DummySeasonal, simulate
simulate(DummySeasonal(3), (; σ = 1.0), [1.0, 2.0, 0.0, 0.0])

# output

4-element Vector{Float64}:
  1.0
  1.0
 -2.0
  1.0
```
"""
struct DummySeasonal <: AbstractBlock
    s::Int
    function DummySeasonal(s::Integer)
        s >= 2 || throw(ArgumentError("a seasonal period must be at least 2"))
        return new(Int(s))
    end
end

parameter_space(::DummySeasonal) = (; σ = asℝ₊)
nhistory(b::DummySeasonal) = b.s - 1
nnoise(::DummySeasonal) = 1
noise_scale(::DummySeasonal, θ) = θ.σ
function build(b::DummySeasonal, θ)
    return (
        forward = Recurrence(fill(-1, b.s - 1)),
        inverse = Convolution(fill(1, b.s)),
    )
end

function statespace(b::DummySeasonal, θ)
    m = b.s - 1
    T = [_companion(i, j, -one(θ.σ)) for i in 1:m, j in 1:m]
    return _scalar_statespace(T, θ.σ)
end

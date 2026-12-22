@doc raw"""
    TrigSeasonal(s)

A trigonometric seasonal of period `s`: one stochastic rotation for each
harmonic ``j = 1, \dots, \lfloor s/2 \rfloor`` at frequency
``\lambda_j = 2 \pi j / s``, every state with noise of scale ``\sigma``,
and output the sum of the first state of each harmonic.
For even `s` the last harmonic has one state, so there are `s - 1` states.
The draws are an `(s - 1) × T` matrix and the history an `(s - 1) × 1`
matrix.

Parameters: `σ` positive.

# Examples

```jldoctest
using ComposableTimeSeries: TrigSeasonal, simulate
y = simulate(TrigSeasonal(4), (; σ = 1.0), [1.0 0.0 0.0 0.0; zeros(2, 4)])
round.(y; digits = 12) .+ 0.0

# output

4-element Vector{Float64}:
  1.0
  0.0
 -1.0
  0.0
```
"""
struct TrigSeasonal <: _StateBlock
    s::Int
    function TrigSeasonal(s::Integer)
        s >= 2 || throw(ArgumentError("a seasonal period must be at least 2"))
        return new(Int(s))
    end
end

parameter_space(::TrigSeasonal) = (; σ = asℝ₊)
noise_scale(b::TrigSeasonal, θ) = fill(θ.σ, b.s - 1)
function _transition(b::TrigSeasonal, θ)
    blocks = map(1:(b.s ÷ 2)) do j
        λ = 2π * j / b.s
        2j == b.s ? fill(cos(λ), 1, 1) : [cos(λ) sin(λ); -sin(λ) cos(λ)]
    end
    return _blockdiag(blocks...) .* one(θ.σ)
end
function _observation(b::TrigSeasonal)
    return reduce(vcat, (2j == b.s ? [1] : [1, 0] for j in 1:(b.s ÷ 2)))
end

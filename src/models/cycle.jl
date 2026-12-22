@doc raw"""
    Cycle()

A stochastic cycle: a damped rotation of two states with frequency
``\lambda`` and damping ``\rho``, each state with noise of scale ``\sigma``,

```math
\begin{pmatrix} c_t \\ c^*_t \end{pmatrix} = \rho
\begin{pmatrix} \cos\lambda & \sin\lambda \\ -\sin\lambda & \cos\lambda
\end{pmatrix}
\begin{pmatrix} c_{t-1} \\ c^*_{t-1} \end{pmatrix} + \sigma \epsilon_t,
```

with output ``c_t``.
The draws are a `2 × T` matrix and the history a `2 × 1` matrix.

Parameters: `ρ` in ``(0, 1)``, `λ` in ``(0, \pi)`` and `σ` positive.

# Examples

```jldoctest
using ComposableTimeSeries: Cycle, simulate
y = simulate(Cycle(), (ρ = 1.0, λ = π / 2, σ = 1.0), [1.0 0.0; 0.0 0.0])
round.(y) .+ 0.0

# output

2-element Vector{Float64}:
 1.0
 0.0
```
"""
struct Cycle <: _StateBlock end

# `as(Real, 0, π)` picks a formula by the sign of its argument, so a compiled
# ReverseDiff tape is wrong once that sign changes.
parameter_space(::Cycle) =
    (ρ = as𝕀, λ = TVScale(float(π)) ∘ as𝕀, σ = asℝ₊)
noise_scale(::Cycle, θ) = [θ.σ, θ.σ]
function _transition(::Cycle, θ)
    c, s = θ.ρ * cos(θ.λ), θ.ρ * sin(θ.λ)
    return [c s; -s c]
end
_observation(::Cycle) = [1, 0]
_can_be_stationary(::Cycle) = true

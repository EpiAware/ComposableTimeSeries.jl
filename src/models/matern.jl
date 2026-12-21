@doc raw"""
    Matern(ν)

A Gaussian process with a Matérn covariance of smoothness `ν`, which is
1/2, 3/2 or 5/2, observed at unit steps through its exact state-space form
(Hartikainen and Särkkä 2010):

```math
k(r) = \sigma^2 \frac{2^{1-\nu}}{\Gamma(\nu)}
    \left(\frac{\sqrt{2\nu}\, r}{\ell}\right)^{\nu}
    K_\nu\!\left(\frac{\sqrt{2\nu}\, r}{\ell}\right).
```

The state holds the process and its first ``\nu - 1/2`` derivatives, with
output the process.
Each step multiplies the state by ``A = e^{F}`` and adds noise of
covariance ``P_\infty - A P_\infty A^\top``, where ``F`` is the companion
matrix of the process and ``P_\infty`` its stationary covariance, so a
state drawn from ``P_\infty`` stays stationary.
`ν = 1/2` is an Ornstein-Uhlenbeck process, an AR(1) with
``\phi = e^{-1/\ell}``.
The draws are a `(ν + 1/2) × T` matrix; the history is the state before
the first step.
Its likelihood needs a filter: `model(θ; filter = KalmanFilter(), cov)`
with GeneralisedFilters.jl loaded, and `cov` the stationary covariance,
`statespace(model, θ).P`, for a stationary start.

Parameters: `σ`, the marginal standard deviation, and `ℓ`, the length
scale in steps, both positive.

# Arguments
- `ν`: the smoothness, 1/2, 3/2 or 5/2.

# Examples

```jldoctest
using ComposableTimeSeries: Matern, statespace
round.(statespace(Matern(1 / 2), (σ = 1.0, ℓ = 2.0)).T; digits = 4)

# output

1×1 Matrix{Float64}:
 0.6065
```
"""
struct Matern{P} <: _StateBlock end
function Matern(ν::Real)
    ν in (1 / 2, 3 / 2, 5 / 2) ||
        throw(ArgumentError("ν must be 1/2, 3/2 or 5/2, got $ν"))
    return Matern{Int(ν + 1 / 2)}()
end

parameters(::Matern) = (σ = asℝ₊, ℓ = asℝ₊)
_observation(::Matern{P}) where {P} = [i == 1 ? 1 : 0 for i in 1:P]

# `F + λ I` is nilpotent, as `F` has the single eigenvalue `-λ`, so
# `e^F = e^{-λ} Σ_{j < P} N^j / j!` with `N = F + λ I`.
function _transition(b::Matern{P}, θ) where {P}
    λ = sqrt(2P - 1) / θ.ℓ
    N = _matern_drift(b, λ) + _identity(λ, P) * λ
    term, A = _identity(λ, P), _identity(λ, P)
    for j in 1:(P - 1)
        term = term * N / j
        A = A + term
    end
    return exp(-λ) * A
end

_identity(x, P) = [i == j ? one(x) : zero(x) for i in 1:P, j in 1:P]

# The companion matrix of `(d/dt + λ)^P`.
function _matern_drift(::Matern{P}, λ) where {P}
    c = [binomial(P, j - 1) * λ^(P - j + 1) for j in 1:P]
    return [
        i < P ? (j == i + 1 ? one(λ) : zero(λ)) : -c[j]
            for i in 1:P, j in 1:P
    ]
end

function _stationary_cov(::Matern{1}, σ, λ)
    return fill(σ^2, 1, 1)
end
function _stationary_cov(::Matern{2}, σ, λ)
    z = zero(σ)
    return [σ^2 z; z λ^2 * σ^2]
end
function _stationary_cov(::Matern{3}, σ, λ)
    z, κ = zero(σ), λ^2 * σ^2 / 3
    return [σ^2 z -κ; z κ z; -κ z λ^4 * σ^2]
end

function _matern_arrays(b::Matern{P}, θ) where {P}
    λ = sqrt(2P - 1) / θ.ℓ
    A = _transition(b, θ)
    P∞ = _stationary_cov(b, θ.σ, λ)
    return A, P∞, P∞ - A * P∞ * permutedims(A)
end

# Correlated noise across the states: the lower Cholesky factor of its
# covariance times standard draws.
function _noise_to_states(b::Matern, θ, ε)
    _, _, Q = _matern_arrays(b, θ)
    return _lower_cholesky(b, Q) * ε
end

function statespace(b::Matern{P}, θ) where {P}
    A, P∞, Q = _matern_arrays(b, θ)
    return (T = A, R = _identity(θ.σ, P), Q = Q, Z = _observation(b), P = P∞)
end

# The lower Cholesky factor of the noise covariance, written out for each
# number of states.
_lower_cholesky(::Matern{1}, Q) = fill(sqrt(Q[1, 1]), 1, 1)
function _lower_cholesky(::Matern{2}, Q)
    l11 = sqrt(Q[1, 1])
    l21 = Q[2, 1] / l11
    return [l11 zero(l11); l21 sqrt(Q[2, 2] - l21^2)]
end
function _lower_cholesky(::Matern{3}, Q)
    l11 = sqrt(Q[1, 1])
    l21, l31 = Q[2, 1] / l11, Q[3, 1] / l11
    l22 = sqrt(Q[2, 2] - l21^2)
    l32 = (Q[3, 2] - l31 * l21) / l22
    z = zero(l11)
    return [l11 z z; l21 l22 z; l31 l32 sqrt(Q[3, 3] - l31^2 - l32^2)]
end

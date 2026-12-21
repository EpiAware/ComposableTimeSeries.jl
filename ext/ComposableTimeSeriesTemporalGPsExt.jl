@doc raw"""
    ComposableTimeSeriesTemporalGPsExt

Matérn Gaussian processes as state-space blocks,
[`StateSpaceGP`](@ref ComposableTimeSeries.StateSpaceGP), from the
stochastic differential equations of TemporalGPs.jl.
"""
module ComposableTimeSeriesTemporalGPsExt

using ComposableTimeSeries: ComposableTimeSeries, _StateBlock
using KernelFunctions: KernelFunctions, Matern12Kernel, Matern32Kernel,
    Matern52Kernel
using LinearAlgebra: I
using TemporalGPs: TemporalGPs, ArrayStorage, to_sde
using TransformVariables: asℝ₊

const _MATERN = Union{Matern12Kernel, Matern32Kernel, Matern52Kernel}

# A Matérn process with `P` states. The block keeps the kernel's type
# alone, so it holds no data.
struct _StateSpaceGP{P, K} <: _StateBlock end

function ComposableTimeSeries.StateSpaceGP(kernel::_MATERN)
    F, _, _ = to_sde(kernel, ArrayStorage(Float64))
    return _StateSpaceGP{size(F, 1), typeof(kernel).name.wrapper}()
end
_kernel(::_StateSpaceGP{P, K}) where {P, K} = K()
function ComposableTimeSeries.StateSpaceGP(kernel::KernelFunctions.Kernel)
    throw(
        ArgumentError(
            "StateSpaceGP takes `Matern12Kernel()`, `Matern32Kernel()` or " *
                "`Matern52Kernel()`, with unit length scale and variance; " *
                "`σ` and `ℓ` are its parameters"
        )
    )
end

function ComposableTimeSeries.parameters(::_StateSpaceGP)
    return (σ = asℝ₊, ℓ = asℝ₊)
end
ComposableTimeSeries.nnoise(::_StateSpaceGP{P}) where {P} = P
function ComposableTimeSeries._observation(::_StateSpaceGP{P}) where {P}
    return [i == 1 ? 1 : 0 for i in 1:P]
end

# The drift at unit length scale, with the single eigenvalue `-√(2ν)`, and
# the stationary covariance at unit length scale and variance.
function _drift(b::_StateSpaceGP)
    return Matrix(first(to_sde(_kernel(b), ArrayStorage(Float64))))
end
function _unit_stationary(b::_StateSpaceGP)
    x = TemporalGPs.stationary_distribution(
        _kernel(b), ArrayStorage(Float64)
    )
    return Matrix(x.P)
end

# With length scale `ℓ` the state is the process and its derivatives in
# steps, so the drift is `D F D⁻¹ / ℓ` with `D = diag(ℓ^(1 - i))`, and
# the transition `D e^{F / ℓ} D⁻¹`. `F / ℓ + λ I` is nilpotent with
# `λ = √(2ν) / ℓ`, so `e^{F / ℓ} = e^{-λ} Σ_{j < P} N^j / j!` with
# `N = F / ℓ + λ I`.
function ComposableTimeSeries._transition(b::_StateSpaceGP{P}, θ) where {P}
    λ = sqrt(2P - 1) / θ.ℓ
    F = _drift(b)
    N = [F[i, j] / θ.ℓ + (i == j ? λ : zero(λ)) for i in 1:P, j in 1:P]
    term = [i == j ? one(λ) : zero(λ) for i in 1:P, j in 1:P]
    E = term
    for j in 1:(P - 1)
        term = term * N / j
        E = E + term
    end
    return _rescale(E, λ, θ.ℓ)
end
# `e^{-λ} D E D⁻¹`, with `E` an argument so the loop above does not box it.
function _rescale(E, λ, ℓ)
    P = size(E, 1)
    return [exp(-λ) * E[i, j] * ℓ^(j - i) for i in 1:P, j in 1:P]
end

# The derivatives scale as `1 / ℓ` per order, and the process by `σ`.
function _stationary(b::_StateSpaceGP{P}, θ) where {P}
    s = [θ.σ / θ.ℓ^(i - 1) for i in 1:P]
    return s .* _unit_stationary(b) .* permutedims(s)
end

function _step_covariance(b::_StateSpaceGP, θ)
    A = ComposableTimeSeries._transition(b, θ)
    P∞ = _stationary(b, θ)
    return A, P∞, P∞ - A * P∞ * permutedims(A)
end

# Correlated noise across the states: the lower Cholesky factor of the step
# covariance times standard draws.
function ComposableTimeSeries._noise_to_states(b::_StateSpaceGP, θ, ε)
    _, _, Q = _step_covariance(b, θ)
    return ComposableTimeSeries._mix(ComposableTimeSeries._psd_cholesky(Q), ε)
end

function ComposableTimeSeries.statespace(b::_StateSpaceGP{P}, θ) where {P}
    A, P∞, Q = _step_covariance(b, θ)
    R = Matrix{eltype(A)}(I, P, P)
    Z = ComposableTimeSeries._observation(b)
    return (T = A, R = R, Q = Q, Z = Z, P = P∞)
end

function Base.show(io::IO, b::_StateSpaceGP)
    return print(io, "StateSpaceGP(", _kernel(b), ")")
end

end

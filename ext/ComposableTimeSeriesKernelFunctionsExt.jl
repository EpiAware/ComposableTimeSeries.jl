@doc raw"""
    ComposableTimeSeriesKernelFunctionsExt

Hilbert space Gaussian process blocks, [`HSGP`](@ref
ComposableTimeSeries.HSGP), weighted by the spectral densities of
KernelFunctions.jl kernels.
"""
module ComposableTimeSeriesKernelFunctionsExt

using ComposableTimeSeries: ComposableTimeSeries, AbstractBlock
using KernelFunctions: KernelFunctions, SqExponentialKernel,
    ExponentialKernel, Matern32Kernel, Matern52Kernel
using TransformVariables: as, asℝ, asℝ₊

# The spectral density over ordinary frequency `ξ` of a kernel with unit
# length scale and variance, `k(τ) = ∫ S(ξ) exp(2πiξτ) dξ`. The Matérn
# densities are
# `2√π Γ(ν + 1/2) (2ν)^ν / Γ(ν) (2ν + 4π²ξ²)^-(ν + 1/2)`.
_density(::SqExponentialKernel, ξ) = sqrt(2π) * exp(-2π^2 * ξ^2)
_density(::ExponentialKernel, ξ) = 2 / (1 + 4π^2 * ξ^2)
_density(::Matern32Kernel, ξ) = 4 * 3^(3 / 2) / (3 + 4π^2 * ξ^2)^2
_density(::Matern52Kernel, ξ) = 16 / 3 * 5^(5 / 2) / (5 + 4π^2 * ξ^2)^3
const _KERNELS = Union{
    SqExponentialKernel, ExponentialKernel, Matern32Kernel, Matern52Kernel,
}

# The kernel at unit length scale, the number of basis functions and of
# steps, and the boundary of the basis.
struct _HSGP{K, T} <: AbstractBlock
    kernel::K
    m::Int
    n::Int
    L::T
end

# The square roots of the Laplacian eigenvalues, and the basis at the
# centred steps.
_frequencies(b::_HSGP) = [π * j / (2b.L) for j in 1:b.m]
function _basis(b::_HSGP)
    x = (1:b.n) .- (b.n + 1) / 2
    ω = _frequencies(b)
    return [sin(ω[j] * (x[t] + b.L)) / sqrt(b.L) for t in 1:b.n, j in 1:b.m]
end

function ComposableTimeSeries.HSGP(
        kernel::_KERNELS; m::Integer, n::Integer, c::Real = 1.5
    )
    m >= 1 || throw(ArgumentError("an HSGP needs at least one basis function"))
    n >= 2 || throw(ArgumentError("an HSGP needs at least two steps"))
    c > 1 || throw(ArgumentError("the boundary factor `c` must exceed 1"))
    return _HSGP(kernel, Int(m), Int(n), c * (n - 1) / 2)
end
function ComposableTimeSeries.HSGP(kernel::KernelFunctions.Kernel; kwargs...)
    throw(
        ArgumentError(
            "HSGP takes `SqExponentialKernel()`, `ExponentialKernel()`, " *
                "`Matern32Kernel()` or `Matern52Kernel()`, with unit length " *
                "scale and variance; `ℓ` and `σ` are its parameters"
        )
    )
end

function ComposableTimeSeries.parameter_space(b::_HSGP)
    return (ℓ = asℝ₊, σ = asℝ₊, β = as(Vector, asℝ, b.m))
end
ComposableTimeSeries.nhistory(::_HSGP) = 0
ComposableTimeSeries._runs_operators(::_HSGP) = false

function ComposableTimeSeries.build(b::_HSGP, θ)
    scale = _scales(b.kernel, _frequencies(b), θ.ℓ, θ.σ)
    return (forward = scale, inverse = nothing)
end

function ComposableTimeSeries._simulate(
        b::_HSGP, θ, ε, input, history, operators
    )
    ε === nothing || throw(
        ArgumentError(
            "an HSGP has no noise; its weights `β` are parameters, so pass " *
                "`nothing` for its draws"
        )
    )
    input === nothing || throw(ArgumentError("an HSGP takes no input"))
    length(θ.β) == b.m || throw(
        DimensionMismatch("`β` needs $(b.m) values, one per basis function")
    )
    return _basis(b) * (operators.forward .* θ.β)
end

# The weight of each basis function. At angular frequency `ω` and length
# scale `ℓ` the density is `ℓ S(ℓ ω / 2π)`.
function _scales(k, ω, ℓ, σ)
    return σ .* sqrt.(ℓ .* _density.(Ref(k), ℓ .* ω ./ (2π)))
end

function ComposableTimeSeries._innovations(
        ::_HSGP, θ, y, input, history, operators
    )
    throw(
        ArgumentError(
            "an HSGP has no noise to recover; score observations of it " *
                "with observe(block, obs)"
        )
    )
end
function ComposableTimeSeries._resume(
        ::_HSGP, θ, ε, input, history, operators
    )
    throw(ArgumentError("forecasting an HSGP is not supported"))
end

function Base.show(io::IO, b::_HSGP)
    m = b.m
    return print(
        io, "HSGP(", b.kernel, "; m = ", m, ", n = ",
        b.n, ")"
    )
end

end

@doc raw"""
    ComposableTimeSeriesKernelFunctionsExt

The spectral densities of KernelFunctions.jl kernels, for [`HSGP`](@ref
ComposableTimeSeries.HSGP) blocks.
"""
module ComposableTimeSeriesKernelFunctionsExt

using ComposableTimeSeries: ComposableTimeSeries, HSGP, _precision
using KernelFunctions: KernelFunctions, SqExponentialKernel,
    ExponentialKernel, Matern32Kernel, Matern52Kernel

# The square root of the spectral density over ordinary frequency `ξ` of a
# kernel with unit length scale and variance, `k(τ) = ∫ S(ξ) exp(2πiξτ) dξ`.
# The Matérn densities are
# `2√π Γ(ν + 1/2) (2ν)^ν / Γ(ν) (2ν + 4π²ξ²)^-(ν + 1/2)`.
# The constants are in the precision of `ξ`, so `Float32` stays so.
_root(::Type{SqExponentialKernel}, ξ) =
    _constant(ξ, (2π)^(1 / 4)) * exp(-_constant(ξ, π^2) * ξ^2)
_root(::Type{ExponentialKernel}, ξ) =
    sqrt(2 / (1 + _constant(ξ, 4π^2) * ξ^2))
_root(::Type{Matern32Kernel}, ξ) =
    _constant(ξ, 2 * 3^(3 / 4)) / (3 + _constant(ξ, 4π^2) * ξ^2)
function _root(::Type{Matern52Kernel}, ξ)
    power = 5 + _constant(ξ, 4π^2) * ξ^2
    return _constant(ξ, 4 / sqrt(3) * 5^(5 / 4)) / (sqrt(power) * power)
end
_constant(ξ, c) = _precision(ξ)(c)

# A kernel as a spectral density. It keeps the type alone, as a kernel holds a
# number in its metric, and an HSGP that holds one cannot store its basis.
struct _KernelDensity{K} end
ComposableTimeSeries._root_density(::_KernelDensity{K}, ξ) where {K} =
    _root(K, ξ)
Base.show(io::IO, ::_KernelDensity{K}) where {K} = print(io, nameof(K), "()")

for K in (
        :SqExponentialKernel, :ExponentialKernel, :Matern32Kernel,
        :Matern52Kernel,
    )
    @eval ComposableTimeSeries.HSGP(::$K; kwargs...) =
        HSGP(_KernelDensity{$K}(); kwargs...)
end
function ComposableTimeSeries.HSGP(kernel::KernelFunctions.Kernel; kwargs...)
    throw(
        ArgumentError(
            "HSGP takes `SqExponentialKernel()`, `ExponentialKernel()`, " *
                "`Matern32Kernel()`, `Matern52Kernel()` or a function for " *
                "the spectral density, with unit length scale and variance; " *
                "`ℓ` and `σ` are its parameters"
        )
    )
end

end

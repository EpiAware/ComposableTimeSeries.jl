@doc raw"""
    ComposableTimeSeriesKernelFunctionsExt

The spectral densities of KernelFunctions.jl kernels, for [`HSGP`](@ref
ComposableTimeSeries.HSGP) blocks.
"""
module ComposableTimeSeriesKernelFunctionsExt

using ComposableTimeSeries: ComposableTimeSeries, HSGP
using KernelFunctions: KernelFunctions, SqExponentialKernel,
    ExponentialKernel, Matern32Kernel, Matern52Kernel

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

# A kernel as a function from a frequency to its density.
struct _KernelDensity{K <: _KERNELS}
    kernel::K
end
(d::_KernelDensity)(ξ) = _density(d.kernel, ξ)
Base.show(io::IO, d::_KernelDensity) = print(io, d.kernel)

function ComposableTimeSeries.HSGP(kernel::_KERNELS; kwargs...)
    return HSGP(_KernelDensity(kernel); kwargs...)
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

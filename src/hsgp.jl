@doc raw"""
    HSGP(kernel; m, n, c = 1.5)

A Gaussian process over `n` steps in the Hilbert space approximation of
Riutort-Mayol et al. (2023): `m` basis functions of the Laplacian on
``[-L, L]``, weighted by the spectral density of `kernel`,

```math
f_t = \sum_{j=1}^m \phi_j(x_t) \sqrt{\sigma^2 S_\ell(\sqrt{\lambda_j})}
\, \beta_j, \quad
\phi_j(x) = \frac{\sin(\sqrt{\lambda_j} (x + L))}{\sqrt{L}}, \quad
\sqrt{\lambda_j} = \frac{\pi j}{2L},
```

with the steps centred, ``x_t = t - (n + 1) / 2``, and
``L = c (n - 1) / 2``.
``S_\ell`` is the spectral density of `kernel` with length scale ``\ell``,
so the covariance of ``f`` approaches ``\sigma^2 k_\ell`` as `m` grows.

The weights ``\beta`` are parameters with standard normal priors, so a
sampler draws the latent path, as for counts through [`observe`](@ref).
The block has no noise and takes no draws: `simulate(block, θ, nothing)`.
It cannot be forecast.
It needs KernelFunctions.jl to be loaded, and takes
`SqExponentialKernel()`, `ExponentialKernel()` (Matérn 1/2),
`Matern32Kernel()` or `Matern52Kernel()`.

Parameters: the length scale `ℓ` and the standard deviation `σ`, both
positive, and the weights `β`, a vector of `m` real values.

# Arguments
- `kernel`: a stationary KernelFunctions.jl kernel with unit length scale
  and variance.

# Keyword Arguments
- `m`: the number of basis functions.
- `n`: the number of steps.
- `c`: the boundary factor; the basis covers ``c`` times the half range of
  the steps.

# Examples

```jldoctest
using ComposableTimeSeries: HSGP, simulate
using KernelFunctions: Matern32Kernel
block = HSGP(Matern32Kernel(); m = 10, n = 5)
f = simulate(block, (ℓ = 2.0, σ = 1.0, β = zeros(10)), nothing)
f == zeros(5)

# output

true
```
"""
function HSGP(kernel; kwargs...)
    throw(
        ArgumentError(
            "HSGP needs KernelFunctions.jl: run `using KernelFunctions` first"
        )
    )
end

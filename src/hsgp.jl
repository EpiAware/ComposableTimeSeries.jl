# The spectral density at unit length scale, the number of basis functions and
# of steps, and the boundary of the basis.
struct _HSGP{D, T} <: AbstractBlock
    density::D
    m::Int
    n::Int
    L::T
end

# The square roots of the Laplacian eigenvalues.
_frequencies(b::_HSGP) = [π * j / (2b.L) for j in 1:b.m]

# The basis, one row per step. With `a = π (x + L) / 2L` the functions are
# `sin(j a)`, from `sin((j + 1) a) = 2 cos(a) sin(j a) - sin((j - 1) a)`, so
# each step takes one sine. It is built on each call, as Enzyme needs runtime
# activity for a block that holds an array.
function _basis(b::_HSGP)
    Φ = Matrix{Float64}(undef, b.n, b.m)
    for t in 1:b.n
        a = π * (t - (b.n + 1) / 2 + b.L) / (2b.L)
        twice = 2cos(a)
        previous, current = 0.0, sin(a) / sqrt(b.L)
        for j in 1:b.m
            Φ[t, j] = current
            previous, current = current, twice * current - previous
        end
    end
    return Φ
end

@doc raw"""
    HSGP(density; m, n, c = 1.5)
    HSGP(kernel; m, n, c = 1.5)

A Gaussian process over `n` steps in the Hilbert space approximation of
Riutort-Mayol et al. (2023): `m` basis functions of the Laplacian on
``[-L, L]``, weighted by the spectral density of a kernel,

```math
f_t = \sum_{j=1}^m \phi_j(x_t) \sqrt{\sigma^2 S_\ell(\sqrt{\lambda_j})}
\, \beta_j, \quad
\phi_j(x) = \frac{\sin(\sqrt{\lambda_j} (x + L))}{\sqrt{L}}, \quad
\sqrt{\lambda_j} = \frac{\pi j}{2L},
```

with the steps centred, ``x_t = t - (n + 1) / 2``, and
``L = c (n - 1) / 2``.
``S_\ell`` is the spectral density of the kernel with length scale ``\ell``,
in steps, so the covariance of ``f`` approaches ``\sigma^2 k_\ell`` as `m`
grows.

The weights ``\beta`` are parameters with standard normal priors, so a
sampler draws the latent path, as for counts through [`observe`](@ref).
The block has no noise and takes no draws: `simulate(block, θ, nothing)`.
It cannot be forecast.

`density(ξ)` is the spectral density of the kernel at unit length scale and
variance, over ordinary frequency ``\xi``, in cycles per unit of distance:

```math
k(\tau) = \int S(\xi) e^{2 \pi i \xi \tau} \, d\xi,
```

so it integrates to one.
With KernelFunctions.jl loaded, a kernel gives its own density:
`SqExponentialKernel()`, `ExponentialKernel()` (Matérn 1/2),
`Matern32Kernel()` or `Matern52Kernel()`.
[The KernelFunctions page](@ref extension-kernel-functions) fits counts with
one.

Parameters: the length scale `ℓ` and the standard deviation `σ`, both
positive, and the weights `β`, a vector of `m` real values.

# Arguments
- `density`: a function from a frequency to the spectral density there, or a
  `kernel` from KernelFunctions.jl with unit length scale and variance.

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

A density of your own, here that of the squared exponential kernel:

```jldoctest
using ComposableTimeSeries: HSGP, simulate
using KernelFunctions: SqExponentialKernel
θ = (ℓ = 2.0, σ = 1.0, β = [1.0, -0.5, 0.2])
own = HSGP(ξ -> sqrt(2π) * exp(-2π^2 * ξ^2); m = 3, n = 5)
theirs = HSGP(SqExponentialKernel(); m = 3, n = 5)
simulate(own, θ, nothing) ≈ simulate(theirs, θ, nothing)

# output

true
```
"""
function HSGP(density; m::Integer, n::Integer, c::Real = 1.5)
    m >= 1 || throw(ArgumentError("an HSGP needs at least one basis function"))
    n >= 2 || throw(ArgumentError("an HSGP needs at least two steps"))
    c > 1 || throw(ArgumentError("the boundary factor `c` must exceed 1"))
    return _HSGP(density, Int(m), Int(n), c * (n - 1) / 2)
end

function parameter_space(b::_HSGP)
    return (ℓ = asℝ₊, σ = asℝ₊, β = as(Vector, asℝ, b.m))
end
nhistory(::_HSGP) = 0
_runs_operators(::_HSGP) = false

function build(b::_HSGP, θ)
    scale = _scales(b.density, _frequencies(b), θ.ℓ, θ.σ)
    return (forward = scale, inverse = nothing)
end

function _simulate(b::_HSGP, θ, ε, input, history, operators)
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
function _scales(density, ω, ℓ, σ)
    return σ .* sqrt.(ℓ .* density.(ℓ .* ω ./ (2π)))
end

function _innovations(::_HSGP, θ, y, input, history, operators)
    throw(
        ArgumentError(
            "an HSGP has no noise to recover; score observations of it " *
                "with observe(block, obs)"
        )
    )
end
function _resume(::_HSGP, θ, ε, input, history, operators)
    throw(ArgumentError("forecasting an HSGP is not supported"))
end

function Base.show(io::IO, b::_HSGP)
    return print(io, "HSGP(", b.density, "; m = ", b.m, ", n = ", b.n, ")")
end

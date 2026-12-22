# The basis functions, one row each, at every step. The EnzymeCore extension
# marks the type as constant, as Enzyme refuses a function that holds an array
# it might differentiate. It is mutable so that a block stores a reference to
# it, and not the bare array, which Enzyme would not know is constant.
mutable struct _Basis{A}
    const values::A
end
Adapt.@adapt_structure _Basis

# The operator of an `HSGP`: the weight of each basis function and the basis,
# which move to a device together.
struct _Spectral{S, B}
    scale::S
    basis::B
end
Adapt.@adapt_structure _Spectral

# The spectral density at unit length scale, the number of steps and of steps
# ahead, the boundary, and the basis at all of those steps, one row per basis
# function. `S` is `Nothing` for one series, or `Int` for the number of
# replicated series, each with a row of weights.
struct _HSGP{D, T, S} <: AbstractBlock
    density::D
    n::Int
    ahead::Int
    L::T
    basis::_Basis{Matrix{Float64}}
    series::S
end
_functions(b::_HSGP) = size(b.basis.values, 1)

# The square roots of the Laplacian eigenvalues.
_frequencies(b::_HSGP) = [π * j / (2b.L) for j in 1:_functions(b)]

# The basis at `N` centred steps, one column per step. With
# `a = π (x + L) / 2L` the functions are `sin(j a)`, from
# `sin((j + 1) a) = 2 cos(a) sin(j a) - sin((j - 1) a)`, so each step takes one
# sine.
function _basis(m, N, L)
    Φ = Matrix{Float64}(undef, m, N)
    for t in 1:N
        a = π * (t - (N + 1) / 2 + L) / (2L)
        twice = 2cos(a)
        previous, current = 0.0, sin(a) / sqrt(L)
        for j in 1:m
            Φ[j, t] = current
            previous, current = current, twice * current - previous
        end
    end
    return _Basis(Φ)
end

@doc raw"""
    HSGP(density; m, n, ahead = 0, c = 1.5)
    HSGP(kernel; m, n, ahead = 0, c = 1.5)

A Gaussian process over `n` steps in the Hilbert space approximation of
Riutort-Mayol et al. (2023): `m` basis functions of the Laplacian on
``[-L, L]``, weighted by the spectral density of a kernel,

```math
f_t = \sum_{j=1}^m \phi_j(x_t) \sqrt{\sigma^2 S_\ell(\sqrt{\lambda_j})}
\, \beta_j, \quad
\phi_j(x) = \frac{\sin(\sqrt{\lambda_j} (x + L))}{\sqrt{L}}, \quad
\sqrt{\lambda_j} = \frac{\pi j}{2L},
```

with the ``N`` steps, `n` and those left to forecast, `ahead`, centred,
``x_t = t - (N + 1) / 2``, and ``L = c (N - 1) / 2``.
``S_\ell`` is the spectral density of the kernel with length scale ``\ell``,
in steps, so the covariance of ``f`` approaches ``\sigma^2 k_\ell`` as `m`
grows.

The weights ``\beta`` are parameters with standard normal priors, so a
sampler draws the latent path, as for counts through [`observe`](@ref).
The block has no noise and takes no draws: `simulate(block, θ, nothing)`
gives its `n` steps.
[`forecast`](@ref) continues it for up to `ahead` steps, at the same basis
functions and weights.
In place of draws the block takes a number of steps, as in
`forecast(d, y, h, u)`.

[`replicate`](@ref) runs several series, each with its own row of weights, so
``\beta`` is a matrix with a column per basis function.
They share ``\ell`` and ``\sigma``, unless these are vectors with a value for
each series.

To run on a device, move the operators there with `adapt`, as for any block, and
pass ``\beta`` as an array on the device.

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
  Short length scales need more, and so does a larger `n + ahead`: Riutort-Mayol
  et al. advise at least ``1.75 L / \ell`` for a squared exponential kernel and
  ``3.42 L / \ell`` for a Matérn 3/2.
- `n`: the number of steps.
- `ahead`: the most steps to forecast after them.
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
function HSGP(
        density; m::Integer, n::Integer, ahead::Integer = 0, c::Real = 1.5
    )
    m >= 1 || throw(ArgumentError("an HSGP needs at least one basis function"))
    n >= 2 || throw(ArgumentError("an HSGP needs at least two steps"))
    ahead >= 0 || throw(ArgumentError("`ahead` cannot be negative"))
    c > 1 || throw(ArgumentError("the boundary factor `c` must exceed 1"))
    N = Int(n + ahead)
    L = c * (N - 1) / 2
    return _HSGP(
        density, Int(n), Int(ahead), L, _basis(Int(m), N, L), nothing
    )
end

function parameter_space(b::_HSGP)
    return (ℓ = asℝ₊, σ = asℝ₊, β = _weight_space(b.series, _functions(b)))
end
_weight_space(::Nothing, m) = as(Vector, asℝ, m)
_weight_space(series, m) = as(Matrix, asℝ, series, m)

nhistory(::_HSGP) = 0
_runs_operators(::_HSGP) = false

function build(b::_HSGP, θ)
    scale = _scales(b, _frequencies(b), θ.ℓ, θ.σ)
    return (forward = _Spectral(scale, b.basis), inverse = nothing)
end

function _simulate(b::_HSGP, θ, ε, input, history, operators)
    input === nothing || throw(ArgumentError("an HSGP takes no input"))
    β = _check_weights(b, θ.β)
    (; scale, basis) = operators.forward
    Φ = view(_given(basis.values), :, _steps(b, ε, history))
    return _path(scale, β, Φ)
end
# The array `x`, hidden from inference. Julia works out a view of the basis of a
# block in a `const` global at compile time, and Enzyme needs runtime activity
# for the constant memory that leaves.
@inline _given(x) = Base.compilerbarrier(:const, x)
_path(scale, β::AbstractVector, Φ) = transpose(Φ) * (scale .* β)
_path(scale, β::AbstractMatrix, Φ) = (scale .* β) * Φ

function _check_weights(b::_HSGP{D, T, Nothing}, β) where {D, T}
    m = _functions(b)
    β isa AbstractVector && length(β) == m || throw(
        DimensionMismatch("`β` needs $m values, one per basis function")
    )
    return β
end
function _check_weights(b::_HSGP, β)
    m = _functions(b)
    β isa AbstractMatrix && size(β) == (b.series, m) || throw(
        DimensionMismatch(
            "`β` needs a $(b.series) × $m matrix, one row per series and one " *
                "column per basis function"
        )
    )
    return β
end

# The steps to run: those after the `history` steps already run. The block has
# no draws, so a number of steps stands in for them.
_steps(b::_HSGP, ::Nothing, ::Nothing) = 1:(b.n)
_steps(b::_HSGP, h::Integer, ::Nothing) = _steps(b, h, 0)
function _steps(b::_HSGP, h::Integer, done::Integer)
    done + h <= b.n + b.ahead || throw(
        ArgumentError(
            "this HSGP covers $(b.n) steps and $(b.ahead) ahead; build it " *
                "with `ahead = $(done + h - b.n)` or more to reach step " *
                "$(done + h)"
        )
    )
    return (done + 1):(done + h)
end
function _steps(::_HSGP, ε, history)
    throw(
        ArgumentError(
            "an HSGP has no noise; its weights `β` are parameters, so pass " *
                "`nothing` for its draws, or the number of steps ahead for " *
                "a forecast"
        )
    )
end

# The weight of each basis function, as a row for replicated series, which can
# each have their own `ℓ` and `σ`. At angular frequency `ω` and length scale `ℓ`
# the density is `ℓ S(ℓ ω / 2π)`.
_scales(b::_HSGP{D, T, Nothing}, ω, ℓ, σ) where {D, T} =
    _scales(b.density, ω, ℓ, σ)
function _scales(b::_HSGP, ω, ℓ, σ)
    foreach(x -> _check_shared(b, x), (ℓ, σ))
    return _scales(b.density, permutedims(ω), ℓ, σ)
end
function _scales(density, ω, ℓ, σ)
    return σ .* sqrt.(ℓ) .* _root_density.(Ref(density), ℓ .* ω ./ (2π))
end
# A density rounds to zero at high frequencies, where the derivative of `sqrt`
# is infinite.
function _root_density(density, ξ)
    s = density(ξ)
    return iszero(s) ? zero(s) : sqrt(s)
end

_check_shared(b, x) = nothing
function _check_shared(b, x::AbstractVector)
    length(x) == b.series || throw(
        DimensionMismatch(
            "`ℓ` and `σ` need one value, or one for each of $(b.series) series"
        )
    )
    return nothing
end

# Replicated series have a row of weights each, in place of a row of draws.
function _replicated(b::_HSGP, n)
    return _HSGP(b.density, b.n, b.ahead, b.L, b.basis, n)
end

function _innovations(::_HSGP, θ, y, input, history, operators)
    throw(
        ArgumentError(
            "an HSGP has no noise to recover; score observations of it " *
                "with observe(block, obs)"
        )
    )
end
function _resume(b::_HSGP, θ, ε, input, history, operators)
    y = _simulate(b, θ, ε, input, history, operators)
    return y, last(_steps(b, ε, history))
end
_no_draws(::_HSGP, n) = n

function Base.show(io::IO, b::_HSGP)
    print(io, "HSGP(", b.density, "; m = ", _functions(b), ", n = ", b.n)
    b.ahead == 0 || print(io, ", ahead = ", b.ahead)
    return print(io, ")")
end

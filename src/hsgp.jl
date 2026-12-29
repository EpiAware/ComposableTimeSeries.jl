# The numbers of basis functions and steps and the half width, from which the
# basis follows. `Fixed` says that the half width depends on no parameter.
struct _Grid{Fixed, T}
    m::Int
    N::Int
    L::T
end
_Grid{Fixed}(m, N, L) where {Fixed} = _Grid{Fixed, typeof(L)}(m, N, L)
# The square roots of the Laplacian eigenvalues.
_frequencies(grid::_Grid) = [π * j / (2grid.L) for j in 1:(grid.m)]
_values(grid::_Grid) = _table(grid.m, grid.N, grid.L)

# The same for a periodic kernel, whose basis is a constant and then a cosine
# and a sine for each harmonic of the period. Its frequencies are the numbers of
# the harmonics.
struct _Harmonics
    m::Int
    N::Int
    period::Rational{Int}
end
_frequencies(grid::_Harmonics) = [k ÷ 2 for k in 1:(grid.m)]
function _values(grid::_Harmonics)
    function wave(k, t)
        turns = Float64(mod((k ÷ 2) * t / grid.period, 1))
        return k == 1 || iseven(k) ? cospi(2turns) : sinpi(2turns)
    end
    return [Float64(wave(k, t)) for k in 1:(grid.m), t in 1:(grid.N)]
end

# A basis worked out once: the frequencies, the basis functions, one row each,
# at every step, and the same after the differencing that follows the block in a
# chain, which sums them over the steps. It is mutable so that a block stores a
# reference to it, and not the bare arrays, which Enzyme would not know are
# constant. The array types are parameters, as Reactant swaps in its own.
mutable struct _Basis{G, F, V, S}
    const grid::G
    const frequencies::F
    const values::V
    const summed::S
end
# The EnzymeCore and Mooncake extensions mark the type and these as constant.
# Enzyme otherwise refuses a function that holds a block, or takes the basis for
# its own derivative when the density in the same block holds an active value,
# and Mooncake works out a derivative for the basis on each gradient.
_frequencies(basis::_Basis) = basis.frequencies
_values(basis::_Basis) = basis.values
_summed(basis::_Basis) = basis.summed
_store(grid) = _Basis(grid, _frequencies(grid), _values(grid), nothing)
# A model that builds its block on each call asks for the same few grids.
const _FixedGrid = _Grid{true, Float64}
const _FixedBasis{S} = _Basis{_FixedGrid, Vector{Float64}, Matrix{Float64}, S}
const _BASES = _Kept{_FixedGrid, _FixedBasis{Nothing}}()
const _SUMMED_BASES =
    _Kept{Tuple{_FixedGrid, Int, Int}, _FixedBasis{Matrix{Float64}}}()
_store(grid::_FixedGrid) =
    _keep(() -> invoke(_store, Tuple{Any}, grid), _BASES, grid)
const _HarmonicBasis{S} =
    _Basis{_Harmonics, Vector{Int}, Matrix{Float64}, S}
const _HARMONIC_BASES = _Kept{_Harmonics, _HarmonicBasis{Nothing}}()
const _SUMMED_HARMONIC_BASES =
    _Kept{Tuple{_Harmonics, Int, Int}, _HarmonicBasis{Matrix{Float64}}}()
_store(grid::_Harmonics) =
    _keep(() -> invoke(_store, Tuple{Any}, grid), _HARMONIC_BASES, grid)
# Nothing changes a basis, so a copy can share it. Wren copies the arguments of
# a model on each Enzyme gradient.
Base.deepcopy_internal(basis::_Basis, ::IdDict) = basis

# The basis at `N` centred steps, one column per step. With
# `a = π (x + L) / 2L` the functions are `sin(j a)`, from
# `sin((j + 1) a) = 2 cos(a) sin(j a) - sin((j - 1) a)`, so each step takes one
# sine and cosine.
function _table(m, N, L)
    Φ = Matrix{promote_type(Float64, typeof(L))}(undef, m, N)
    scale = 1 / sqrt(L)
    for t in 1:N
        s, c = sincos(π * (t - (N + 1) / 2 + L) / (2L))
        twice = 2c
        previous, current = zero(s), s * scale
        for j in 1:m
            Φ[j, t] = current
            previous, current = current, twice * current - previous
        end
    end
    return Φ
end

# Whether a block with the boundary factor `c` is built inside a gradient, where
# `c` can depend on a parameter. ForwardDiff and ReverseDiff change its type,
# and the EnzymeCore and Mooncake extensions answer for a float. An exact number
# has no derivative.
_in_gradient(c) = !(c isa Union{AbstractFloat, Integer, Rational})

# The spectral density at unit length scale, the numbers of basis functions, of
# steps and of steps ahead, and the basis, stored or as a grid. `S` is `Nothing`
# for one series, or `Int` for the number of replicated series, each with a row
# of weights.
struct _HSGP{D, S, B} <: AbstractBlock
    density::D
    m::Int
    n::Int
    ahead::Int
    series::S
    basis::B
end

# Wren copies a model that holds an array, and Enzyme cannot differentiate the
# copy when the model also holds a real number, such as one that a function in
# it captures. A model that does looks up its basis on each call instead.
_settle(model) =
    _holds_real(typeof(model)) ? _map_basis(b -> b.grid, model) : model
Base.@assume_effects :foldable function _holds_real(::Type{T}) where {T}
    T <: Real && return !(T <: Integer)
    # A mutable value, such as an array, is stored as a reference.
    (ismutabletype(T) || !isconcretetype(T)) && return false
    return any(_holds_real, fieldtypes(T))
end
const _SummedBasis = _Basis{<:Any, <:Any, <:Any, <:AbstractMatrix}
const _Summed = _HSGP{<:Any, <:Any, <:_SummedBasis}
# The model with `f` of each stored basis in its place.
_map_basis(f, block) = block
_map_basis(f, b::_HSGP{D, S, <:_Basis}) where {D, S} =
    _HSGP(b.density, b.m, b.n, b.ahead, b.series, f(b.basis))
_map_basis(f, c::Chain) = Chain(map(b -> _map_basis(f, b), c.blocks))
_map_basis(f, s::Sum) = Sum(map(b -> _map_basis(f, b), s.blocks))
_map_basis(f, r::Replicate) = Replicate(_map_basis(f, r.block), r.n)
_map_basis(f, r::Regression) = Regression(_map_basis(f, r.block), r.covariates)
_map_basis(f, l::Loaded) = Loaded(_map_basis(f, l.block), l.k, l.m)
_map_basis(f, o::Observed) =
    Observed(_map_basis(f, o.block), o.obs, o.parameter_space)
Adapt.adapt_structure(to, model::Union{AbstractBlock, Observed}) =
    _map_basis(b -> _adapt(to, b), model)
# The frequencies stay on the host, where `build` works out the scale.
function _adapt(to, basis::_Basis)
    (; grid, frequencies, values, summed) = basis
    return _Basis(grid, frequencies, adapt(to, values), adapt(to, summed))
end

@doc raw"""
    HSGP(kernel; n, shortest, ahead = 0, c = 3 // 2)
    HSGP(kernel; n, m, ahead = 0, c = 3 // 2)
    HSGP(PeriodicKernel(); n, shortest, period, ahead = 0)
    HSGP(density; n, m, ahead = 0, c = 3 // 2)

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

Building the block works out its basis.
The last 16 bases are kept and shared, so a model can build its block on each
call at little cost, unless `c` is fitted.

The path has the number type of ``\beta``, so `Float32` weights give a `Float32`
path.
To run on a device, move the operators there with `adapt`, as for any block, and
pass ``\beta`` as an array on the device.
`adapt` also moves the basis of a finished model, which is otherwise converted
and copied on each call: `adapt(CuArray{Float32}, model)` for `Float32` weights
on a CUDA GPU, or `adapt(Array{Float32}, model)` on the CPU.

`density(ξ)` is the spectral density of the kernel at unit length scale and
variance, over ordinary frequency ``\xi``, in cycles per unit of distance:

```math
k(\tau) = \int S(\xi) e^{2 \pi i \xi \tau} \, d\xi,
```

so it integrates to one.
With KernelFunctions.jl loaded, a kernel gives its own density:
`SqExponentialKernel()`, `ExponentialKernel()` (Matérn 1/2),
`Matern32Kernel()` or `Matern52Kernel()`.
`PeriodicKernel()` repeats itself instead, with a cosine and a sine for each
harmonic of its `period` as the basis:

```math
k(\tau) = \sigma^2 \exp\left(-\frac{\sin^2(\pi \tau / P)}{2 \ell^2}\right).
```

Its ``\ell`` has no unit, and is half that of Stan's `gp_periodic_cov`, so halve
a prior or a value that comes from there.
[The KernelFunctions page](@ref extension-kernel-functions) fits counts with
one.

Parameters: the length scale `ℓ` and the standard deviation `σ`, both
positive, and the weights `β`, a vector of `m` real values.

# Arguments
- `density`: a function from a frequency to the spectral density there, or a
  `kernel` from KernelFunctions.jl with unit length scale and variance.
  A function can capture numbers, or a struct of them, but Enzyme.jl refuses
  one that captures a constant vector.

# Keyword Arguments
- `n`: the number of steps.
- `shortest`: the shortest length scale `ℓ` to allow for, such as a low quantile
  of its prior.
  It sets the number of basis functions, by the rule of Riutort-Mayol et al. for
  each kernel: ``1.75 L / \ell`` for a squared exponential, ``2.65 L / \ell``
  for a Matérn 5/2 and ``3.42 L / \ell`` for a Matérn 3/2.
  They give none for a Matérn 1/2 or a density of your own, which need `m`.
- `m`: the number of basis functions, in place of `shortest`.
  More of them allow for shorter length scales, and take longer to fit.
- `ahead`: the most steps to forecast after them.
- `c`: the boundary factor; the basis covers ``c`` times the half range of
  the steps.
  A float such as `1.5` is treated as a value that may be fitted, and costs more
  when the block is built inside a model, so write `3 // 2` for a fixed one.
  A fitted `c` needs `m`.
  Long length scales need a larger one: Riutort-Mayol et al. advise at least
  1.2, and at least ``3.2 \ell / S`` for a squared exponential kernel,
  ``4.1 \ell / S`` for a Matérn 5/2 and ``4.5 \ell / S`` for a Matérn 3/2, where
  ``S = (N - 1) / 2``.
- `period`: the steps after which a periodic kernel repeats itself, a whole
  number or a fraction such as `1461 // 4`.
  It has a constant and two basis functions for each harmonic, and `shortest`
  gives ``1.86 / \ell`` harmonics.
  Below an ``\ell`` of 0.05 the size of each harmonic is approximate, to about
  1%, as the curve needs far more of them there.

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
        density; n::Integer, m::Union{Integer, Nothing} = nothing,
        shortest::Union{Real, Nothing} = nothing, ahead::Integer = 0,
        c::Number = 3 // 2
    )
    if _in_gradient(c)
        shortest === nothing || throw(
            ArgumentError("an HSGP with a fitted `c` needs `m`, not `shortest`")
        )
        N, L = _extent(n, ahead, c)
        k = _basis_size(ℓ -> 0, m, nothing)
        return _HSGP(density, k, n, ahead, _Grid{false}(k, N, L))
    end
    per_length = shortest === nothing ? 0.0 : _advised(density)
    grid = _fixed_grid(per_length, n, m, shortest, ahead, c)
    # A density that captures values can hold a real number, and `_settle` says
    # why such a block keeps the grid alone. It looks up its basis on each call.
    basis = Base.issingletontype(typeof(density)) ? _store(grid) : grid
    return _HSGP(density, grid.m, n, ahead, basis)
end
# The steps and the half width of the basis.
function _extent(n, ahead, c)
    n >= 2 || throw(ArgumentError("an HSGP needs at least two steps"))
    ahead >= 0 || throw(ArgumentError("`ahead` cannot be negative"))
    factor = _unless(!(c > 1), c) do
        throw(ArgumentError("the boundary factor `c` must exceed 1"))
    end
    N = Int(n + ahead)
    return N, float(factor) * (N - 1) / 2
end
# Everything about a basis that depends on no parameter, which the Mooncake
# extension marks as constant.
function _fixed_grid(per_length, n, m, shortest, ahead, c)
    N, L = _extent(n, ahead, c)
    k = _basis_size(ℓ -> ceil(Int, per_length * L / ℓ), m, shortest)
    return _Grid{true}(k, N, L)
end

# The number of basis functions: `m`, or what `rule` gives for the shortest
# length scale.
_basis_size(rule, ::Nothing, ::Nothing) = throw(
    ArgumentError(
        "an HSGP needs `shortest`, the shortest length scale to allow for, " *
            "or `m`, the number of basis functions"
    )
)
_basis_size(rule, m::Integer, shortest::Real) =
    throw(ArgumentError("an HSGP takes `shortest` or `m`, not both"))
function _basis_size(rule, m::Integer, ::Nothing)
    m >= 1 || throw(ArgumentError("an HSGP needs at least one basis function"))
    return Int(m)
end
function _basis_size(rule, ::Nothing, shortest::Real)
    shortest > 0 || throw(
        ArgumentError("the shortest length scale has to be positive")
    )
    return rule(shortest)
end
# The basis functions for each length scale in the half width.
_advised(density) = throw(
    ArgumentError(
        "there is no published rule for the number of basis functions of " *
            "this density: give an HSGP `m` in place of `shortest`"
    )
)
_HSGP(density, m, n, ahead, basis) =
    _HSGP(density, Int(m), Int(n), Int(ahead), nothing, basis)

function parameter_space(b::_HSGP)
    return (ℓ = asℝ₊, σ = asℝ₊, β = _weight_space(b.series, b.m))
end
_weight_space(::Nothing, m) = as(Vector, asℝ, m)
_weight_space(series, m) = as(Matrix, asℝ, series, m)

# The weights are standard normal by definition.
_own_prior(::_HSGP, k) = k === :β ? Normal() : nothing

nhistory(::_HSGP) = 0
_runs_operators(::_HSGP) = false

function build(b::_HSGP, θ)
    T = _precision(θ.β)
    ω = _frequencies(T, _ready(b.basis), b.series)
    scale = _convert(T, _scales(b, ω, θ.ℓ, θ.σ))
    return (forward = scale, inverse = nothing)
end

function _simulate(b::_HSGP, θ, ε, input, history, operators)
    return _weigh(b, θ, ε, input, history, operators.forward, _values)
end
# The path from the weight `scale` of each basis function, whose values
# `table(b.basis)` holds. Inlined, as Mooncake is slower with the extra call.
@inline function _weigh(b::_HSGP, θ, ε, input, history, scale, table)
    input === nothing || throw(ArgumentError("an HSGP takes no input"))
    weights = scale .* _check_weights(b, θ.β)
    return _path(weights, table, _ready(b.basis), _steps(b, ε, history))
end
# The frequencies in the float type `T`, as a row for replicated series. The
# extensions mark all of this as constant for a stored basis, as Enzyme needs
# runtime activity for a step outside that hands a constant array on.
_frequencies(::Type{T}, basis, ::Nothing) where {T} =
    _convert(T, _frequencies(basis))
_frequencies(::Type{T}, basis, series) where {T} =
    permutedims(_frequencies(T, basis, nothing))
# A block that holds a real number has the grid of a fixed basis alone.
_ready(basis) = basis
_ready(grid::Union{_Grid{true}, _Harmonics}) = _store(grid)
# The float type of the values in `x`, inside any dual or tracked number. A
# number that `primal` does not take, such as one Reactant traces, is its own.
_precision(x) = _precision(eltype(x))
_precision(::Type{T}) where {T <: AbstractFloat} = T
function _precision(::Type{T}) where {T}
    P = Base.promote_op(primal, T)
    return P === Union{} ? T : float(P)
end
# A dual or tracked number keeps its type, as it holds a derivative.
_convert(::Type{T}, x::AbstractArray{T}) where {T <: AbstractFloat} = x
function _convert(
        ::Type{T}, x::AbstractArray{<:AbstractFloat}
    ) where {T <: AbstractFloat}
    return convert(AbstractArray{T}, x)
end
_convert(::Type, x) = x
# The basis `Φ` in the precision of the weights, and where they are. The
# GPUArraysCore extension moves it to a device.
_move(Φ, weights) = _convert(_precision(weights), Φ)
# The Mooncake extension has a rule for this, as only the weights vary.
function _path(weights, table::F, basis, steps) where {F}
    Φ = _basis_for(weights, table, basis)
    return _combine(weights, view(Φ, :, steps))
end
# The extensions mark this as constant for a stored basis.
_basis_for(weights, table::F, basis) where {F} = _move(table(basis), weights)
_combine(weights::AbstractVector, Φ) = transpose(Φ) * weights
_combine(weights::AbstractMatrix, Φ) = weights * Φ

function _check_weights(b::_HSGP{D, Nothing}, β) where {D}
    m = b.m
    β isa AbstractVector && length(β) == m || throw(
        DimensionMismatch("`β` needs $m values, one per basis function")
    )
    return β
end
function _check_weights(b::_HSGP, β)
    m = b.m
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

# The weight of each basis function, a row like `ω` for replicated series, which
# can each have their own `ℓ` and `σ`. At angular frequency `ω` and length scale
# `ℓ` the density is `ℓ S(ℓ ω / 2π)`.
_scales(b::_HSGP{D, Nothing}, ω, ℓ, σ) where {D} =
    _scales(b.density, ω, ℓ, σ)
function _scales(b::_HSGP, ω, ℓ, σ)
    foreach(x -> _check_shared(b, x), (ℓ, σ))
    return _scales(b.density, ω, ℓ, σ)
end
function _scales(density, ω, ℓ, σ)
    scale, width = σ .* sqrt.(ℓ), ℓ ./ _precision(ℓ)(2π)
    return scale .* _root_density.(Ref(density), width .* ω)
end
# A density rounds to zero at high frequencies, where the derivative of `sqrt`
# is infinite. A recorded ReverseDiff tape would keep a branch for that.
function _root_density(density, ξ)
    s = density(ξ)
    root = sqrt(max(s, floatmin(_precision(s))))
    return _unless(s < 0, root) do
        throw(DomainError(ξ, "the spectral density is negative there"))
    end
end

# The weights of the harmonics 0 to `J` of the periodic kernel
# `exp(-sin(π τ / P)^2 / 2ℓ^2)`. It is the sum of `w_j^2 cos(2π j τ / P)`, with
# `w_0^2 = exp(-a) I_0(a)`, `w_j^2 = 2 exp(-a) I_j(a)` and `a = 1 / 4ℓ^2`.
# The ratio `r_j = I_j(a) / I_{j - 1}(a)` is `1 / (2j / a + r_{j + 1})`, and
# `I_0(a) + 2 Σ_j I_j(a) = exp(a)` gives the first weight. The recursion starts
# from close estimates of the ratio and of the sum of the orders from there on,
# which matter only for an `ℓ` below about 0.05. It starts at an order that does
# not depend on `ℓ`, as a compiled ReverseDiff tape replays the same steps.
function _harmonic_weights(J, ℓ)
    a = inv(4 * ℓ^2)
    N = max(2J + 20, 80)
    r = 2a / (2N - 1 + sqrt((2N + 1)^2 + 4a^2))
    # The orders fall off like a normal density with variance `a`, and this is
    # an estimate of its tail.
    tail = 4a / (2N - 1 + sqrt((2N - 1)^2 + 32a / π))
    roots = Vector{typeof(a)}(undef, J)
    for j in (N - 1):-1:1
        r = inv(2j / a + r)
        tail = r * (1 + tail)
        j <= J && (roots[j] = sqrt(r))
    end
    first_weight = inv(sqrt(1 + 2 * tail))
    weights = Vector{typeof(a)}(undef, J + 1)
    weights[1] = first_weight
    w = first_weight * sqrt(_precision(ℓ)(2))
    for j in 1:J
        w *= roots[j]
        weights[j + 1] = w
    end
    return weights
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
    return _HSGP(b.density, b.m, b.n, b.ahead, n, b.basis)
end

# Differencing sums the path over the steps. The path is linear in the basis, so
# the chain sums the basis once, when it is built, and not each path.
function _join_blocks(
        b::_HSGP{D, S, <:_Basis}, d::Differencing, rest...
    ) where {D, S}
    gp = _HSGP(b.density, b.m, b.n, b.ahead, b.series, _sum(b.basis, d))
    return (gp, d, rest...)
end
_sum(basis::_FixedBasis, d) = _keep(
    () -> _sum_values(basis, d), _SUMMED_BASES, (basis.grid, d.d, d.period)
)
_sum(basis::_HarmonicBasis, d) = _keep(
    () -> _sum_values(basis, d), _SUMMED_HARMONIC_BASES,
    (basis.grid, d.d, d.period)
)
_sum(basis::_Basis, d) = _sum_values(basis, d)
function _sum_values(basis, d)
    (; grid, frequencies, values) = basis
    start = zeros(size(values, 1), nhistory(d))
    summed = _forward(build(d, (;)).forward, values, start)
    return _Basis(grid, frequencies, values, summed)
end
# From the first step. The path after a history of the differencing is the path
# after zeros plus what the history alone gives.
function _simulate(
        c::Chain{<:Tuple{_Summed, Differencing, Vararg}}, θ, ε, input,
        history::Union{Nothing, Tuple{Nothing, Vararg}}, operators
    )
    gp, d = c.blocks
    _, h, hs... = _histories(c, history)
    scale, sums, forward... = operators.forward
    x = _weigh(gp, θ, ε, input, nothing, scale, _summed)
    y = _add_start(d, sums, x, h)
    rest = Base.tail(Base.tail(c.blocks))
    return _forward(forward, y, map((b, hk) -> _history(b, y, hk), rest, hs))
end
_add_start(d, sums, x, ::Nothing) = x
function _add_start(d, sums, x, history)
    h = _history(d, x, history)
    # ReverseDiff's `zero` of an array starts a new tape, which loses the
    # gradient of the history. A broadcast stays on the tape of `x`.
    return x .+ _forward(sums, zero.(x), h)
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

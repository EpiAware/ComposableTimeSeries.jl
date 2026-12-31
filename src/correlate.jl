# == correlate ==

# Mixes the standard draws and leaves the scales to the block inside, so a
# block runs the same with it and without it.
struct Correlated{B <: AbstractBlock, F, P <: NamedTuple} <: AbstractBlock
    block::B
    correlation::F
    parameters::P
    n::Int
end
blocks(c::Correlated) = blocks(c.block)

@doc raw"""
    correlate(block)
    correlate(correlation, block; parameters)

`block` with noise that is correlated between its rows at each step.

The rows are the series of a [`VAR`](@ref) or of a [`replicate`](@ref) model,
or the states of a block such as [`LocalTrend`](@ref).
The noise of a step is ``\sigma \odot L \epsilon_t``, where ``L L^\top`` is the
correlation matrix and ``\sigma`` the noise scales of `block`, so its covariance
is that of the correlation at those scales.
It has the same effect on [`simulate`](@ref), `logpdf` and, for a block with a
state-space form, the Kalman filter.

`correlation` is a function of the parameter values that gives the correlation
matrix, for series that are related in a known way, such as by distance.
Without it every pair has a correlation of its own.
Its parameter is then `U`, the upper triangular factor of the correlation
matrix, as `cholesky(Ω).U` gives.
Its prior is an `LKJCholesky`, or one on the partial correlations in (-1, 1),
which for two series is the correlation itself.

A sum is not a `block` here, as each of its parts has draws of its own:
correlate the parts.
A block without noise cannot be correlated, nor can a single series.
A model with correlated noise takes no `noise` law when it is given its values,
as the law would replace the correlation.

# Arguments
- `correlation`: a function of the named tuple of parameter values that returns
  the correlation matrix.
- `block`: the block.

# Keyword Arguments
- `parameters`: a named tuple of transformations for the parameters that
  `correlation` reads and `block` does not have.

# Examples

Three series whose noise is more alike the closer they are:

```jldoctest
using ComposableTimeSeries: AR, correlate, replicate, simulate
using TransformVariables: asℝ₊
distance = [abs(i - j) for i in 1:3, j in 1:3]
near = correlate(
    θ -> exp.(-distance ./ θ.ℓ), replicate(AR(1), 3);
    parameters = (; ℓ = asℝ₊)
)
θ = (φ = [0.5], σ = 1.0, ℓ = 2.0)
round.(simulate(near, θ, [1.0 0.0; 0.0 0.0; 0.0 0.0]); digits = 2)

# output

3×2 Matrix{Float64}:
 1.0   0.5
 0.61  0.3
 0.37  0.18
```
"""
function correlate(block::AbstractBlock)
    n = _noise_rows(block)
    return Correlated(block, nothing, (; U = _PartialCorrelations(n)), n)
end
function correlate(
        correlation, block::AbstractBlock; parameters::NamedTuple = (;)
    )
    return Correlated(block, correlation, parameters, _noise_rows(block))
end

# The rows of the draws of `block`, which are what is correlated.
function _noise_rows(block)
    _correlated(block) &&
        throw(ArgumentError("the noise of this block is correlated already"))
    _inner_sum(block) === nothing || throw(
        ArgumentError(
            "`correlate` cannot take a sum of blocks, as each has draws of " *
                "its own: correlate the blocks inside the sum"
        )
    )
    nnoise(block) > 0 ||
        throw(ArgumentError("`correlate` needs a block with noise"))
    _has_noise_scales(block) || throw(
        ArgumentError("the noise of $block has a covariance of its own")
    )
    n = first(_draw_size(block, 1))
    length(_draw_size(block, 1)) == 2 && n > 1 || throw(
        ArgumentError(
            "`correlate` needs noise with more than one row, as for a `VAR`, " *
                "a `replicate` of more than one series or a block with a " *
                "vector state"
        )
    )
    return n
end
_has_noise_scales(block) = true
_has_noise_scales(c::Chain) = _has_noise_scales(first(c.blocks))
_has_noise_scales(m::Union{Replicate, Regression}) = _has_noise_scales(m.block)

function parameter_space(c::Correlated)
    return _merge(
        (parameter_space(c.block), c.parameters),
        "the block and its correlation"
    )
end
nhistory(c::Correlated) = nhistory(c.block)
nnoise(c::Correlated) = nnoise(c.block)
# A matrix, which the noise is this times the draws of a step.
function noise_scale(c::Correlated, θ)
    σ = noise_scale(c.block, θ)
    σ isa Number || size(σ) == (c.n,) || throw(
        DimensionMismatch(
            "the noise scale is one number, or one for each of $(c.n) rows"
        )
    )
    return _check_scale(σ) .* _factor(c, θ)
end
build(c::Correlated, θ) = build(c.block, θ)
_own_prior(c::Correlated, k) = _default_prior(c.block, k)
_vector_state(c::Correlated) = _vector_state(c.block)
_takes_covariates(c::Correlated) = _takes_covariates(c.block)
_runs_operators(::Correlated) = false

# The lower triangular factor of the correlation matrix.
_factor(c::Correlated, θ) = _factor(c.correlation, c, θ)
function _factor(::Nothing, c, θ)
    U = _check_rows(θ.U, c.n, "`U`")
    wrong = false
    for j in 1:c.n
        for i in (j + 1):c.n
            wrong = wrong | (U[i, j] != 0)
        end
        wrong = wrong | _not_one(sum(abs2, U[1:j, j]))
    end
    return permutedims(
        _unless(wrong, U) do
            throw(
                ArgumentError(
                    "`U` is not the upper factor of a correlation matrix, " *
                        "as `cholesky(Ω).U` gives"
                )
            )
        end
    )
end
function _factor(correlation, c, θ)
    Ω = _check_rows(correlation(θ), c.n, "the correlation matrix")
    wrong = mapreduce(i -> _not_one(Ω[i, i]), |, 1:c.n)
    return psd_sqrt(
        _unless(wrong, Ω) do
            throw(
                ArgumentError(
                    "a correlation matrix has ones on its diagonal: the " *
                        "scales are parameters of the block"
                )
            )
        end
    )
end
# Loose enough for `Float32`.
_not_one(x) = abs(x - 1) > 1.0f-4
function _check_rows(Ω, n, what)
    size(Ω) == (n, n) || throw(
        DimensionMismatch(
            "$what has size $(size(Ω)); the noise has $(_rows_text(n))"
        )
    )
    return Ω
end

_mix(c::Correlated, θ, ::Nothing) = nothing
function _mix(c::Correlated, θ, ε)
    ε isa AbstractMatrix && size(ε, 1) == c.n || throw(
        DimensionMismatch(
            "the draws of correlated noise need a matrix with " *
                "$(_rows_text(c.n))"
        )
    )
    return _times(_factor(c, θ), ε)
end
# The GPUArraysCore extension has a method for draws on a device.
_times(L, ε) = L * ε
_simulate(c::Correlated, θ, ε, input, history, operators) =
    _simulate(c.block, θ, _mix(c, θ, ε), input, history, operators)
_resume(c::Correlated, θ, ε, input, history, operators) =
    _resume(c.block, θ, _mix(c, θ, ε), input, history, operators)
_innovations(c::Correlated, θ, y, input, history, operators) =
    _innovations(c.block, θ, y, input, history, operators)
_read_state(c::Correlated, θ, y, input, history, operators) =
    _read_state(c.block, θ, y, input, history, operators)

# With a lower triangular matrix `S` in place of a scale.
function _sum_squares(e, S::AbstractMatrix)
    # A scale of zero has no inverse, as for one that is a number.
    L = [
        i == j ? _above_zero(S[i, j]) : S[i, j]
            for i in axes(S, 1), j in axes(S, 2)
    ]
    return sum(abs2, LowerTriangular(L) \ e)
end
_sum_log(S::AbstractMatrix, e) =
    size(e, 2) * sum(s -> log(_above_zero(s)), diag(S))
_check_series_scale(S::AbstractMatrix, x::AbstractMatrix) = nothing
_check_scale(S::AbstractMatrix) = S

function statespace(c::Correlated, θ)
    S = noise_scale(c, θ)
    return merge(statespace(c.block, θ), (; Q = S * permutedims(S)))
end

_variate(c::Correlated) = _variate(c.block)
_nseries(c::Correlated) = _nseries(c.block)
_draw_size(c::Correlated, n) = _draw_size(c.block, n)
_can_be_stationary(c::Correlated) = _can_be_stationary(c.block)
_correlated(block) = false
_correlated(::Correlated) = true
_correlated(c::Chain) = _correlated(first(c.blocks))
_correlated(r::Regression) = _correlated(r.block)
_correlated(o::Union{Observed, Loaded}) = _correlated(o.block)

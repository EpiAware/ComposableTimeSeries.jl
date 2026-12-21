@doc raw"""
    forecast(d, y, ε; input = nothing, ε0 = nothing)

The steps after the series `y` under the bound model `d`, driven by the
standard draws `ε`.

The innovations of `y` give the model's state at its end, as
[`simulate`](@ref) with `record = ComposableRecurrences.Resume()` records
it, and the forecast continues from that state.
Draws of zero give the forecast without further noise; draws from the
noise model divided by [`noise_scale`](@ref) give a sample path.

A model bound to a filter, `model(θ; filter = KalmanFilter(), cov)` with
GeneralisedFilters.jl loaded, starts from its filtered state at the end of
`y`, ``\mu + L \epsilon_0`` with ``L`` the lower Cholesky factor of its
covariance, and steps its [`statespace`](@ref) form.
Its draws `ε` are a matrix with one row per noise term of that form, and
standard normal `ε` and `ε0` give draws from the forecast distribution.

# Arguments
- `d`: a model bound to its parameter values, `model(θ; ...)`.
- `y`: the observed series, as for `logpdf(d, y)`.
- `ε`: the standard draws for the steps ahead, as for [`simulate`](@ref).

# Keyword Arguments
- `input`: the input for the steps ahead, such as covariates, or
  `nothing`.
- `ε0`: for a model bound to a filter, standard draws for the filtered
  state, one per state; zeros, the filtered mean, when `nothing`.

# Examples

```jldoctest
using ComposableTimeSeries: AR, forecast
d = AR(1)((φ = [0.5], σ = 1.0))
forecast(d, [1.0, 2.0], zeros(2))

# output

2-element Vector{Float64}:
 1.0
 0.5
```
"""
function forecast(d::BoundModel, y, ε; input = nothing, ε0 = nothing)
    return _forecast(
        d.filter, d.model, d.θ, y, ε, d.input, d.history, d.operators, input,
        ε0, d.cov, d.mean
    )
end

function _forecast(
        ::Nothing, model::AbstractBlock, θ, y, ε, input, history, operators,
        future, ε0, cov, mean
    )
    ε0 === nothing || throw(
        ArgumentError("`ε0` draws a filtered state; bind a filter to use it")
    )
    e, _ = _innovations(model, θ, y, input, history, operators)
    z = _standard(model, θ, e)
    _, state = _resume(model, θ, z, input, history, operators)
    return _simulate(model, θ, ε, future, state, operators)
end
function _forecast(::Nothing, ::Observed, args...)
    throw(
        ArgumentError(
            "an observed model forecasts from uniform draws: " *
                "forecast(d, y, ε, u)"
        )
    )
end

@doc raw"""
    forecast(d, y, ε, u; input = nothing)

The observations after `y` under the bound observed model `d`, from the
latent draws `ε` and the uniform draws `u`.

The latent draws bound to `d` give the state of the observed block at the
end of `y`, and the block continues from it with `ε`.
A feedback block, such as [`INGARCH`](@ref), takes its state from `y`
itself and continues with `ε = nothing`, each draw fed into the next mean.
Each step's observation is the quantile of its observation distribution at
that step's uniform draw, as for `simulate(observed, θ, ε, u)`.

# Arguments
- `d`: an observed model bound to its parameter values and latent draws,
  `observed(θ; latent)`.
- `y`: the observations, as for `logpdf(d, y)`.
- `ε`: the standard draws of the observed block for the steps ahead.
- `u`: one uniform draw in ``(0, 1)`` per step ahead.

# Keyword Arguments
- `input`: the input for the steps ahead, or `nothing`.

# Examples

```jldoctest
using ComposableTimeSeries: observe, link, RandomWalk, forecast
using Distributions: Poisson
counts = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
d = counts((; σ = 0.1); latent = zeros(3))
forecast(d, [1, 0, 2], zeros(2), [0.5, 0.9])

# output

2-element Vector{Int64}:
 1
 2
```
"""
function forecast(
        d::BoundModel{V, <:Observed}, y, ε, u; input = nothing
    ) where {V <: ArrayLikeVariate}
    o = d.model
    state = _observed_state(
        o.block, d.θ, y, d.latent, d.input, d.history, d.operators
    )
    return _simulate_observed(
        o.block, o.obs, d.θ, ε, u, input, state, d.operators
    )
end

# The state of an observed block at the end of the observations: from the
# latent draws, or, for a feedback block, from the observations themselves.
function _observed_state(block, θ, y, latent, input, history, operators)
    latent === nothing &&
        throw(ArgumentError("bind the latent draws, observed(θ; latent)"))
    return last(_resume(block, θ, latent, input, history, operators))
end
function _observed_state(
        b::_FeedbackBlock, θ, y, latent, input, history, operators
    )
    latent === nothing || throw(
        ArgumentError("an observed feedback block takes no latent draws")
    )
    return last(_resume(b, θ, nothing, y, history, operators))
end
function _forecast(filter, model, args...)
    throw(
        ArgumentError(
            "a filter needs GeneralisedFilters.jl: run " *
                "`using GeneralisedFilters` first"
        )
    )
end

# The steps of a state-space form from the state `μ + chol(Σ) ε0`, driven
# by the standard draws `ε`, one row per noise term: the state steps by
# `x_t = T x_{t-1} + R chol(Q) ε_t` and the output is `Z' x_t`.
function _statespace_forecast(ss, μ, Σ, ε, ε0)
    m = size(ss.T, 1)
    n = size(ss.Q, 1)
    ε isa AbstractMatrix && size(ε, 1) == n || throw(
        ArgumentError(
            "the draws need a matrix with $(_rows_text(n)), one per noise " *
                "term of the state-space form"
        )
    )
    x0 = _start(μ, Σ, ε0)
    drive = _mix(ss.R * _psd_cholesky(ss.Q), ε)
    r = Recurrence(Pairwise(reshape(ss.T, m, m, 1)))
    x = r(; add = drive, history = x0)
    return _output(ss.Z, x)
end
# The starting state as a one-column matrix: the filtered mean, or the
# filtered mean plus the Cholesky factor of its covariance times `ε0`.
_start(μ, Σ, ::Nothing) = _mix(_psd_cholesky(Σ), zeros(length(μ), 1), μ)
function _start(μ, Σ, ε0)
    m = length(μ)
    length(ε0) == m ||
        throw(ArgumentError("`ε0` needs $m values, one per state"))
    return _mix(_psd_cholesky(Σ), [ε0[i] for i in 1:m, _ in 1:1], μ)
end

_output(Z::AbstractVector, x) = vec(_mix(permutedims(Z), x))
_output(Z::AbstractMatrix, x) = _mix(permutedims(Z), x)

# `b .+ L ε` for loadings `L`, filled by loops: the draws are an argument
# rather than captured by a closure beside the loadings, as Enzyme needs
# runtime activity for a closure that holds constant and active arrays.
function _mix(L, ε, b = nothing)
    m = size(L, 1)
    x11 = _mix_entry(L, ε, b, 1, 1)
    x = Matrix{typeof(x11)}(undef, m, size(ε, 2))
    for t in axes(ε, 2), i in 1:m
        x[i, t] = _mix_entry(L, ε, b, i, t)
    end
    return x
end
function _mix_entry(L, ε, b, i, t)
    s = _offset(b, i) + L[i, 1] * ε[1, t]
    for j in 2:size(L, 2)
        s += L[i, j] * ε[j, t]
    end
    return s
end
_offset(::Nothing, i) = false
_offset(b, i) = b[i]

# The lower Cholesky factor of a positive semi-definite matrix, one column
# at a time without mutation so that every AD backend can differentiate
# it. A pivot at round-off level, as in the state of an exactly observed
# output, gives a zero column.
function _psd_cholesky(Q)
    m = size(Q, 1)
    tol = sqrt(eps(float(real(eltype(Q))))) * maximum(i -> abs(Q[i, i]), 1:m)
    cols = foldl(1:m; init = Vector{eltype(Q)}[]) do cols, j
        return vcat(cols, [_cholesky_column(Q, cols, j, tol)])
    end
    return [cols[j][i] for i in 1:m, j in 1:m]
end
function _dot_columns(cols, i, j, z)
    return sum(k -> cols[k][i] * cols[k][j], 1:(j - 1); init = z)
end
function _cholesky_column(Q, cols, j, tol)
    m = size(Q, 1)
    z = zero(eltype(Q))
    d = Q[j, j] - sum(k -> cols[k][j]^2, 1:(j - 1); init = z)
    d <= tol && return fill(z, m)
    l = sqrt(d)
    return [
        i < j ? z : i == j ? l :
            (Q[i, j] - _dot_columns(cols, i, j, z)) / l
            for i in 1:m
    ]
end

# The standard draws behind the noise `e`; a block without noise has none.
function _standard(model, θ, e)
    return nnoise(model) == 0 ? nothing : e ./ noise_scale(model, θ)
end

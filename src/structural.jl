@doc raw"""
    statespace(block, θ)

The linear Gaussian state-space form of `block` for parameter values `θ`,
as a named tuple of four arrays:

  - `T`, the ``m \times m`` transition;
  - `R`, the ``m \times r`` noise loading;
  - `Q`, the ``r \times r`` noise covariance;
  - `Z`, the length-``m`` observation vector,

for ``m`` states and ``r`` noise terms, with

```math
\alpha_t = T \alpha_{t-1} + R \eta_t, \quad
\eta_t \sim \mathrm{N}(0, Q), \quad
y_t = Z^\top \alpha_t.
```

The output at ``t`` already includes that step's noise.
A filter that updates the state before the noise enters, as in the
Durbin–Koopman form that StateSpaceModels.jl uses, starts from
``T \alpha_0`` with covariance ``T P_0 T^\top + R Q R^\top``.
There is no observation variance `H`: an irregular term is a state with no
memory, as [`WhiteNoise`](@ref) gives.
Other blocks raise an error that names the blocks with a state-space form.
[`kalman_loglik`](@ref) and [`linear_gaussian`](@ref) read these arrays
for the exact likelihood.

# Arguments
- `block`: a block with a linear Gaussian state-space form.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameters`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: LocalTrend, statespace
statespace(LocalTrend(), (σ_level = 0.2, σ_slope = 0.1)).T

# output

2×2 Matrix{Float64}:
 1.0  1.0
 0.0  1.0
```
"""
function statespace(block::AbstractBlock, θ)
    throw(
        ArgumentError(
            "$(_block_name(block)) has no state-space form yet; the " *
                "blocks with one are WhiteNoise, RandomWalk, AR with " *
                "noise, DummySeasonal, LocalTrend, Cycle, TrigSeasonal " *
                "and sums of them"
        )
    )
end

_block_name(block) = string(nameof(typeof(block)))
_block_name(::AR{false}) = "AR without noise"

# == blocks with one state per lag ==

@doc raw"""
    WhiteNoise()

Independent noise, ``y_t = u_t + \sigma \epsilon_t``, for the irregular
term of a structural model.

Parameters: `σ` positive.
It keeps no history.

# Examples

```jldoctest
using ComposableTimeSeries: WhiteNoise, simulate
simulate(WhiteNoise(), (; σ = 2.0), [1.0, -1.0])

# output

2-element Vector{Float64}:
  2.0
 -2.0
```
"""
struct WhiteNoise <: AbstractBlock end

parameters(::WhiteNoise) = (; σ = asℝ₊)
nstate(::WhiteNoise) = 0
nnoise(::WhiteNoise) = 1
noise_scale(::WhiteNoise, θ) = θ.σ
function build(::WhiteNoise, θ)
    return (forward = Convolution([1]), inverse = Convolution([1]))
end

@doc raw"""
    DummySeasonal(s)

A dummy seasonal of period `s`, whose last `s` values sum to the noise:

```math
\gamma_t = -\sum_{j=1}^{s-1} \gamma_{t-j} + u_t,
```

where ``u_t`` is the input plus ``\sigma \epsilon_t``.

Parameters: `σ` positive.
The history is the last `s - 1` values.

# Examples

```jldoctest
using ComposableTimeSeries: DummySeasonal, simulate
simulate(DummySeasonal(3), (; σ = 1.0), [1.0, 2.0, 0.0, 0.0])

# output

4-element Vector{Float64}:
  1.0
  1.0
 -2.0
  1.0
```
"""
struct DummySeasonal <: AbstractBlock
    s::Int
    function DummySeasonal(s::Integer)
        s >= 2 || throw(ArgumentError("a seasonal period must be at least 2"))
        return new(Int(s))
    end
end

parameters(::DummySeasonal) = (; σ = asℝ₊)
nstate(b::DummySeasonal) = b.s - 1
nnoise(::DummySeasonal) = 1
noise_scale(::DummySeasonal, θ) = θ.σ
function build(b::DummySeasonal, θ)
    return (
        forward = Recurrence(fill(-1, b.s - 1)),
        inverse = Convolution(fill(1, b.s)),
    )
end

# == blocks with a vector state ==

# A block whose state is a vector with one noise term per state, stepped
# by one coupled recurrence over the states; its output is `Z` times the
# state. With more noise terms than outputs it has no inverse.
abstract type _StateBlock <: AbstractBlock end

nstate(::_StateBlock) = 1
_vector_state(::_StateBlock) = true
nnoise(b::_StateBlock) = length(_observation(b))
function build(b::_StateBlock, θ)
    T = _transition(b, θ)
    m = size(T, 1)
    kernel = Pairwise(reshape(T, m, m, 1))
    return (forward = Recurrence(kernel), inverse = nothing)
end

function _simulate(b::_StateBlock, θ, ε, input, history, operators)
    input === nothing || throw(
        ArgumentError("a block with a vector state takes no input")
    )
    ε === nothing && throw(
        ArgumentError("a block with a vector state needs draws")
    )
    m = nnoise(b)
    _check_states(ε, m, "the draws")
    history === nothing || _check_states(history, m, "the history")
    u = _noise(b, θ, ε)
    states = _forward(operators.forward, u, _history(b, u, history))
    return vec(permutedims(_observation(b)) * states)
end

# The draws and history of a block with a vector state are matrices with
# one row per state.
function _check_states(x, m, what)
    x isa AbstractMatrix && size(x, 1) == m || throw(
        ArgumentError(
            "expected a matrix with $m rows, one per state, for $what"
        )
    )
    return nothing
end

const _MORE_NOISE = "a block with more noise terms than outputs"
function _innovations(::_StateBlock, θ, y, input, history, operators)
    return _needs_kalman(_MORE_NOISE)
end
_noise_model(::_StateBlock) = _needs_kalman(_MORE_NOISE)

function statespace(b::_StateBlock, θ)
    T = _transition(b, θ)
    σ = noise_scale(b, θ)
    m = size(T, 1)
    R = Matrix{eltype(T)}(I, m, m)
    return (T = T, R = R, Q = Diagonal(σ .^ 2) * R, Z = _observation(b))
end

@doc raw"""
    LocalTrend(; damped = false)

A local linear trend: a level and a slope, each with its own noise,

```math
\mu_t = \mu_{t-1} + \beta_{t-1} + \sigma_\mu \epsilon_{1,t}, \quad
\beta_t = \phi \beta_{t-1} + \sigma_\beta \epsilon_{2,t},
```

with output ``\mu_t``, and ``\phi = 1`` unless `damped = true`.
The draws are a `2 × T` matrix, level first; the history is the level and
slope before the first step, a `2 × 1` matrix.
It has no inverse, so its likelihood needs the Kalman filter in
[`kalman_loglik`](@ref).

Parameters: `σ_level` and `σ_slope` positive, and with damping `φ` in
``(0, 1)``.
As for [`AR`](@ref), `φ` is limited only by its transformation, so a value
set directly above one gives an explosive path without an error.

# Examples

```jldoctest
using ComposableTimeSeries: LocalTrend, simulate
ε = [0.0 0.0 0.0; 1.0 0.0 0.0]
simulate(LocalTrend(), (σ_level = 1.0, σ_slope = 1.0), ε)

# output

3-element Vector{Float64}:
 0.0
 1.0
 2.0
```
"""
struct LocalTrend{D} <: _StateBlock end
LocalTrend(; damped::Bool = false) = LocalTrend{damped}()

parameters(::LocalTrend{false}) = (σ_level = asℝ₊, σ_slope = asℝ₊)
parameters(::LocalTrend{true}) = (σ_level = asℝ₊, σ_slope = asℝ₊, φ = as𝕀)
noise_scale(::LocalTrend, θ) = [θ.σ_level, θ.σ_slope]
_damping(::LocalTrend{false}, θ) = one(θ.σ_slope)
_damping(::LocalTrend{true}, θ) = θ.φ
function _transition(b::LocalTrend, θ)
    φ = _damping(b, θ)
    return [one(φ) one(φ); zero(φ) φ]
end
_observation(::LocalTrend) = [1, 0]

@doc raw"""
    Cycle()

A stochastic cycle: a damped rotation of two states with frequency
``\lambda`` and damping ``\rho``, each state with noise of scale ``\sigma``,

```math
\begin{pmatrix} c_t \\ c^*_t \end{pmatrix} = \rho
\begin{pmatrix} \cos\lambda & \sin\lambda \\ -\sin\lambda & \cos\lambda
\end{pmatrix}
\begin{pmatrix} c_{t-1} \\ c^*_{t-1} \end{pmatrix} + \sigma \epsilon_t,
```

with output ``c_t``.
The draws are a `2 × T` matrix and the history a `2 × 1` matrix.

Parameters: `ρ` in ``(0, 1)``, `λ` in ``(0, \pi)`` and `σ` positive.

# Examples

```jldoctest
using ComposableTimeSeries: Cycle, simulate
y = simulate(Cycle(), (ρ = 1.0, λ = π / 2, σ = 1.0), [1.0 0.0; 0.0 0.0])
round.(y) .+ 0.0

# output

2-element Vector{Float64}:
 1.0
 0.0
```
"""
struct Cycle <: _StateBlock end

parameters(::Cycle) = (ρ = as𝕀, λ = as(Real, 0, π), σ = asℝ₊)
noise_scale(::Cycle, θ) = [θ.σ, θ.σ]
function _transition(::Cycle, θ)
    c, s = θ.ρ * cos(θ.λ), θ.ρ * sin(θ.λ)
    return [c s; -s c]
end
_observation(::Cycle) = [1, 0]

@doc raw"""
    TrigSeasonal(s)

A trigonometric seasonal of period `s`: one stochastic rotation for each
harmonic ``j = 1, \dots, \lfloor s/2 \rfloor`` at frequency
``\lambda_j = 2 \pi j / s``, every state with noise of scale ``\sigma``,
and output the sum of the first state of each harmonic.
For even `s` the last harmonic has one state, so there are `s - 1` states.
The draws are an `(s - 1) × T` matrix and the history an `(s - 1) × 1`
matrix.

Parameters: `σ` positive.

# Examples

```jldoctest
using ComposableTimeSeries: TrigSeasonal, simulate
y = simulate(TrigSeasonal(4), (; σ = 1.0), [1.0 0.0 0.0 0.0; zeros(2, 4)])
round.(y; digits = 12) .+ 0.0

# output

4-element Vector{Float64}:
  1.0
  0.0
 -1.0
  0.0
```
"""
struct TrigSeasonal <: _StateBlock
    s::Int
    function TrigSeasonal(s::Integer)
        s >= 2 || throw(ArgumentError("a seasonal period must be at least 2"))
        return new(Int(s))
    end
end

parameters(::TrigSeasonal) = (; σ = asℝ₊)
noise_scale(b::TrigSeasonal, θ) = fill(θ.σ, b.s - 1)
function _transition(b::TrigSeasonal, θ)
    blocks = map(1:(b.s ÷ 2)) do j
        λ = 2π * j / b.s
        2j == b.s ? fill(cos(λ), 1, 1) : [cos(λ) sin(λ); -sin(λ) cos(λ)]
    end
    return _blockdiag(blocks...) .* one(θ.σ)
end
function _observation(b::TrigSeasonal)
    return reduce(vcat, (2j == b.s ? [1] : [1, 0] for j in 1:(b.s ÷ 2)))
end

_blockdiag(blocks...) = cat(blocks...; dims = (1, 2))

# == state-space forms of the other blocks ==

# A companion matrix: `first_row` on the first row, ones below the diagonal.
function _companion(i, j, first_row)
    return i == 1 ? first_row : (i == j + 1 ? one(first_row) : zero(first_row))
end

function _scalar_statespace(T, σ)
    m = size(T, 1)
    R = reshape([i == 1 ? one(σ) : zero(σ) for i in 1:m], m, 1)
    Z = [i == 1 ? 1 : 0 for i in 1:m]
    return (T = T, R = R, Q = fill(σ^2, 1, 1), Z = Z)
end

statespace(::WhiteNoise, θ) = _scalar_statespace(fill(zero(θ.σ), 1, 1), θ.σ)
statespace(::RandomWalk, θ) = _scalar_statespace(fill(one(θ.σ), 1, 1), θ.σ)
function statespace(b::DummySeasonal, θ)
    m = b.s - 1
    T = [_companion(i, j, -one(θ.σ)) for i in 1:m, j in 1:m]
    return _scalar_statespace(T, θ.σ)
end
function statespace(b::AR{true}, θ)
    p = b.p
    p >= 1 || throw(
        ArgumentError("AR(0) has no state: use WhiteNoise for its noise")
    )
    φ = _check_length(θ.φ, p, "φ")
    T = [_companion(i, j, φ[j]) for i in 1:p, j in 1:p]
    return _scalar_statespace(T, θ.σ)
end

function statespace(s::Sum, θ)
    parts = map(statespace, s.blocks, θ[keys(s.blocks)])
    return (
        T = _blockdiag(map(p -> p.T, values(parts))...),
        R = _blockdiag(map(p -> p.R, values(parts))...),
        Q = _blockdiag(map(p -> p.Q, values(parts))...),
        Z = reduce(vcat, map(p -> p.Z, values(parts))),
    )
end

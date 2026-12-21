@doc raw"""
    VAR(m, p; noise = true)

A vector autoregression of order `p` over `m` series:

```math
y_t = \sum_{l=1}^{p} \phi_l y_{t-l} + u_t,
```

where ``y_t`` holds the `m` series at step ``t``, ``\phi_l`` is the
``m \times m`` coupling at lag ``l`` and ``u_t`` is the input plus, with
`noise = true`, ``\sigma \odot \epsilon_t``.

Draws, inputs, outputs and history are matrices with one row per series.
Parameters: `φ`, an `m × m × p` array on the real line with `φ[i, j, l]`
the effect of series `j` at lag `l` on series `i`, and, with noise, `σ`, a
positive vector with one scale per series.
The history is the last `p` outputs, oldest first.
The default noise model is a multivariate normal with independent terms of
scale `σ`; pass `noise = θ -> MvNormal(Σ)` for correlated noise.

# Arguments
- `m`: the number of series.
- `p`: the order.

# Keyword Arguments
- `noise`: whether the block adds its own noise.

# Examples

```jldoctest
using ComposableTimeSeries: VAR, simulate
φ = reshape([0.5 0.2; 0.0 0.5], 2, 2, 1)
simulate(VAR(2, 1), (; φ, σ = [1.0, 1.0]), [1.0 0.0; 1.0 0.0])

# output

2×2 Matrix{Float64}:
 1.0  0.7
 1.0  0.5
```
"""
struct VAR{N} <: AbstractBlock
    m::Int
    p::Int
end
function VAR(m::Integer, p::Integer; noise::Bool = true)
    m >= 1 || throw(ArgumentError("a VAR needs at least one series, got $m"))
    return VAR{noise}(Int(m), _order(p))
end

parameters(b::VAR{false}) = (; φ = as(Array, asℝ, b.m, b.m, b.p))
function parameters(b::VAR{true})
    return (; φ = as(Array, asℝ, b.m, b.m, b.p), σ = as(Vector, asℝ₊, b.m))
end
nstate(b::VAR) = b.p
nnoise(b::VAR{true}) = b.m
noise_scale(b::VAR{true}, θ) = _check_length(θ.σ, b.m, "σ")

# The forward pass is the coupled recurrence; its inverse subtracts the
# pressure the recurrence draws against, the lagged outputs mixed by `φ`.
function build(b::VAR, θ)
    size(θ.φ) == (b.m, b.m, b.p) || throw(
        ArgumentError(
            "`φ` has size $(size(θ.φ)); the block needs $((b.m, b.m, b.p))"
        )
    )
    r = Recurrence(Pairwise(θ.φ))
    return (forward = r, inverse = _Residual(r))
end

struct _Residual{R <: Recurrence}
    r::R
end
_run(op::_Residual, y, history) = y .- pressure(op.r, y; history)

_vector_state(::VAR) = true
_default_noise(::VAR{true}) = _independent_normal_noise

function _independent_normal_noise(θ)
    return MvNormal(Diagonal(θ.σ .^ 2))
end

function _simulate(b::VAR, θ, ε, input, history, operators)
    _check_var_rows(b, ε, "draws")
    _check_var_rows(b, input, "input")
    _check_var_rows(b, history, "history")
    u = _drive(_noise(b, θ, ε), input)
    return _forward(operators.forward, u, _history(b, u, history))
end

function _innovations(b::VAR, θ, y, input, history, operators)
    _check_var_rows(b, y, "series")
    _check_var_rows(b, input, "input")
    _check_var_rows(b, history, "history")
    u, lj = _inverse(operators.inverse, y, _history(b, y, history))
    return _undrive(u, input), lj
end

# Draws, inputs, outputs and history have one row per series.
_check_var_rows(b::VAR, ::Nothing, what) = nothing
function _check_var_rows(b::VAR, x, what)
    x isa AbstractMatrix && size(x, 1) == b.m || throw(
        ArgumentError(
            "the $what of a VAR over $(b.m) series need a matrix with " *
                "$(_rows_text(b.m)), one per series"
        )
    )
    return nothing
end

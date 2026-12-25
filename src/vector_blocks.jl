# A block over `m` series, run as the rows of one recurrence with a dense
# coupling per lag. Draws, inputs, outputs and history are matrices with one
# row per series, and the noise at each step is a vector with one scale per
# series.
abstract type _VectorBlock{N} <: AbstractBlock end

nnoise(b::_VectorBlock{true}) = b.m
noise_scale(b::_VectorBlock{true}, θ) = _check_length(θ.σ, b.m, "σ")
_vector_state(::_VectorBlock) = true

function _series_count(m)
    m >= 1 || throw(
        ArgumentError("a vector block needs at least one series, got $m")
    )
    return Int(m)
end

# The couplings, `m × m × k`, and with noise one scale per series.
_couplings(b::_VectorBlock, k) = as(Array, asℝ, b.m, b.m, k)
_with_scales(b::_VectorBlock{false}, c) = c
_with_scales(b::_VectorBlock{true}, c) = merge(c, (; σ = as(Vector, asℝ₊, b.m)))

_couplings_of(b, θ, name::Val{K}, k) where {K} =
    _check_coupling(_given(θ, name, b.m, b.m, 0), b.m, k, K)
function _check_coupling(c, m, k, name)
    size(c) == (m, m, k) || throw(
        DimensionMismatch(
            "`$name` has size $(size(c)); the block needs $((m, m, k))"
        )
    )
    return c
end

# The kernel with couplings `c`, `m × m × k`, at lags 1 to `k`, or at every
# `s`-th lag, which reads those lags alone.
_coupled(c) = Pairwise(c)
_coupled(c, s) = Lags(s:s:(s * size(c, 3)), Pairwise(c))

# The recurrence with couplings `φ` runs forwards; its inverse subtracts the
# lagged outputs mixed by `φ`.
function _vector_autoregression(φ, s...)
    r = Recurrence(_coupled(φ, s...))
    return (forward = r, inverse = _Residual(r))
end
# A moving average adds the lagged inputs mixed by `θ`; its inverse is the
# recurrence with couplings `-θ`.
function _vector_moving_average(θ, s...)
    r = Recurrence(_coupled(θ, s...))
    return (forward = _Lagged(r), inverse = Recurrence(_coupled(-θ, s...)))
end

struct _Lagged{R <: Recurrence}
    r::R
end
_run(op::_Lagged, x, history) = x .+ pressure(op.r, x; history)
Adapt.@adapt_structure _Lagged

# The noise plus the input, and the history, inline as `_history` is.
@inline function _vector_drive(b::_VectorBlock, θ, ε, input, history)
    _check_vector_rows(b, ε, "draws")
    _check_vector_rows(b, input, "input")
    _check_vector_rows(b, history, "history")
    u = _drive(_noise(b, θ, ε), input)
    return u, _history(b, u, history)
end

function _simulate(b::_VectorBlock, θ, ε, input, history, operators)
    u, h = _vector_drive(b, θ, ε, input, history)
    return _forward(operators.forward, u, h)
end
function _resume(b::_VectorBlock, θ, ε, input, history, operators)
    u, h = _vector_drive(b, θ, ε, input, history)
    return _forward_resume(operators.forward, u, h)
end

function _innovations(b::_VectorBlock, θ, y, input, history, operators)
    _check_vector_rows(b, y, "series")
    _check_vector_rows(b, input, "input")
    _check_vector_rows(b, history, "history")
    u, lj = _inverse(operators.inverse, y, _history(b, y, history))
    return _undrive(u, input), lj
end

_check_vector_rows(b::_VectorBlock, ::Nothing, what) = nothing
function _check_vector_rows(b::_VectorBlock, x, what)
    x isa AbstractMatrix && size(x, 1) == b.m || throw(
        DimensionMismatch(
            "the $what of a block over $(b.m) series need a matrix with " *
                "$(_rows_text(b.m)), one per series"
        )
    )
    return nothing
end

function _order(n)
    n >= 0 || throw(ArgumentError("an order must be at least 0, got $n"))
    return Int(n)
end

function _period(s)
    s >= 1 || throw(ArgumentError("a period must be at least 1, got $s"))
    return Int(s)
end

function _check_length(x, n, name)
    length(x) == n || throw(
        DimensionMismatch("`$name` has length $(length(x)); the block needs $n")
    )
    return x
end

# Coefficients of `n` lags: a vector, or a matrix with one column per step.
_check_coefficients(c, n, name) = _check_length(c, n, name)
function _check_coefficients(c::AbstractMatrix, n, name)
    size(c, 1) == n || throw(
        DimensionMismatch(
            "`$name` has $(_rows_text(size(c, 1))); the block needs $n, one " *
                "per lag"
        )
    )
    return c
end

# Lag coefficients `c` placed at every `s`-th lag, zero between them.
_spread(c, s) = vec(permutedims(c) .* vcat(zeros(Int, s - 1), 1))

# The kernel from lag 0, with weight one there, as an operator that adds its
# current input needs.
_with_lag_zero(c) = vcat(one(eltype(c)), c)

_autoregression(φ) =
    (forward = Recurrence(φ), inverse = Convolution(_with_lag_zero(-φ)))
_moving_average(θ) =
    (forward = Convolution(_with_lag_zero(θ)), inverse = Recurrence(-θ))
# Both directions share the matrix of coefficients that change over time.
function _autoregression(φ::AbstractMatrix)
    r = Recurrence(TimeVarying(φ))
    return (forward = r, inverse = _Residual(r))
end
function _moving_average(θ::AbstractMatrix)
    r = Recurrence(TimeVarying(-θ))
    return (forward = _Residual(r), inverse = r)
end

# The inverse of a recurrence: each value less its lagged values, weighted by
# the recurrence's kernel.
struct _Residual{R <: Recurrence}
    r::R
end
_run(op::_Residual, y, history) = y .- pressure(op.r, y; history)
Adapt.@adapt_structure _Residual

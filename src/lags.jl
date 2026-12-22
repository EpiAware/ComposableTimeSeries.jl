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
_with_lag_zero(c::AbstractMatrix) =
    TimeVarying(vcat(fill(one(eltype(c)), 1, size(c, 2)), c))
_kernel(c) = c
_kernel(c::AbstractMatrix) = TimeVarying(c)

_autoregression(φ) = (
    forward = Recurrence(_kernel(φ)),
    inverse = Convolution(_with_lag_zero(-φ)),
)
_moving_average(θ) = (
    forward = Convolution(_with_lag_zero(θ)),
    inverse = Recurrence(_kernel(-θ)),
)

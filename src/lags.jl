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

# Lag coefficients `c` placed at every `s`-th lag, zero between them.
# The kernels stay dense: ComposableRecurrences' sparse `Lags` takes no empty
# lag list, so an order of 0 would change the kernel type, and it is a
# recurrence kernel only, while the inverses are convolutions.
_spread(c, s) = vec(permutedims(c) .* vcat(zeros(Int, s - 1), 1))

_autoregression(φ) = (
    forward = Recurrence(φ),
    inverse = Convolution(vcat(one(eltype(φ)), -φ)),
)
_moving_average(θ) = (
    forward = Convolution(vcat(one(eltype(θ)), θ)),
    inverse = Recurrence(-θ),
)

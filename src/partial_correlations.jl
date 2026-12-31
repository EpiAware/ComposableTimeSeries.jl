# The upper triangular factor of an `n × n` correlation matrix from
# unconstrained values, by column. `tanh` maps each value to the partial
# correlation of rows `i` and `j` given the rows before `i`, and these can take
# any values in (-1, 1) (Lewandowski et al. 2009). `corr_cholesky_factor` of
# TransformVariables is the same map, but writes into an array, for which Enzyme
# reverse gives a wrong gradient without an error.
struct _PartialCorrelations <: VectorTransform
    n::Int
end

dimension(t::_PartialCorrelations) = t.n * (t.n - 1) ÷ 2
_pair(i, j) = (j - 1) * (j - 2) ÷ 2 + i

# With partial correlations `r` and their `s = sqrt(1 - r^2)`, row `i` of a
# column is `r[i]` times each `s` above it, and the diagonal is all of them.
function _correlation_factor(n, r, s)
    return [_factor_entry(r, s, i, j) for i in 1:n, j in 1:n]
end
function _factor_entry(r, s, i, j)
    i > j && return zero(eltype(r))
    x = i == j ? one(eltype(r)) : r[_pair(i, j)]
    for k in 1:(i - 1)
        x *= s[_pair(k, j)]
    end
    return x
end

# Value `k` of column `j` scales its own row, twice, and each one below it.
function _correlation_logjac(n, x)
    ℓ = zero(float(eltype(x)))
    for j in 2:n, k in 1:(j - 1)
        v = x[_pair(k, j)]
        ℓ += (j + 1 - k) * (log(oftype(ℓ, 2)) + v - log1pexp(2v))
    end
    return ℓ
end

function transform_with(
        flag::LogJacFlag, t::_PartialCorrelations, x::AbstractVector, index
    )
    d = dimension(t)
    z = x[index:(index + d - 1)]
    U = _correlation_factor(t.n, tanh.(z), sech.(z))
    ℓ = flag isa NoLogJac ? flag : _correlation_logjac(t.n, z)
    return U, ℓ, index + d
end

inverse_eltype(::_PartialCorrelations, ::Type{V}) where {V} = float(eltype(V))

function _partials(t::_PartialCorrelations, U)
    unit = size(U) == (t.n, t.n) &&
        all(j -> U[j, j] > 0 && sum(abs2, U[1:j, j]) ≈ 1, 1:t.n)
    unit || throw(
        ArgumentError(
            "`U` is not the upper factor of a correlation matrix of " *
                "$(t.n) rows, as `cholesky(Ω).U` gives"
        )
    )
    return [
        U[i, j] / sqrt(sum(abs2, U[i:j, j])) for j in 2:t.n for i in 1:(j - 1)
    ]
end

function inverse_at!(
        x::AbstractVector, index, t::_PartialCorrelations, U::AbstractMatrix
    )
    d = dimension(t)
    x[index:(index + d - 1)] = atanh.(_partials(t, U))
    return index + d
end

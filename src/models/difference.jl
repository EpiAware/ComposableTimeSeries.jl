@doc raw"""
    Differencing(d; period = 1)

Differencing of order `d` at lag `period`, with no parameters and no noise.

The forward operator sums its input `d` times at that lag, and the inverse
operator differences its output `d` times:

```math
(1 - B^s)^d y_t = u_t,
```

where ``B`` is the backshift operator and ``s`` the period.
The history is the last `d s` outputs, oldest first, as levels and not
as differences.
The order `d` is at least 0, with `d = 0` passing the input through, and
the period at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: Differencing, simulate
simulate(Differencing(1), (;), nothing; input = [1.0, 2.0, 3.0])

# output

3-element Vector{Float64}:
 1.0
 3.0
 6.0
```

With second differences of zero, a series continues in a straight line.

```jldoctest
using ComposableTimeSeries: Differencing, simulate
simulate(Differencing(2), (;), nothing; input = zeros(3), history = [5.0, 7.0])

# output

3-element Vector{Float64}:
  9.0
 11.0
 13.0
```
"""
struct Differencing{S} <: AbstractBlock
    d::Int
    period::Int
    function Differencing(d::Integer; period::Integer = 1)
        return new{period > 1}(_order(d), _period(period))
    end
end

parameter_space(::Differencing) = (;)
nhistory(b::Differencing) = b.d * b.period

# A dense kernel is faster at a period of one, and `S` is whether it is longer.
build(b::Differencing{false}, θ) = _autoregression(_binomial_lags(b.d))
build(b::Differencing{true}, θ) = _autoregression(_binomial_lags(b.d), b.period)
# Integer coefficients keep the element type of the series.
_binomial_lags(d) = [-(-1)^k * binomial(d, k) for k in 1:d]

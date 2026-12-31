# The steps, the degree and every knot of a spline, from which its basis
# follows, and the gap between them, or zero when the user gives the knots. An
# end that the curve stops at has a knot `degree + 1` times.
struct _Knots
    n::Int
    degree::Int
    all::Vector{Float64}
    every::Int
end
_inner(k::_Knots) = k.all[(k.degree + 2):(end - k.degree - 1)]
# The knots as a user gives them, with the outer ones only if they are not the
# first and last steps.
function _given(k::_Knots)
    start = first(k.all) < 1 ? k.all[1:1] : Float64[]
    stop = last(k.all) > _stop(k.n, k.degree) ? k.all[end:end] : Float64[]
    return [start; _inner(k); stop]
end
# A coefficient of degree 0 holds up to the next knot, so a knot at the last
# step has a coefficient of its own.
_stop(n, degree) = degree == 0 ? n + 1 : n

const _SplineBasis = _Basis{_Knots, Nothing, Matrix{Float64}, Nothing}
# By the steps, the degree and the gap or the knots given.
const _SPLINES = _Kept{Any, _SplineBasis}()

@doc raw"""
    Spline(n; every, degree = 3)
    Spline(n; knots, degree = 3)

A smooth curve over `n` steps from a few coefficients, a B-spline.

It follows the block that makes the coefficients in a [`chain`](@ref), so that
block takes a draw for each coefficient and not for each step:

- `chain(RandomWalk(), Spline(84; every = 7))` is a curve whose coefficients
  follow a random walk.
- `chain(RandomWalk(), Spline(84; every = 7), Differencing(1))` has a curve for
  the change at each step.
- `chain(WhiteNoise(), Differencing(1), Spline(84; knots))` takes a vector for
  `σ`, so the steps of the walk can be smaller where the knots are closer.

With `degree = 0` it holds each coefficient for `every` steps, so
`chain(RandomWalk(), Spline(84; every = 7, degree = 0))` is a random walk that
moves once a week.

There are `degree + 1` coefficients more than knots between the first and last
steps, or between the ends of the curve where `knots` puts them further out.
With `degree = 1` or more the curve starts at the first coefficient.
It has no parameters, no noise and no inverse, so a model with one has no
likelihood of its own.
Score observations of it with [`observe`](@ref).
Its basis is worked out once and kept, so a model can build the block on each
call.

# Arguments
- `n`: the number of steps.

# Keyword Arguments
- `every`: the gap between knots, in steps from the first.
  The knots go on past the last step with the same gap, so the last step moves
  as much as the ones before it, and more steps leave the earlier ones as they
  are.
  The first step moves more than the others, about 3.5 times as much for a cubic
  over a random walk with `every = 7`.
  To avoid that give `knots` that start well before the first step, such as
  `-20:7:120` for 100 steps.
- `knots`: the knots themselves, in place of `every`: increasing steps, which
  need not be whole.
  Knots that are closer together let the curve change faster there.
  The first and last coefficients are the values at the ends of the curve.
  The curve starts at the first step and ends at the last one, unless the first
  of `knots` is before that or the last is after it.
  The curve then starts or ends there, and the steps show the part of it that
  they cover.
- `degree`: the degree of the curve between knots, 3 for a cubic.

# Examples

```jldoctest
using ComposableTimeSeries: RandomWalk, Spline, chain, simulate
weekly = chain(RandomWalk(), Spline(6; every = 3, degree = 0))
simulate(weekly, (; σ = 1.0), [1.0, 2.0])

# output

6-element Vector{Float64}:
 1.0
 1.0
 1.0
 3.0
 3.0
 3.0
```
"""
struct Spline{B} <: AbstractBlock
    basis::B
end
function Spline(
        n::Integer; every::Union{Nothing, Integer} = nothing,
        knots::Union{Nothing, AbstractVector{<:Real}} = nothing,
        degree::Integer = 3
    )
    n >= 2 || throw(ArgumentError("a spline needs at least two steps"))
    degree >= 0 || throw(ArgumentError("the degree cannot be negative"))
    (every === nothing) == (knots === nothing) && throw(
        ArgumentError("a spline takes either `every` or `knots`")
    )
    every === nothing || every >= 1 ||
        throw(ArgumentError("`every` is at least one step"))
    gap = every === nothing ? Tuple(knots) : Int(every)
    return Spline(_spline_basis(Int(n), Int(degree), gap))
end
function _spline_basis(n, degree, gap)
    return _keep(_SPLINES, (n, degree, gap)) do
        k = _knots(n, degree, gap)
        _Basis(k, nothing, _spline_table(k), nothing)
    end
end
# A model that holds a real number has the knots alone, as `_settle` says.
_ready(k::_Knots) = _store(k)
_store(k::_Knots) =
    _spline_basis(k.n, k.degree, k.every > 0 ? k.every : Tuple(_given(k)))
_knots(b::Spline) = b.basis isa _Knots ? b.basis : b.basis.grid

# A spline reads as many knots past the gap that it is in as its degree, and the
# last gap is the one that holds the last step.
function _knots(n, degree, every::Int)
    gaps = cld(_stop(n, degree) - 1, every)
    later = range(1 + every; step = every, length = gaps + degree)
    return _Knots(n, degree, [fill(1.0, degree + 1); later], every)
end
function _knots(n, degree, knots::Tuple)
    issorted(knots; lt = <=) ||
        throw(ArgumentError("the knots have to increase"))
    start, stop, inner = 1.0, _stop(n, degree), knots
    if !isempty(inner) && first(inner) <= start
        start, inner = first(inner), Base.tail(inner)
    end
    if !isempty(inner) && last(inner) >= stop
        stop, inner = last(inner), Base.front(inner)
    end
    ends = degree + 1
    return _Knots(n, degree, [fill(start, ends); inner...; fill(stop, ends)], 0)
end

# The basis functions at every step, one row each, by the recursion of Cox and
# de Boor: those of degree `d` are weighted means of those of degree `d - 1`.
function _spline_table((; n, degree, all)::_Knots)
    K = length(all) - degree - 1
    Φ = zeros(K + 1, n)
    for x in 1:n
        i = min(searchsortedlast(all, x), K)
        Φ[i, x] = 1
        for d in 1:degree, j in (i - d):i
            rise = _weight(x - all[j], all[j + d] - all[j])
            fall = _weight(all[j + d + 1] - x, all[j + d + 1] - all[j + 1])
            Φ[j, x] = rise * Φ[j, x] + fall * Φ[j + 1, x]
        end
    end
    return Φ[1:K, :]
end
# Repeated knots have no gap, and no basis function between them.
_weight(distance, gap) = gap > 0 ? distance / gap : 0.0

parameter_space(::Spline) = (;)
nhistory(::Spline) = 0
build(b::Spline, θ) = (forward = _Weigh(_ready(b.basis)), inverse = nothing)

# The curve from its coefficients.
struct _Weigh{B}
    basis::B
end
function _run(w::_Weigh, x, history)
    (; grid) = w.basis
    K = _spline_inputs(grid, grid.n)
    size(x)[end] == K || throw(
        DimensionMismatch(
            "this spline has $K coefficients, so the blocks before it need " *
                "$K draws for each series, got $(size(x)[end])"
        )
    )
    return _path(x, _values, w.basis, 1:(grid.n))
end
_forward_resume(::_Weigh, x, history) = throw(
    ArgumentError(
        "a spline covers a fixed number of steps and cannot be forecast: " *
            "build it for the steps to come as well"
    )
)
Adapt.adapt_structure(to, w::_Weigh) = _Weigh(_adapt(to, w.basis))
_map_basis(f, b::Spline) = Spline(f(b.basis))

# The number of steps of the input that gives `n` steps of output.
_input_steps(block, n) = n
_input_steps(b::Spline, n) = _spline_inputs(_knots(b), n)
function _spline_inputs(k::_Knots, n)
    n == k.n || throw(
        ArgumentError("this spline covers $(k.n) steps, and not $n")
    )
    return length(k.all) - k.degree - 1
end
_input_steps(blocks::Tuple, n) = foldr(_input_steps, blocks; init = n)

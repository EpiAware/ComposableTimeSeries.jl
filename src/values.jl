# Checks and tidies the values a user gives with a model.

# == parameters ==

# An error for a name that is not a parameter, unless `open`, and for a missing
# parameter, unless it has no values, such as `θ` of an `ARIMA(1, 0, 0)`.
# Without draws, `ε = nothing`, the noise scale is not read and can be missing.
# Names are compared by type, so this costs nothing when they match.
function _check_parameters(model, θ::NamedTuple, ε = (), open::Bool = false)
    names, given = _parameter_names(model), Val(keys(θ))
    open || _check_known(_without(given, names), names)
    _unscaled(model, ε) ||
        _check_missing(_without(names, given), names, model)
    return _check_sum(_inner_sum(model), θ, ε)
end
_check_parameters(model, θ, ε = (), open::Bool = false) = throw(
    ArgumentError("the parameter values are a named tuple, got a $(typeof(θ))")
)

_unscaled(model, ε) = false
_unscaled(model, ::Nothing) = nnoise(model) > 0
_unscaled(o::Observed, ε::Nothing) = _unscaled(o.block, ε)
# These cannot run without draws.
_unscaled(::_StateBlock, ::Nothing) = false

function _parameter_names(model)
    T = Base.promote_op(parameter_space, typeof(model))
    T <: NamedTuple && isconcretetype(T) && return Val(fieldnames(T))
    return Val(keys(parameter_space(model)))
end
@generated _without(::Val{A}, ::Val{B}) where {A, B} = Val(filter(!in(B), A))

_check_known(::Val{()}, ::Val{names}) where {names} = nothing
function _check_known(::Val{unknown}, ::Val{names}) where {unknown, names}
    takes = isempty(names) ? "no parameters" : _listed(names)
    throw(
        ArgumentError(
            "$(_listed(unknown)) $(length(unknown) == 1 ? "is" : "are") not " *
                "in this model, which takes $takes"
        )
    )
end
_listed(names) = join(("`$k`" for k in names), ", ", " and ")

_check_missing(::Val{()}, ::Val{names}, model) where {names} = nothing
function _check_missing(
        ::Val{missed}, ::Val{names}, model
    ) where {missed, names}
    space = parameter_space(model)
    for k in missed
        dimension(space[k]) == 0 || throw(
            ArgumentError(
                "there is no value for `$k`: the model takes $(_listed(names))"
            )
        )
    end
    return nothing
end

# The parameters of each block in a sum are a named tuple of their own.
_inner_sum(model) = nothing
_inner_sum(s::Sum) = s
_inner_sum(c::Chain) = _inner_sum(first(c.blocks))
_inner_sum(
    m::Union{Replicate, Regression, Loaded, Correlated, Observed}
) =
    _inner_sum(m.block)
_check_sum(::Nothing, θ, ε) = nothing
function _check_sum(s::Sum, θ, ε)
    K = keys(s.blocks)
    return _check_parts(
        values(s.blocks), values(θ[K]), map(k -> _draws_of(ε, k), K)
    )
end
# Enzyme forward refuses a `foreach` over three tuples, which it cannot tell
# keeps none of the values.
_check_parts(::Tuple{}, ::Tuple{}, ::Tuple{}) = nothing
function _check_parts(blocks, θs, εs)
    _check_parameters(first(blocks), first(θs), first(εs))
    return _check_parts(Base.tail(blocks), Base.tail(θs), Base.tail(εs))
end
_draws_of(ε, k) = ()
_draws_of(::Nothing, k) = nothing
_draws_of(ε::NamedTuple, k) = get(ε, k, ())

# == arrays without one type of number ==

# Enzyme copies an array of `Union{Missing, Float64}` or of `Real` with a wrong
# derivative and no error, whatever it holds. Such an array from the user
# becomes one with a single type of number here. `convert` to an `Array` is
# never wrong on any backend, where a comprehension or a broadcast can fail.
# Without `@constprop :none` Julia does not inline a call on a global constant,
# and Enzyme then needs runtime activity.
_plain(x, name) = x
_plain(x::Tuple, name) = _each(v -> _plain(v, name), x)
_plain(x::NamedTuple, name) =
    NamedTuple{keys(x)}(_plain(values(x), name))
Base.@constprop :none @inline function _plain(
        x::AbstractArray{T}, name
    ) where {T}
    isconcretetype(T) && return x
    any(ismissing, x) && _has_gap(name)
    # The type without `Missing`. Mooncake can crash on `nonmissingtype`.
    S = typeintersect(T, Number)
    isconcretetype(S) && T <: Union{Missing, S} && return convert(Array{S}, x)
    # The numbers can be those of a backend, such as dual numbers.
    P = mapreduce(typeof, promote_type, x; init = Bool)
    P <: Number && isconcretetype(P) || _not_numbers(P, name)
    return convert(Array{P}, x)
end
@noinline _has_gap(name) = throw(
    ArgumentError(
        "there is a missing value in the $name. Only a series that a filter " *
            "scores can have one"
    )
)
@noinline _not_numbers(P, name) = throw(
    ArgumentError(
        "the elements of the $name have no common type of number, but `$P`"
    )
)

# == history ==

# The history with an entry for every block, `nothing` for one left out. The
# entries are found first, which Julia does as it compiles for a constant
# history. Enzyme needs runtime activity for a constant array that a call
# returns, so every function here that passes on the history has `@inline`.
@inline _attach_history(model, history) =
    _plain(_route_history(model, history), "history")

_route_history(model, ::Union{Nothing, Tuple{}}) = nothing
@inline _route_history(model, history) = _full_history(model, history)

_full_history(block, history) = history
@inline _full_history(
    m::Union{Replicate, Loaded, Correlated, Observed}, history
) =
    _full_history(m.block, history)
@inline _full_history(c::Chain, history) = _spread(c.blocks, history)
@inline _full_history(r::Regression, history) =
    _spread((r.block, r.covariates), history)
@inline function _full_history(s::Sum, history::NamedTuple)
    names = keys(s.blocks)
    given = merge(map(_ -> _NoEntry(), s.blocks), history)
    return NamedTuple{names}(
        _each(_named_history, values(s.blocks), values(given[names]), names)
    )
end
struct _NoEntry end
@inline _named_history(block, history, name) = _route_history(block, history)
_named_history(block, ::_NoEntry, name) =
    _has_history(nhistory(block)) ? _throw_no_entry(name) : nothing
@noinline _throw_no_entry(name) =
    throw(ArgumentError("no entry `$name` in the history of the sum"))

# As `map`, which calls `Base.tail` on the tuples, and Enzyme refuses a constant
# array that a call returns.
@generated function _each(f, xs::Tuple, more::Tuple...)
    at(i) = (:(xs[$i]), (:(more[$k][$i]) for k in eachindex(more))...)
    calls = (:(f($(at(i)...))) for i in 1:fieldcount(xs))
    return Expr(:block, Expr(:meta, :inline), Expr(:tuple, calls...))
end

# A tuple with an entry for every block, or for every block with a history. The
# history of a single block with one can be given alone, unless it is a tuple
# itself, as for a regression, which would read as one entry for each block.
@inline _spread(blocks, history) = _spread(blocks, (history,))
@inline function _spread(blocks, history::Tuple)
    if length(history) == length(blocks)
        _each(_check_unused, blocks, history)
        return _each(_route_history, blocks, history)
    end
    n = count(b -> _has_history(nhistory(b)), blocks)
    n == length(history) || throw(
        DimensionMismatch(
            "the history has $(_count(length(history), "part")), but $n of " *
                "the $(length(blocks)) blocks start from past values: " *
                "`nhistory` gives $(map(nhistory, blocks))"
        )
    )
    return _place(blocks, history)
end
# The state of an `HSGP` is the number of steps it has run.
_check_unused(b, ::Union{Nothing, Integer}) = nothing
_check_unused(b, history) =
    _has_history(nhistory(b)) || isempty(history) || _throw_unused(b)
# On its own so that the check is small enough to be compiled into its caller:
# Enzyme refuses a history that passes through a call.
@noinline _throw_unused(b) = throw(
    ArgumentError(
        "the history has values for $(_text(b)), which starts from no past " *
            "values. The history of one block that is a tuple itself, as " *
            "for a regression, goes in a tuple: `(h,)`"
    )
)
# `_prepend` on its own lets Julia put the tuple together as it compiles. Enzyme
# refuses a constant history in one put together as the code runs.
_place(::Tuple{}, ::Tuple{}) = ()
@inline function _place(blocks, history)
    b, rest = first(blocks), Base.tail(blocks)
    _has_history(nhistory(b)) || return _prepend(nothing, _place(rest, history))
    h = _route_history(b, first(history))
    return _prepend(h, _place(rest, _rest(history)))
end
# See `_plain` for `@constprop`.
Base.@constprop :none @inline _prepend(x, rest::Tuple) = (x, rest...)
Base.@constprop :none @inline _rest(t::Tuple) = Base.tail(t)
_has_history(n::Integer) = n > 0
_has_history(ns) = any(_has_history, values(ns))
_count(n, one) = "$n $one$(n == 1 ? "" : "s")"

# == support ==

# The support of each element: the image of ±Inf under its transformation.
function _support(t)
    x = as((; value = t))
    n = dimension(x)
    lower, upper = transform(x, fill(-Inf, n)), transform(x, fill(Inf, n))
    return lower.value, upper.value
end

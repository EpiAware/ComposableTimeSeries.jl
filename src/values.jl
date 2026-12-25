# The values a user attaches to a model, its parameters and its history, in the
# full form that the rest of the package reads.

# == parameters ==

# `θ` with the empty parameters that were left out, such as `θ` of an
# `ARIMA(1, 0, 0)`. A name that is not a parameter is an error, unless `open`.
# Names are compared by type, so this costs nothing when they match.
function _attach(model, θ::NamedTuple, open::Bool = false)
    names, given = _parameter_names(model), Val(keys(θ))
    unknown, left_out = _without(given, names), _without(names, given)
    open || _check_known(unknown, names)
    return _attach_sum(_inner_sum(model), _fill(left_out, names, model, θ))
end
_attach(model, θ, open::Bool = false) = throw(
    ArgumentError("the parameter values are a named tuple, got a $(typeof(θ))")
)

function _parameter_names(model)
    T = Base.promote_op(parameter_space, typeof(model))
    T <: NamedTuple && isconcretetype(T) && return Val(fieldnames(T))
    return Val(keys(parameter_space(model)))
end
Base.@assume_effects :foldable function _without(
        ::Val{A}, ::Val{B}
    ) where {A, B}
    return Val(filter(!in(B), A))
end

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

_fill(::Val{()}, names, model, θ) = θ
function _fill(::Val{left_out}, names, model, θ) where {left_out}
    space = parameter_space(model)
    empty = map(k -> _empty(k, space[k], names), left_out)
    return merge(θ, NamedTuple{left_out}(empty))
end
# Integers, so that the values keep the number type of the other parameters.
function _empty(name, transformation, ::Val{names}) where {names}
    dimension(transformation) == 0 || throw(
        ArgumentError(
            "there is no value for `$name`: the model takes $(_listed(names))"
        )
    )
    return zeros(Int, size(transform(transformation, Float64[])))
end

# The parameters of each block in a sum are a named tuple of their own.
_inner_sum(model) = nothing
_inner_sum(s::Sum) = s
_inner_sum(m::Union{Replicate, Regression, Loaded, Observed}) =
    _inner_sum(m.block)
_attach_sum(::Nothing, θ) = θ
_attach_sum(s::Sum, θ) =
    merge(θ, map(_attach, s.blocks, θ[keys(s.blocks)]))

# == history ==

# The history with an entry for every block, `nothing` for one left out.
_attach_history(model, ::Nothing) = nothing
_attach_history(model, history) = _full_history(model, history)

_full_history(block, history) = history
_full_history(block, ::Tuple{}) = nothing
_full_history(m::Union{Replicate, Loaded, Observed}, history) =
    _full_history(m.block, history)
_full_history(c::Chain, history) = _spread(c.blocks, history)
_full_history(r::Regression, history) =
    _spread((r.block, r.covariates), history)
function _full_history(s::Sum, history::NamedTuple)
    return map(s.blocks, NamedTuple{keys(s.blocks)}(keys(s.blocks))) do b, k
        haskey(history, k) || _has_history(nhistory(b)) || return nothing
        haskey(history, k) ||
            throw(ArgumentError("no entry `$k` in the history of the sum"))
        return _attach_history(b, history[k])
    end
end

# A tuple with an entry for every block, or for every block with a history. The
# history of a single block with one can be given alone.
_spread(blocks, history) = _spread(blocks, (history,))
function _spread(blocks, history::Tuple)
    length(history) == length(blocks) &&
        return map(_attach_history, blocks, history)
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
_place(::Tuple{}, ::Tuple{}) = ()
function _place(blocks, history)
    b, rest = first(blocks), Base.tail(blocks)
    _has_history(nhistory(b)) || return (nothing, _place(rest, history)...)
    h = _attach_history(b, first(history))
    return (h, _place(rest, Base.tail(history))...)
end
_has_history(n::Integer) = n > 0
_has_history(ns) = any(_has_history, values(ns))
_count(n, one) = "$n $one$(n == 1 ? "" : "s")"

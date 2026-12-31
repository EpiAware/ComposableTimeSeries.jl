@doc raw"""
    ComposableTimeSeriesComposableFormulasExt

Lets a formula from ComposableFormulas.jl take a model as a term, as in
`trend(week)` for one series or `(trend(week) | place)` for one in each place.
"""
module ComposableTimeSeriesComposableFormulasExt

using ComposableFormulas: ComposableFormulas, Parameter
using ComposableTimeSeries: ComposableTimeSeries, AbstractBlock, Observed,
    nnoise, parameter_space, replicate, simulate, _draw_size, _inner_sum,
    _model_prior, _no_draws, _PartialAutocorrelations, _default_prior,
    _durbin_levinson, _support, _vector_state
using Distributions: LogNormal
using TransformVariables: dimension

# How a model reads a table: the column with the steps, all the steps, those
# from the first to the last with data, and the groups with a series each.
struct SeriesTerm{B, P, S <: AbstractRange}
    model::B
    # Whether the groups run one by one, for a model that `replicate` refuses
    # or for parameters that differ between them, which `own` names.
    apart::Bool
    own::Tuple
    parameters::P
    column::Symbol
    steps::S
    seen::UnitRange{Int}
    group::Union{Nothing, Symbol}
    levels::Vector
end

# What the values need for the rows of a table. `space` has the transformation
# of each parameter that is a partial autocorrelation, and `at` the place of
# each row in the path. With `Apart`, each group has a row of each parameter in
# `Own`.
struct SeriesNumbers{Apart, Own, B, K <: NamedTuple}
    model::B
    space::K
    groups::Int
    n::Int
    seen::UnitRange{Int}
    at::Vector{Int}
end
function SeriesNumbers{Apart, Own}(model, space, rest...) where {Apart, Own}
    return SeriesNumbers{Apart, Own, typeof(model), typeof(space)}(
        model, space, rest...
    )
end

function ComposableFormulas.read_term(
        model::AbstractBlock, columns, data, known, group = nothing;
        separate::Tuple{Vararg{Symbol}} = ()
    )
    length(columns) == 1 && only(columns) isa Symbol || throw(
        ArgumentError(
            "a time series term takes one column, that of the time, as in " *
                "`trend(week)`"
        )
    )
    _inner_sum(model) === nothing || throw(
        ArgumentError(
            "a sum of blocks cannot be one term of a formula: write each " *
                "block as a term of its own"
        )
    )
    column = only(columns)
    steps = _steps(known[column], column)
    seen = UnitRange(
        map(v -> _step(v, first(steps), step(steps)), extrema(data[column]))...
    )
    levels = group === nothing ? [nothing] : unique(known[group])
    S = length(levels)
    apart = group !== nothing && (_vector_state(model) || !isempty(separate))
    several = group === nothing || apart ? model : replicate(model, S)
    draws = _draws(several, length(steps), apart ? S : 0)
    # A parameter with no values, such as `θ` of an `ARIMA(1, 1, 0)`, is left
    # out.
    space = parameter_space(several)
    used = filter(k -> dimension(space[k]) > 0, keys(space))
    _check_separate(separate, space[used])
    own = apart ? _own(model, separate, used, S) : ()
    parameters = merge(
        NamedTuple{used}(
            map(used) do k
                _parameter(several, space[k], k, k in own ? (S,) : ())
            end
        ), draws
    )
    return SeriesTerm(
        several, apart, own, parameters, column, steps, seen, group, levels
    )
end

function _check_separate(separate, space)
    names = keys(space)
    i = findfirst(!in(names), separate)
    i === nothing || throw(
        ArgumentError(
            "`separate` names the parameter `$(separate[i])`, and the model " *
                "has " * join(("`$k`" for k in names), ", ", " and ")
        )
    )
    i = findfirst(k -> length(_size(space[k])) > 1, separate)
    i === nothing || throw(
        ArgumentError(
            "`separate` names the parameter `$(separate[i])`, which is a " *
                "matrix, and only a number or a vector can differ between " *
                "groups"
        )
    )
    return nothing
end
# Also the parameters that are the draws of a series, such as the weights of an
# `HSGP`, which always have a row for each group.
function _own(model, separate, names, S)
    _vector_state(model) && return separate
    one, each = parameter_space(model), parameter_space(replicate(model, S))
    return filter(k -> k in separate || _size(one[k]) != _size(each[k]), names)
end
_size(t) = size(first(_support(t)))

# With `rows`, one for each group.
_parameter(model, t::_PartialAutocorrelations, name, rows) =
    Parameter(rows..., t.p; lower = -1, upper = 1)
function _parameter(model, t, name, rows)
    lower, upper = _support(t)
    # A length scale is in steps, and the default for a positive number would
    # keep it well below one.
    prior = name === :ℓ ? LogNormal(log(5), 0.5) :
        _default_prior(model, name)
    return Parameter(
        rows..., size(lower)...; lower = minimum(lower),
        upper = maximum(upper), prior
    )
end

# The standard draws `z` of the model, with a row for each of `S` groups that
# run one by one.
function _draws(model, n, S)
    if nnoise(model) == 0
        _no_draws(model, n) === nothing && throw(
            ArgumentError(
                "this model has no noise of its own, so it needs an input " *
                    "and cannot be a term of a formula"
            )
        )
        return (;)
    end
    size = _draw_size(model, n)
    S == 0 && return (; z = Parameter(size...))
    length(size) == 1 || first(size) == 1 || throw(
        ArgumentError(
            "this model takes $(first(size)) draws at each step, and cannot " *
                "have a series for each group"
        )
    )
    return (; z = Parameter(S, last(size)))
end

ComposableFormulas.parameters(s::SeriesTerm) = s.parameters
# Not the timing of changepoints, whose prior a user can choose. Nobody chooses
# the prior of the draws of a series.
ComposableFormulas.model_priors(s::SeriesTerm) =
    filter(k -> k !== :delay && _model_prior(s.model, k), keys(s.parameters))
ComposableFormulas.labels(s::SeriesTerm) = s.group === nothing ?
    NamedTuple{(s.column,)}((s.steps,)) :
    NamedTuple{(s.column, s.group)}((s.steps, s.levels))

# == the steps ==

# Every step from the first to the last.
function _steps(x, column)
    hasmethod(-, Tuple{eltype(x), eltype(x)}) || throw(
        ArgumentError(
            "`$column` has to hold numbers or dates, as it is the time of a " *
                "series, and it holds $(eltype(x)) values"
        )
    )
    u = sort(unique(x))
    gap = length(u) > 1 ? minimum(diff(u)) : oneunit(first(u) - first(u))
    for v in u
        _step(v, first(u), gap) === nothing && throw(
            ArgumentError(
                "`$column` is not evenly spaced: its smallest gap is $gap, " *
                    "and $v is not a whole number of those from $(first(u))"
            )
        )
    end
    return range(first(u); step = gap, length = _step(last(u), first(u), gap))
end

# The step that `v` is, or `nothing` when it falls between two.
function _step(v, start, gap)
    distance = (v - start) / gap
    step = round(Int, distance)
    return abs(distance - step) < 1.0e-6 ? step + 1 : nothing
end

function ComposableFormulas.at_rows(s::SeriesTerm, data)
    n = length(s.steps)
    start, gap = first(s.steps), step(s.steps)
    times = data[s.column]
    at = map(eachindex(times)) do i
        j = _step(times[i], start, gap)
        j !== nothing && 1 <= j <= n || throw(
            ArgumentError(
                "`$(s.column)` is $(times[i]) in row $i, which is not one of " *
                    "its steps, from $start to $(last(s.steps))"
            )
        )
        _group(s, data, i) + (j - 1) * length(s.levels)
    end
    space = parameter_space(s.model)
    partial = filter(k -> space[k] isa _PartialAutocorrelations, keys(space))
    return SeriesNumbers{s.apart, s.own}(
        s.model, space[partial], length(s.levels), n, s.seen, at
    )
end
_group(s, data, i) = s.group === nothing ? 1 :
    _level(s.levels, data[s.group][i], s.group, i)
function _level(levels, v, group, i)
    l = findfirst(isequal(v), levels)
    l === nothing && throw(
        ArgumentError(
            "`$group` is `$v` in row $i, which is not one of its known values"
        )
    )
    return l
end

# == the values ==

function ComposableFormulas.row_effects(s::SeriesNumbers, θ)
    return _centred(_path(s, θ), s.seen)[s.at]
end

_path(s::SeriesNumbers{false}, θ) = _simulate(s, θ, get(θ, :z, s.n))
function _path(s::SeriesNumbers{true, Own}, θ) where {Own}
    own(i) = map(x -> _of_group(x, i), θ[Own])
    # Reactant has no `map` whose results are arrays.
    paths = [
        _simulate(s, merge(θ, own(i)), _group_draws(s, θ, i))
            for i in 1:(s.groups)
    ]
    return permutedims(reduce(hcat, paths))
end
_of_group(x::AbstractVector, i) = x[i]
_of_group(x::AbstractMatrix, i) = x[i, :]
_group_draws(s, θ, i) = haskey(θ, :z) ?
    reshape(θ.z[i, :], _draw_size(s.model, s.n)) : s.n
function _simulate(s, θ, z)
    return simulate(
        s.model, Base.structdiff(_coefficients(s, θ), (; z = nothing)), z
    )
end

# Partial autocorrelations become the coefficients of the model.
function _coefficients(
        s::SeriesNumbers{<:Any, <:Any, <:Any, K}, θ
    ) where {K}
    names = fieldnames(K)
    return merge(
        θ, map((t, r) -> t.sign .* _durbin_levinson(r), s.space, θ[names])
    )
end

# Each series is taken around its own average, so that the intercept is the
# average level. Steps to come would move the past, so they do not count.
_centred(x::AbstractVector, seen) = x .- sum(x[seen]) / length(seen)
_centred(x::AbstractMatrix, seen) =
    x .- sum(x[:, seen]; dims = 2) ./ length(seen)

end

@doc raw"""
    ComposableTimeSeriesComposableFormulasExt

Lets a formula from ComposableFormulas.jl take a model as a term, as in
`trend(week)` for one series or `(trend(week) | place)` for one in each place.
"""
module ComposableTimeSeriesComposableFormulasExt

using ComposableFormulas: ComposableFormulas, Parameter
using ComposableTimeSeries: ComposableTimeSeries, AbstractBlock, Observed,
    Sum, nnoise, parameter_space, replicate, simulate, _draw_size, _no_draws,
    _PartialAutocorrelations, _support, _vector_state
using Distributions: LogNormal
using TransformVariables: dimension, transform

# How a model reads a table: the column with the steps, all the steps, those
# from the first to the last with data, and the groups with a series each.
struct SeriesTerm{B, P}
    model::B
    # Whether the groups run one by one, for a model that `replicate` refuses.
    apart::Bool
    parameters::P
    column::Symbol
    steps::AbstractRange
    seen::UnitRange{Int}
    group::Union{Nothing, Symbol}
    levels::Vector
end

# What the values need for the rows of a table. `space` has the transformation
# of each parameter that is a partial autocorrelation, and `at` the place of
# each row in the path.
struct SeriesNumbers{Apart, B, K <: NamedTuple}
    model::B
    space::K
    n::Int
    seen::UnitRange{Int}
    at::Vector{Int}
end
SeriesNumbers{Apart}(model, space, rest...) where {Apart} =
    SeriesNumbers{Apart, typeof(model), typeof(space)}(model, space, rest...)

function ComposableFormulas.read_term(
        model::AbstractBlock, columns, data, known, group = nothing
    )
    length(columns) == 1 && only(columns) isa Symbol || throw(
        ArgumentError(
            "a time series term takes one column, that of the time, as in " *
                "`trend(week)`"
        )
    )
    model isa Sum && throw(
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
    apart = group !== nothing && _vector_state(model)
    several = group === nothing || apart ? model :
        replicate(model, length(levels))
    draws = _draws(several, length(steps), apart ? length(levels) : 0)
    # A parameter with no values, such as `θ` of an `ARIMA(1, 1, 0)`, is left
    # out.
    space = parameter_space(several)
    used = filter(k -> dimension(space[k]) > 0, keys(space))
    parameters = merge(
        NamedTuple{used}(map(k -> _parameter(space[k], k), used)), draws
    )
    return SeriesTerm(
        several, apart, parameters, column, steps, seen, group, levels
    )
end

_parameter(t::_PartialAutocorrelations, name) =
    Parameter(t.p; lower = -1, upper = 1)
function _parameter(t, name)
    lower, upper = _support(t)
    # A length scale is in steps, and the default for a positive number would
    # keep it well below one.
    prior = name === :ℓ ? LogNormal(log(5), 0.5) : nothing
    return Parameter(
        size(lower)...; lower = minimum(lower), upper = maximum(upper), prior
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
    return (; z = Parameter(S, n))
end

ComposableFormulas.parameters(s::SeriesTerm) = s.parameters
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
    return SeriesNumbers{s.apart}(s.model, space[partial], n, s.seen, at)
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
    return _centred(_path(s, _coefficients(s, θ)), s.seen)[s.at]
end

# Partial autocorrelations become the coefficients of the model.
function _coefficients(s::SeriesNumbers{<:Any, <:Any, K}, θ) where {K}
    names = fieldnames(K)
    return merge(
        θ, map((t, r) -> transform(t, atanh.(r)), s.space, θ[names])
    )
end

_path(s::SeriesNumbers{false}, θ) = _simulate(s, θ, get(θ, :z, s.n))
function _path(s::SeriesNumbers{true}, θ)
    size = _draw_size(s.model, s.n)
    paths = map(axes(θ.z, 1)) do i
        _simulate(s, θ, reshape(θ.z[i, :], size))
    end
    return permutedims(reduce(hcat, paths))
end
_simulate(s, θ, z) = simulate(s.model, Base.structdiff(θ, (; z = nothing)), z)

# Each series is taken around its own average, so that the intercept is the
# average level. Steps to come would move the past, so they do not count.
_centred(x::AbstractVector, seen) = x .- sum(x[seen]) / length(seen)
_centred(x::AbstractMatrix, seen) =
    x .- sum(x[:, seen]; dims = 2) ./ length(seen)

end

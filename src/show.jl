# A model prints as the call that builds it, on one line.

Base.show(io::IO, model::Union{AbstractBlock, Observed}) =
    print(io, _text(model))

# A call, without the keyword arguments that are `nothing`.
function _call(name, args...; kwargs...)
    given = ("$k = $v" for (k, v) in kwargs if v !== nothing)
    between = isempty(args) || isempty(given) ? "" : "; "
    return string(name, "(", join(args, ", "), between, join(given, ", "), ")")
end
# A function without a name, as the user writes it, prints as dots.
function _function_text(f)
    text = string(f)
    return startswith(text, '#') ? "…" : text
end
# The value of an option when it differs from its default.
_changed(x, default) = x == default ? nothing : x

_text(b::AbstractBlock) = _fields_text(b)
_fields_text(b; options...) = _call(
    nameof(typeof(b)), ntuple(i -> getfield(b, i), nfields(b))...; options...
)
_text(b::Union{AR{N, S}, SeasonalAR{N, S}}) where {N, S} = _fields_text(
    b; noise = _changed(N, true), stationary = _changed(S, false)
)
_text(b::Union{MA{N, I}, SeasonalMA{N, I}}) where {N, I} = _fields_text(
    b; noise = _changed(N, true), invertible = _changed(I, false)
)
_text(b::_VectorBlock{N}) where {N} =
    _fields_text(b; noise = _changed(N, true))
_text(b::Differencing) =
    _call("Differencing", b.d; period = _changed(b.period, 1))
_text(b::LocalTrend{D}) where {D} =
    _fields_text(b; damped = _changed(D, false))
_text(b::ETS{T, S}) where {T, S} =
    _call("ETS", ":A", ":$T", ":$S"; period = _changed(b.period, 0))
function _text(b::TrigSeasonal)
    s, js = isinteger(b.s) ? Int(b.s) : b.s, b.harmonics
    all_of_them = isinteger(s) && js == 1:(Int(s) ÷ 2)
    range = js == first(js):last(js) ? (first(js):last(js)) : js
    return _call(
        "TrigSeasonal", s; harmonics = all_of_them ? nothing : range
    )
end
_text(b::INGARCH{L}) where {L} =
    _fields_text(b; loglinear = _changed(L, false))
_text(c::Covariates) =
    _call("Covariates", c.k; max_lag = _changed(c.max_lag, 0))
_text(b::_HSGP) = _call(
    "HSGP", _function_text(b.density); b.m, b.n,
    period = _shown_period(b.basis), ahead = _changed(b.ahead, 0)
)
_shown_period(basis) = nothing
_shown_period(basis::_Basis) = _shown_period(basis.grid)
_shown_period((; period)::_Harmonics) = isinteger(period) ? Int(period) : period
function _text(b::Spline)
    k = _knots(b)
    return _call(
        "Spline", k.n; _gaps(k)..., degree = _changed(k.degree, 3)
    )
end
_gaps(k::_Knots) = k.every > 0 ? (; k.every) : (; knots = _given(k))
_text(b::Changepoints) = _call(
    "Changepoints", b.n; every = _changed(b.every, 14),
    min_distance = _changed(b.min_distance, min(7, b.every)),
    tolerance = _changed(b.tolerance, 0.05),
    sharpness = _changed(b.sharpness, 25)
)
_text(c::Custom) = string(
    "custom(", nnoise(c) > 0 ? "" : "no noise, ", "parameters ",
    join(keys(c.parameter_space), ", "), ", nhistory ", c.nhistory, ")"
)

_text(c::Chain) = _chain_text(c.blocks)
# A link prints around the blocks before it, as it was written.
function _chain_text(blocks::Tuple)
    i = findlast(b -> b isa Link, blocks)
    i === nothing && return _join_text(map(_text, blocks))
    inner, f = _chain_text(blocks[1:(i - 1)]), blocks[i].f
    linked = _call("link", inner, _function_text(f))
    return _join_text((linked, map(_text, blocks[(i + 1):end])...))
end
_join_text(texts) = length(texts) == 1 ? only(texts) : _call("chain", texts...)
_text(s::Sum) =
    _call("add", ("$k = $(_text(b))" for (k, b) in pairs(s.blocks))...)
_text(c::Correlated) = c.correlation === nothing ?
    _call("correlate", _text(c.block)) :
    _call("correlate", _function_text(c.correlation), _text(c.block))
_text(r::Replicate) = _call("replicate", _text(r.block), r.n)
_text(r::Regression) = _call("regress", _text(r.block), _text(r.covariates))
_text(l::Loaded) = _call("loadings", _text(l.block), l.k, l.m)
_text(o::Observed) = _call("observe", _text(o.block), _function_text(o.obs))
_text(o::Observed{<:Chain, typeof(_volatility_observation)}) =
    _call("StochasticVolatility", first(o.block.blocks).p)

# Distributions.jl lists every field in the longer form.
Base.show(io::IO, ::MIME"text/plain", d::BoundModel) = show(io, d)
function Base.show(io::IO, d::BoundModel)
    print(io, d.model)
    isempty(d.θ) || print(io, " with ", _values_text(d.θ))
    return d.n === nothing ? nothing : print(io, ", ", _count(d.n, "step"))
end
_values_text(θ) = join(("$k = $(_value_text(v))" for (k, v) in pairs(θ)), ", ")
_value_text(θ::NamedTuple) = "(" * _values_text(θ) * ")"
_value_text(x::Real) = repr(x; context = :compact => true)
# A long array is described, not written out.
_value_text(x::AbstractArray) =
    length(x) > 8 ? summary(x) : repr(x; context = :compact => true)

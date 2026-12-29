# == chain ==

struct Chain{B <: Tuple} <: AbstractBlock
    blocks::B
end

@doc raw"""
    chain(blocks...)

The blocks in series: each block's output is the next block's input.

Only the first block may have noise, so the chain is again a block whose
noise enters at the start.
Its parameters are those of its blocks, merged into one named tuple; two
blocks with a parameter of the same name raise an error.
Its history is a tuple with one history per block, each as for that block.
A block that starts from no past values, such as a link, can be left out, and
the history of a single block that does can be given alone.

The first block can be a sum from [`add`](@ref), as for a function of two
curves, and its parameters keep the names of its blocks.
Such a chain can be simulated, and observations of it scored with
[`observe`](@ref), but a series from it has no density.

# Arguments
- `blocks`: the blocks, first to last.

# Examples

```jldoctest
using ComposableTimeSeries: chain, MA, AR, Differencing, parameter_space
keys(parameter_space(chain(MA(1), AR(1; noise = false), Differencing(1))))

# output

(:θ, :σ, :φ)
```
"""
function chain(blocks::AbstractBlock...)
    isempty(blocks) && throw(ArgumentError("a chain needs at least one block"))
    any(b -> nnoise(b) > 0, Base.tail(blocks)) && throw(
        ArgumentError("only the first block in a chain may have noise")
    )
    any(b -> _inner_sum(b) !== nothing, Base.tail(blocks)) && throw(
        ArgumentError("only the first block of a chain can be a sum of blocks")
    )
    any(_takes_covariates, Base.tail(blocks)) && throw(
        ArgumentError(
            "only the first block of a chain takes the input, so put the " *
                "regression first or around the chain: " *
                "regress(chain(...), covariates)"
        )
    )
    all(_runs_operators, Base.tail(blocks)) || throw(
        ArgumentError(
            "a feedback block, loadings and an HSGP can only be the first " *
                "block in a chain"
        )
    )
    return _settle(Chain(_join_blocks(blocks...)))
end

# The blocks of a chain, as it stores them.
_join_blocks(blocks...) = blocks

@doc raw"""
    blocks(model)

The blocks of `model` in the order they run, as a tuple.

A [`chain`](@ref), such as [`ARIMA`](@ref), gives the blocks it was built
from, with those of a chain inside it in their place.
A [`replicate`](@ref) model gives the blocks that each series runs.
Any other model is a single block, including a sum or a regression.

[`parameter_space`](@ref) and [`nhistory`](@ref) of each block give its
parameters and the number of values it starts from, and the history of a chain
of single blocks is a tuple in the same order.

# Arguments
- `model`: the model.

# Examples

```jldoctest
using ComposableTimeSeries: ARIMA, blocks, nhistory, parameter_space
bs = blocks(ARIMA(2, 1, 1))
map(b -> (keys(parameter_space(b)), nhistory(b)), bs)

# output

(((:θ, :σ), 1), ((:φ,), 2), ((), 1))
```
"""
blocks(model::AbstractBlock) = (model,)
blocks(c::Chain) = _join(map(blocks, c.blocks)...)
_join() = ()
# The prior that a model gives its parameter `k`, or `nothing`. It comes from
# the block, as blocks share names: `HSGP`, `ETS` and `Covariates` have a `β`.
_default_prior(model, k) =
    something(map(b -> _own_prior(b, k), blocks(model))..., Some(nothing))
_own_prior(block, k) = nothing
# Whether the prior of the parameter `k` of a path is part of the model: that of
# the draws of its noise, `z`, and any that a block gives.
_model_prior(model, k) = k === :z || _default_prior(model, k) !== nothing
_join(first, rest...) = (first..., _join(rest...)...)

# Whether a block reads covariates from its input, directly or through the
# block it wraps; such a block must be the one that receives the input.
_takes_covariates(block) = false
_takes_covariates(c::Chain) = _takes_covariates(first(c.blocks))

# Whether a block runs as its operators alone, as the blocks after the first
# in a chain do.
_runs_operators(block) = true
_runs_operators(c::Chain) = all(_runs_operators, c.blocks)

# Whether a block's input is the observed series.
_feeds_back(block) = false
_feeds_back(c::Chain) = _feeds_back(first(c.blocks))

function _merge(nts::Tuple, what = "blocks in a chain")
    merged = merge(nts...)
    length(merged) == sum(length, nts) || throw(
        ArgumentError("$what share a parameter name")
    )
    return merged
end

parameter_space(c::Chain) = _merge(map(parameter_space, c.blocks))
nhistory(c::Chain) = map(nhistory, c.blocks)
nnoise(c::Chain) = nnoise(first(c.blocks))
noise_scale(c::Chain, θ) = noise_scale(first(c.blocks), θ)

function build(c::Chain, θ)
    ops = map(b -> _chain_operators(b, θ), c.blocks)
    return (
        forward = map(o -> o.forward, ops), inverse = map(o -> o.inverse, ops),
    )
end

# The first block runs through its own `_simulate` and `_innovations`, so
# any block can lead a chain; the blocks after it have no noise and run
# their operators on the previous output.
_histories(c::Chain, ::Nothing) = map(_ -> nothing, c.blocks)
function _histories(c::Chain, history::Tuple)
    length(history) == length(c.blocks) || throw(
        DimensionMismatch("a chain needs one history per block")
    )
    return history
end
_histories(::Chain, history) = throw(
    ArgumentError("the history of a chain is a tuple with one per block")
)

_history(c::Chain, x, ::Nothing) = map(b -> _history(b, x, nothing), c.blocks)
function _history(c::Chain, x, history::Tuple)
    return map((b, h) -> _history(b, x, h), c.blocks, _histories(c, history))
end

function _first_operators(c::Chain, ops)
    forward, inverse = first(ops.forward), first(ops.inverse)
    return first(c.blocks) isa Sum ? forward : (; forward, inverse)
end
_chain_operators(block, θ) = build(block, θ)

function _simulate(c::Chain, θ, ε, input, history, operators)
    hs = _histories(c, history)
    y = _simulate(
        first(c.blocks), θ, ε, input, first(hs), _first_operators(c, operators)
    )
    rest = Base.tail(c.blocks)
    h = map((b, hk) -> _history(b, y, hk), rest, Base.tail(hs))
    return _forward(Base.tail(operators.forward), y, h)
end

# The state of a chain has one history per block.
function _resume(c::Chain, θ, ε, input, history, operators)
    hs = _histories(c, history)
    y, h1 = _resume(
        first(c.blocks), θ, ε, input, first(hs), _first_operators(c, operators)
    )
    rest = Base.tail(c.blocks)
    h = map((b, hk) -> _history(b, y, hk), rest, Base.tail(hs))
    z, hr = _forward_resume(Base.tail(operators.forward), y, h)
    return z, (h1, hr...)
end

function _innovations(c::Chain, θ, y, input, history, operators)
    _check_inverse(c)
    hs = _histories(c, history)
    rest = Base.tail(c.blocks)
    h = map((b, hk) -> _history(b, y, hk), rest, Base.tail(hs))
    x, lj = _inverse(Base.tail(operators.inverse), y, h)
    e, lj1 = _innovations(
        first(c.blocks), θ, x, input, first(hs), _first_operators(c, operators)
    )
    return e, lj + lj1
end

# Checked first, as the blocks after the sum can have an inverse of their own to
# ask for.
function _check_inverse(c::Chain)
    _inner_sum(c) === nothing || throw(
        ArgumentError(
            "a chain that starts with a sum of blocks has no inverse, so a " *
                "series from it cannot be scored or forecast from: score " *
                "observations of it with `observe`. If no block after the " *
                "sum is a link, `add` a chain for each block in place of a " *
                "chain of the sum, and bind a filter"
        )
    )
    return nothing
end

# == add ==

struct Sum{B <: NamedTuple} <: AbstractBlock
    blocks::B
end

@doc raw"""
    add(; blocks...)

The sum of named blocks, each run on the same input with its own noise.

Its parameters, draws and history are named tuples with one entry per
block, keyed by the block names.
The draws are `nothing` when no block takes any, as for two [`HSGP`](@ref)s.
A sum has no inverse, so [`innovations`](@ref) raises an error for it and its
likelihood needs a filter.

# Keyword Arguments
- `blocks`: the blocks, each under its own name.

# Examples

```jldoctest
using ComposableTimeSeries: add, RandomWalk, AR, simulate
m = add(level = RandomWalk(), cycle = AR(1))
θ = (level = (; σ = 1.0), cycle = (φ = [0.5], σ = 1.0))
simulate(m, θ, (level = [1.0, 0.0], cycle = [1.0, 0.0]))

# output

2-element Vector{Float64}:
 2.0
 1.5
```
"""
function add(; blocks...)
    isempty(blocks) && throw(ArgumentError("a sum needs at least one block"))
    any(_takes_covariates, values(blocks)) && throw(
        ArgumentError(
            "a sum shares its input, so put a regression around the sum: " *
                "regress(add(...), covariates)"
        )
    )
    return _settle(Sum(NamedTuple(blocks)))
end

parameter_space(s::Sum) = map(b -> as(parameter_space(b)), s.blocks)
nhistory(s::Sum) = map(nhistory, s.blocks)
nnoise(s::Sum) = sum(nnoise, s.blocks)
function build(s::Sum, θ)
    _check_keys(θ, keys(s.blocks), "the parameter values")
    return map(build, s.blocks, θ[keys(s.blocks)])
end

# A chain stores the operators of all the blocks of a sum as one.
_chain_operators(s::Sum, θ) = (forward = build(s, θ), inverse = nothing)

# Checks only, so the selections below stay type stable.
function _check_keys(nt, K, what)
    for k in K
        haskey(nt, k) || throw(ArgumentError("no entry `$k` in $what"))
    end
    return nothing
end

# The draws of each block. Blocks that take none share `nothing`, or the number
# of steps ahead.
_split_draws(s::Sum, ε::Union{Nothing, Integer}) = map(_ -> ε, s.blocks)
function _split_draws(s::Sum, ε)
    _check_keys(ε, keys(s.blocks), "the draws")
    return ε[keys(s.blocks)]
end

function _simulate(s::Sum, θ, ε, input, history, operators)
    K = keys(s.blocks)
    es = _split_draws(s, ε)
    hs = history === nothing ? map(_ -> nothing, s.blocks) : history[K]
    ys = map(
        (b, t, e, h, o) -> _simulate(b, t, e, input, h, o),
        s.blocks, θ[K], es, hs, operators
    )
    return +(values(ys)...)
end

# The state of a sum has one history per block, under the block's key.
function _resume(s::Sum, θ, ε, input, history, operators)
    K = keys(s.blocks)
    es = _split_draws(s, ε)
    hs = history === nothing ? map(_ -> nothing, s.blocks) : history[K]
    rs = map(
        (b, t, e, h, o) -> _resume(b, t, e, input, h, o),
        s.blocks, θ[K], es, hs, operators
    )
    return +(map(first, values(rs))...), map(last, rs)
end

function _innovations(::Sum, θ, y, input, history, operators)
    return _needs_kalman("a sum of blocks")
end

# == replicate ==

struct Replicate{B <: AbstractBlock} <: AbstractBlock
    block::B
    n::Int
end
blocks(r::Replicate) = blocks(r.block)

@doc raw"""
    replicate(block, n)

`n` series of `block` with the same parameters, run as the rows of one call.

Draws, inputs, outputs and history are matrices with one row per series, and so
are the weights of an [`HSGP`](@ref).
The noise scale `σ` can be a vector with a value for each series.
A block with a vector state, such as [`LocalTrend`](@ref), already uses the
rows of its draws, so it cannot be replicated.

# Arguments
- `block`: the block each series follows.
- `n`: the number of series.

# Examples

```jldoctest
using ComposableTimeSeries: replicate, AR, simulate
simulate(replicate(AR(1), 2), (φ = [0.5], σ = 1.0), [1.0 0.0; 2.0 0.0])

# output

2×2 Matrix{Float64}:
 1.0  0.5
 2.0  1.0
```
"""
function replicate(block::AbstractBlock, n::Integer)
    n >= 1 || throw(ArgumentError("replicate needs at least one series"))
    block isa Replicate && throw(ArgumentError("replicate takes one series"))
    _inner_sum(block) === nothing || throw(
        ArgumentError(
            "replicate cannot hold a sum of blocks, which has no inverse"
        )
    )
    _vector_state(block) && throw(
        ArgumentError(
            "replicate cannot hold a block with a vector state, whose " *
                "draws already use the rows"
        )
    )
    return Replicate(_replicated(block, Int(n)), Int(n))
end

# The block that runs `n` series at once.
_replicated(block, n) = block
function _replicated(c::Chain, n)
    return Chain((_replicated(first(c.blocks), n), Base.tail(c.blocks)...))
end

# Whether a block's draws and history have one row per state, so that
# their rows cannot also index series.
_vector_state(block) = false
_vector_state(c::Chain) = _vector_state(first(c.blocks))

parameter_space(r::Replicate) = parameter_space(r.block)
nhistory(r::Replicate) = nhistory(r.block)
nnoise(r::Replicate) = nnoise(r.block)
noise_scale(r::Replicate, θ) = noise_scale(r.block, θ)
build(r::Replicate, θ) = build(r.block, θ)
_takes_covariates(r::Replicate) = _takes_covariates(r.block)
_runs_operators(r::Replicate) = _runs_operators(r.block)

_rows(r::Replicate, ::Nothing) = nothing
# A number of steps stands in for the draws and the history of an HSGP.
_rows(r::Replicate, h::Integer) = h
function _rows(r::Replicate, x)
    x isa AbstractMatrix && size(x, 1) == r.n || throw(
        DimensionMismatch("$(r.n) series need a matrix with $(r.n) rows")
    )
    return x
end
_check_rows(r::Replicate, ::Nothing) = nothing
_check_rows(r::Replicate, h::Integer) = h
function _check_rows(r::Replicate, history::Tuple)
    foreach(h -> _check_rows(r, h), history)
    return history
end
function _check_rows(r::Replicate, history)
    size(history, 1) == r.n || throw(
        DimensionMismatch("the history needs one row for each of $(r.n) series")
    )
    return history
end

# The replicated block runs as itself on the rows; a covariate input is
# shared by the series, so only the draws and outputs are checked here.
_check_history(r::Replicate, history) = _check_rows(r, history)

function _simulate(r::Replicate, θ, ε, input, history, operators)
    ε === nothing && _rows(r, input)
    return _simulate(
        r.block, θ, _rows(r, ε), input, _check_history(r, history), operators
    )
end
function _resume(r::Replicate, θ, ε, input, history, operators)
    ε === nothing && _rows(r, input)
    return _resume(
        r.block, θ, _rows(r, ε), input, _check_history(r, history), operators
    )
end
function _innovations(r::Replicate, θ, y, input, history, operators)
    return _innovations(
        r.block, θ, _rows(r, y), input, _check_history(r, history), operators
    )
end

# == link ==

struct Link{F, G} <: AbstractBlock
    f::F
    finv::G
end

struct _Map{F}
    f::F
end
_run(m::_Map, x, history) = (t -> _apply(m.f, t)).(x)
_run(m::_Map{<:NoInverse}, x, history) = throw(
    ArgumentError(
        "the function `$(m.f.f)` of a link has no inverse, which the " *
            "density of a series needs: give one with " *
            "`InverseFunctions.setinverse(f, finv)`"
    )
)
# Outside the domain of the inverse of a link the output is `NaN` and the log
# Jacobian `-Inf`.
_apply(f, x) =
    _either(_in_domain(f, x), () -> f(x), () -> oftype(float(x), NaN))
_in_domain(f, x) = true
_in_domain(::Union{typeof(log), typeof(log2), typeof(log10)}, x) = x > 0
_in_domain(::typeof(log1p), x) = x > -1
_in_domain(::typeof(logit), x) = (0 < x) & (x < 1)
# A function of each step has no history to carry on from. ReverseDiff cannot
# join an empty one to the series.
_forward_resume(m::_Map, x, history) = (_run(m, x, history), history)

# The log Jacobian of the elementwise map at `x`.
_logjac(m::_Map, x) = sum(t -> _elementwise_logjac(m.f, t), x)
function _elementwise_logjac(f, x)
    return _either(
        _in_domain(f, x), () -> _ladj(with_logabsdet_jacobian(f, x)),
        () -> oftype(float(x), -Inf)
    )
end
_ladj((_, l)::Tuple) = l
# What ChangesOfVariables gives for a function it does not know.
_ladj(::NoLogAbsDetJacobian{F}) where {F} = throw(
    ArgumentError(
        "`$F` has no log Jacobian, which the density of a series with a link " *
            "needs: add a method of " *
            "`ChangesOfVariables.with_logabsdet_jacobian` for it"
    )
)

@doc raw"""
    link(block, f)

The output of `block` passed through `f` at each step.

Any function will do for a path that is simulated, or that observations are
scored against, as with [`observe`](@ref).
The density of the series itself needs the inverse of `f` from
`InverseFunctions.inverse`, and the log Jacobian of that inverse from
`ChangesOfVariables.with_logabsdet_jacobian`.
`exp` and `log` have both.
Give the inverse of another function with
`InverseFunctions.setinverse(f, finv)`, and its log Jacobian with a method for
`finv`.
A series with a value that `f` cannot give, such as zero for `exp`, has a log
density of `-Inf`.

# Arguments
- `block`: the block.
- `f`: the function applied to each output.

# Examples

```jldoctest
using ComposableTimeSeries: link, RandomWalk, simulate
simulate(link(RandomWalk(), exp), (; σ = 1.0), [0.0, 1.0])

# output

2-element Vector{Float64}:
 1.0
 2.718281828459045
```
"""
link(block::AbstractBlock, f) = chain(block, Link(f, inverse(f)))

parameter_space(::Link) = (;)
nhistory(::Link) = 0
build(l::Link, θ) = (forward = _Map(l.f), inverse = _Map(l.finv))

# == observe ==

struct Observed{B <: AbstractBlock, O, P <: NamedTuple}
    block::B
    obs::O
    parameter_space::P
end

@doc raw"""
    observe(block, obs; parameter_space = (;))

Observations of the output of `block`.

`obs(μ, θ)` gives the distribution of the observation at a step whose
output is `μ`: a Distributions.jl distribution or any object with
`DensityInterface.logdensityof` and `Distributions.quantile` methods.
The observed model's parameters are those of `block` merged with
`parameter_space`, the observation model's own transformations.

Simulate with `simulate(observed, θ, ε, u)`, where `u` are uniform draws
passed through the observation quantile.
`observed(θ; latent = ε)` is the distribution of the observations given
the output from the latent draws `ε`, for `logpdf` and `rand`.
Both also take the keyword arguments of [`simulate`](@ref).

A feedback block, such as [`INGARCH`](@ref) or [`GARCH`](@ref), takes the
observations as its input, so its output follows them and it takes no
latent draws.
`observed(θ)` scores the observations at the output they give, and
`simulate(observed, θ, nothing, u)` draws each observation in turn,
feeding it into the next output.
[The GPU page](@ref extension-gpuarrays-core) scores such a model on a
device, where `obs` can read every number in `θ`, and the vectors named in
`parameter_space`, as tuples.

# Arguments
- `block`: the block whose output is observed.
- `obs`: a function from an output and the parameters to a distribution.

# Keyword Arguments
- `parameter_space`: a named tuple of TransformVariables transformations for
  the observation model.

# Examples

```jldoctest
using ComposableTimeSeries: observe, link, RandomWalk, simulate
using Distributions: Poisson
m = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
simulate(m, (; σ = 1.0), [0.0, 1.0], [0.5, 0.5])

# output

2-element Vector{Int64}:
 1
 3
```
"""
function observe(block::AbstractBlock, obs; parameter_space::NamedTuple = (;))
    block isa Chain && _feeds_back(block) && throw(
        ArgumentError(
            "observe the feedback block itself, and apply the function of " *
                "its output inside the observation model"
        )
    )
    return _settle(Observed(block, obs, parameter_space))
end

_default_prior(o::Observed, k) = _default_prior(o.block, k)
function parameter_space(o::Observed)
    return _merge(
        (ComposableTimeSeries.parameter_space(o.block), o.parameter_space),
        "the observed block and the observation model"
    )
end

@inline function simulate(
        o::Observed, θ, ε, u; input = nothing, history = nothing,
        operators = nothing
    )
    _check_parameters(o, θ, ε)
    ops = operators === nothing ? build(o.block, θ) : operators
    return _simulate_observed(
        o.block, o, θ, _plain(ε, "draws"), _plain(u, "uniform draws"),
        _plain(input, "input"), _attach_history(o, history), ops
    )
end

function _simulate_observed(block, o, θ, ε, u, input, history, operators)
    μ = _simulate(block, θ, ε, input, history, operators)
    _check_steps(μ, u, "uniform draws")
    return _observation_quantiles(o.obs, θ, μ, u, _own_names(o))
end
_observation_quantiles(obs, θ, μ, u, names) =
    map((m, v) -> quantile(obs(m, θ), v), μ, u)

# The output that the observations are scored at: from the latent draws,
# or, for a feedback block, from the observations themselves. A block
# without noise needs no latent draws.
function _observed_mean(block, θ, y, latent, input, history, operators)
    latent === nothing && nnoise(block) > 0 &&
        throw(ArgumentError("bind the latent draws, observed(θ; latent)"))
    return _simulate(block, θ, latent, input, history, operators)
end

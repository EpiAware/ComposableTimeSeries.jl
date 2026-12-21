# == chain ==

struct Chain{B <: Tuple, N} <: AbstractBlock
    blocks::B
    noise::N
end

@doc raw"""
    chain(blocks...)

The blocks in series: each block's output is the next block's input.

Only the first block may have noise, so the chain is again a block whose
noise enters at the start.
Its parameters are those of its blocks, merged into one named tuple; two
blocks with a parameter of the same name raise an error.
Its history is a tuple with one history per block, each as for that block.
The chain keeps the default noise model of its first block, if it has one.

# Arguments
- `blocks`: the blocks, first to last.

# Examples

```jldoctest
using ComposableTimeSeries: chain, MA, AR, Difference, parameters
keys(parameters(chain(MA(1), AR(1; noise = false), Difference(1))))

# output

(:θ, :σ, :φ)
```
"""
function chain(blocks::AbstractBlock...)
    isempty(blocks) && throw(ArgumentError("a chain needs at least one block"))
    any(b -> nnoise(b) > 0, Base.tail(blocks)) && throw(
        ArgumentError("only the first block in a chain may have noise")
    )
    return Chain(blocks, _default_noise(first(blocks)))
end

_default_noise(block) = nothing
_default_noise(c::Chain) = c.noise

_noise_model(c::Chain) = _noise_model(c, c.noise)
_noise_model(c::Chain, ::Nothing) = invoke(_noise_model, Tuple{Any}, c)
_noise_model(::Chain, noise) = noise

function _merge(nts::Tuple)
    merged = merge(nts...)
    length(merged) == sum(length, nts) || throw(
        ArgumentError("blocks in a chain share a parameter name")
    )
    return merged
end

parameters(c::Chain) = _merge(map(parameters, c.blocks))
nstate(c::Chain) = map(nstate, c.blocks)
nnoise(c::Chain) = nnoise(first(c.blocks))
noise_scale(c::Chain, θ) = noise_scale(first(c.blocks), θ)

function build(c::Chain, θ)
    ops = map(b -> build(b, θ), c.blocks)
    return (
        forward = map(o -> o.forward, ops), inverse = map(o -> o.inverse, ops),
    )
end

_history(c::Chain, x, ::Nothing) = map(b -> _history(b, x, nothing), c.blocks)
function _history(c::Chain, x, history::Tuple)
    length(history) == length(c.blocks) || throw(
        ArgumentError("a chain needs one history per block")
    )
    return map((b, h) -> _history(b, x, h), c.blocks, history)
end

# == link ==

struct Link{F, G} <: AbstractBlock
    f::F
    finv::G
end

struct _Map{F}
    f::F
end
_run(m::_Map, x, history) = m.f.(x)

@doc raw"""
    link(block, f)

The output of `block` passed through `f` at each step.

The inverse applies `InverseFunctions.inverse(f)`, so `f` needs one, as
`exp` and `log` have.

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

parameters(::Link) = (;)
nstate(::Link) = 0
build(l::Link, θ) = (forward = _Map(l.f), inverse = _Map(l.finv))

# == observe ==

struct Observed{B <: AbstractBlock, O, P <: NamedTuple}
    block::B
    obs::O
    parameters::P
end

@doc raw"""
    observe(block, obs; parameters = (;))

Observations of the output of `block`.

`obs(μ, θ)` gives the distribution of the observation at a step whose
output is `μ`: a Distributions.jl distribution or any object with
`Distributions.logpdf` and `Distributions.quantile` methods.
The observed model's parameters are those of `block` merged with
`parameters`, the observation model's own transformations.

Simulate with `simulate(observed, θ, ε, u)`, where `u` are uniform draws
passed through the observation quantile, and score with
`loglik(observed, θ, y, ε)`, the log density of `y` given the output from
draws `ε`.
Both take the keyword arguments of [`simulate`](@ref).

# Arguments
- `block`: the block whose output is observed.
- `obs`: a function from an output and the parameters to a distribution.

# Keyword Arguments
- `parameters`: a named tuple of TransformVariables transformations for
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
function observe(block::AbstractBlock, obs; parameters::NamedTuple = (;))
    return Observed(block, obs, parameters)
end

function parameters(o::Observed)
    return _merge((ComposableTimeSeries.parameters(o.block), o.parameters))
end

@inline function simulate(
        o::Observed, θ, ε, u; input = nothing, history = nothing,
        operators = build(o.block, θ)
    )
    μ = _simulate(o.block, θ, ε, input, history, operators)
    return map((m, v) -> quantile(o.obs(m, θ), v), μ, u)
end

@inline function loglik(
        o::Observed, θ, y, ε; input = nothing, history = nothing,
        operators = build(o.block, θ)
    )
    μ = _simulate(o.block, θ, ε, input, history, operators)
    ℓ = zero(logpdf(o.obs(first(μ), θ), first(y)))
    for t in eachindex(y, μ)
        ℓ += logpdf(o.obs(μ[t], θ), y[t])
    end
    return ℓ
end

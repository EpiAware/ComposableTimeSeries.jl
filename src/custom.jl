struct Custom{N, F, G, P <: NamedTuple} <: AbstractBlock
    forward::F
    inverse::G
    parameters::P
    nstate::Int
end

@doc raw"""
    custom(forward; parameters, nstate, inverse = nothing, noise = true)

A block from a user's own ComposableRecurrences operators.

`forward(θ)` returns the operator from the input to the output, and
`inverse(θ)`, if given, the operator back.
Each is a `Recurrence` or a `Convolution`, so a user-written modifier or
step joins a model this way, and the block then composes and
differentiates like a built-in one.
Without an inverse, [`innovations`](@ref) and [`loglik`](@ref) raise an
error.

A block can also implement the interface of [`AbstractBlock`](@ref)
directly: [`parameters`](@ref), [`nstate`](@ref), [`nnoise`](@ref),
[`build`](@ref) and, with noise, [`noise_scale`](@ref).

# Arguments
- `forward`: a function from the parameter values to the forward operator.

# Keyword Arguments
- `parameters`: a named tuple of TransformVariables transformations; with
  noise it includes `σ`, the scale of the noise.
- `nstate`: the number of past values the operators start from.
- `inverse`: a function from the parameter values to the inverse operator,
  or `nothing`.
- `noise`: whether the block adds `σ` times a standard draw to its input.

# Examples

```jldoctest
using ComposableTimeSeries: custom, simulate
using ComposableRecurrences: Recurrence
using TransformVariables: as, asℝ, asℝ₊
ar = custom(
    θ -> Recurrence(θ.φ); parameters = (φ = as(Vector, asℝ, 1), σ = asℝ₊),
    nstate = 1
)
simulate(ar, (φ = [0.5], σ = 1.0), [1.0, 0.0])

# output

2-element Vector{Float64}:
 1.0
 0.5
```
"""
function custom(
        forward; parameters::NamedTuple, nstate::Integer, inverse = nothing,
        noise::Bool = true
    )
    noise && !haskey(parameters, :σ) && throw(
        ArgumentError("a block with noise needs a parameter `σ`")
    )
    return Custom{noise, typeof(forward), typeof(inverse), typeof(parameters)}(
        forward, inverse, parameters, _order(nstate)
    )
end

parameters(c::Custom) = c.parameters
nstate(c::Custom) = c.nstate
nnoise(::Custom{N}) where {N} = N ? 1 : 0
noise_scale(::Custom{true}, θ) = θ.σ
build(c::Custom, θ) = (forward = c.forward(θ), inverse = _build(c.inverse, θ))

_build(::Nothing, θ) = nothing
_build(f, θ) = f(θ)

_inverse(::Nothing, y, history) = throw(
    ArgumentError("this block has no inverse operator")
)

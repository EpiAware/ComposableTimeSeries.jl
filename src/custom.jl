struct Custom{N, F, G, P <: NamedTuple} <: AbstractBlock
    forward::F
    inverse::G
    parameter_space::P
    nhistory::Int
end

@doc raw"""
    custom(forward; parameter_space, nhistory, inverse = nothing, noise = true)

A block from a user's own ComposableRecurrences operators.

`forward(θ)` returns the operator from the input to the output, and
`inverse(θ)`, if given, the operator back.
Each is a `Recurrence` or a `Convolution`, so a user-written operator
joins a model this way.
The inverse must undo the forward operator from the same history.
Without an inverse, [`innovations`](@ref) and `logpdf` raise an error.
To add a block as a new type instead, implement the
[`AbstractBlock`](@ref) interface.

# Arguments
- `forward`: a function from the parameter values to the forward operator.

# Keyword Arguments
- `parameter_space`: a named tuple of TransformVariables transformations; with
  noise it includes `σ`, the scale of the noise.
- `nhistory`: the number of past values the operators start from.
- `inverse`: a function from the parameter values to the inverse operator,
  or `nothing`.
- `noise`: whether the block adds `σ` times a standard draw to its input.

# Examples

```jldoctest
using ComposableTimeSeries: custom, simulate
using ComposableRecurrences: Recurrence
using TransformVariables: as, asℝ, asℝ₊
ar = custom(
    θ -> Recurrence(θ.φ); parameter_space = (φ = as(Vector, asℝ, 1), σ = asℝ₊),
    nhistory = 1
)
simulate(ar, (φ = [0.5], σ = 1.0), [1.0, 0.0])

# output

2-element Vector{Float64}:
 1.0
 0.5
```
"""
function custom(
        forward; parameter_space::NamedTuple, nhistory::Integer,
        inverse = nothing, noise::Bool = true
    )
    noise && !haskey(parameter_space, :σ) && throw(
        ArgumentError("a block with noise needs a parameter `σ`")
    )
    return Custom{
        noise, typeof(forward), typeof(inverse), typeof(parameter_space),
    }(
        forward, inverse, parameter_space, _order(nhistory)
    )
end

parameter_space(c::Custom) = c.parameter_space
nhistory(c::Custom) = c.nhistory
nnoise(::Custom{N}) where {N} = N ? 1 : 0
noise_scale(::Custom{true}, θ) = θ.σ
function build(c::Custom, θ)
    return (
        forward = _check_operator(c, c.forward(θ), "forward"),
        inverse = _build(c, c.inverse, θ),
    )
end

_build(c, ::Nothing, θ) = nothing
_build(c, f, θ) = _check_operator(c, f(θ), "inverse")

function _check_operator(c::Custom, op, which)
    op isa Union{Recurrence, Convolution} || throw(
        ArgumentError(
            "the $which function of a custom block must return a Recurrence " *
                "or a Convolution, got a $(typeof(op))"
        )
    )
    n = _lags(op)
    n === nothing || n == c.nhistory || throw(
        ArgumentError(
            "the $which operator reads $n lags but the block has nhistory = " *
                "$(c.nhistory)"
        )
    )
    return op
end

# The number of lags an operator with a vector kernel reads; other kernel
# forms are not checked.
_lags(op::Recurrence{<:AbstractVector}) = length(op.kernel)
_lags(op::Convolution{<:AbstractVector}) = length(op.kernel) - 1
_lags(op) = nothing

function Base.show(io::IO, c::Custom)
    noise = nnoise(c) > 0 ? "with" : "without"
    return print(
        io, "custom block $noise noise, parameters ",
        join(keys(c.parameter_space), ", "), ", nhistory ", c.nhistory
    )
end

_inverse(::Nothing, y, history) = throw(
    ArgumentError("this block has no inverse operator")
)

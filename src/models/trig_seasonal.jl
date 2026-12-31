@doc raw"""
    TrigSeasonal(s; harmonics = 1:(s ÷ 2))

A trigonometric seasonal of period `s`: one stochastic rotation for each
harmonic ``j`` at frequency ``\lambda_j = 2 \pi j / s``, and output the sum of
the first state of each.
The noise of a harmonic lets its size and timing change, and with a scale of
zero it repeats exactly.

A few harmonics describe a smooth pattern over a long period with few states,
such as `harmonics = 1:3` for a year of daily values.
Each has two states, or one for the harmonic `s / 2`.
The period can be any number of at least 2, such as 365.25, and one that is not
whole needs `harmonics`.

The draws are a matrix with a row per state and the history a matrix with one
column.

Parameters: `σ` positive.
The scale can be a vector with a value for each harmonic, in the order of
`harmonics`.

# Arguments
- `s`: the seasonal period.

# Keyword Arguments
- `harmonics`: the harmonics to include, each from 1 to `s / 2`.

# Examples

```jldoctest
using ComposableTimeSeries: TrigSeasonal, simulate
y = simulate(TrigSeasonal(4), (; σ = 1.0), [1.0 0.0 0.0 0.0; zeros(2, 4)])
round.(y; digits = 12) .+ 0.0

# output

4-element Vector{Float64}:
  1.0
  0.0
 -1.0
  0.0
```

Two harmonics of a year of days, with a scale each:

```jldoctest
using ComposableTimeSeries: TrigSeasonal, simulate
year = TrigSeasonal(365.25; harmonics = 1:2)
size(simulate(year, (; σ = [0.1, 0.02]), randn(4, 730)))

# output

(730,)
```
"""
struct TrigSeasonal <: _StateBlock
    s::Float64
    harmonics::Vector{Int}
    function TrigSeasonal(s::Real; harmonics = _all_harmonics(s))
        s >= 2 || throw(ArgumentError("a seasonal period must be at least 2"))
        isempty(harmonics) &&
            throw(ArgumentError("a seasonal needs at least one harmonic"))
        all(j -> isinteger(j) && 1 <= j <= s / 2, harmonics) || throw(
            ArgumentError(
                "the harmonics of a period of $s are whole numbers from 1 to " *
                    "$(floor(Int, s / 2)), got $harmonics"
            )
        )
        allunique(harmonics) ||
            throw(ArgumentError("a harmonic is given twice in $harmonics"))
        return new(s, collect(Int, harmonics))
    end
end
function _all_harmonics(s)
    isinteger(s) || throw(
        ArgumentError(
            "a period that is not whole needs its harmonics, as in " *
                "`TrigSeasonal($s; harmonics = 1:3)`"
        )
    )
    return 1:(Int(s) ÷ 2)
end

parameter_space(::TrigSeasonal) = (; σ = asℝ₊)
noise_scale(b::TrigSeasonal, θ) = _harmonic_scales(b, θ.σ)
_harmonic_scales(b, σ::Number) = fill(σ, _nstates(b))
function _harmonic_scales(b, σ)
    _check_length(σ, length(b.harmonics), "σ")
    return σ[nondifferentiable(_harmonic_of_state)(b.s, b.harmonics)]
end
# One state for the harmonic at half the period, whose rotation is a change of
# sign, and two for any other.
_states_of(s, j) = 2j == s ? 1 : 2
_harmonic_of_state(s, harmonics) = reduce(
    vcat, (fill(i, _states_of(s, j)) for (i, j) in enumerate(harmonics))
)
_nstates(b::TrigSeasonal) = sum(j -> _states_of(b.s, j), b.harmonics)

function _transition(b::TrigSeasonal, θ)
    return nondifferentiable(_rotations)(b.s, b.harmonics) .* one(eltype(θ.σ))
end
const _ROTATIONS = _Kept{Tuple{Float64, Vector{Int}}, Matrix{Float64}}()
_rotations(s, harmonics) = _keep(_ROTATIONS, (s, harmonics)) do
    blocks = map(harmonics) do j
        λ = 2π * j / s
        2j == s ? fill(cos(λ), 1, 1) : [cos(λ) sin(λ); -sin(λ) cos(λ)]
    end
    return _blockdiag(blocks...)
end
function _observation(b::TrigSeasonal)
    return reduce(
        vcat, (_states_of(b.s, j) == 1 ? [1] : [1, 0] for j in b.harmonics)
    )
end

@doc raw"""
    Changepoints(
        n; every = 14, min_distance = min(7, every), tolerance = 0.05,
        sharpness = 25
    )

A series over `n` steps that holds a value until it changes, with a change in
each window of `every` steps and the step of each change estimated.

It follows the block that makes the values in a [`chain`](@ref), so that block
takes a draw for each value and not for each step.
`chain(RandomWalk(), Changepoints(84))` is a random walk that moves once in each
window.
`chain(WhiteNoise(), Differencing(1), Changepoints(84))` takes a vector for `σ`,
with a scale for each value, so some changes can be large and others close to
nothing.

It is for a series that jumps.
A fit finds each jump but spreads it over some steps, so the steps around a jump
are less certain than their intervals say.
For a smooth series, where a sampler may not converge, use a [`Spline`](@ref),
an [`HSGP`](@ref) or a [`RandomWalk`](@ref).

The last window ends at the last step, and the steps before the first window
have the first value.
So there are `(n - 1) ÷ every` windows, and one value more than windows.

The parameter `delay` has a row for each step of a window and a column for each
window.
It holds positive weights for the change to happen at each step, and only their
sizes relative to each other matter, as each column is divided by its sum.
Weight on several steps gives a gradual change over them, which is what makes
the step of a change something a gradient can move.
Give each column a `Dirichlet(α)` prior.
A small `α` gives sudden changes.

It has no noise and no inverse, so a model with one has no likelihood of its
own.
Score observations of it with [`observe`](@ref).

# Arguments
- `n`: the number of steps, more than `every`.

# Keyword Arguments
- `every`: the length of a window, in steps.
- `min_distance`: the fewest steps between two changes, no more than `every`.
  A change is delayed until this long after the one in the window before.
- `tolerance`: when two values differ by less than about this, their change is
  as good as none, so it is not delayed.
  The change after it still waits for it.
- `sharpness`: how closely the smooth version of this rule follows it.

The method is the soft changepoint model of EpiSewer by Adrian Lison and
colleagues, used under its MIT licence.

# Examples

```jldoctest
using ComposableTimeSeries: Changepoints, RandomWalk, chain, simulate
model = chain(RandomWalk(), Changepoints(8; every = 3, min_distance = 1))
delay = [0.0 0.5; 1.0 0.5; 0.0 0.0]
simulate(model, (; σ = 1.0, delay), [1.0, 1.0, 2.0])

# output

8-element Vector{Float64}:
 1.0
 1.0
 1.0
 2.0
 2.0
 3.0
 4.0
 4.0
```
"""
struct Changepoints{T <: Real, S <: Real} <: AbstractBlock
    n::Int
    every::Int
    min_distance::Int
    tolerance::T
    sharpness::S
end
function Changepoints(
        n::Integer; every::Integer = 14,
        min_distance::Integer = min(7, every), tolerance::Real = 0.05,
        sharpness::Real = 25
    )
    every >= 1 || throw(ArgumentError("`every` is at least one step"))
    n > every || throw(
        ArgumentError("changepoints need more than one window of $every steps")
    )
    1 <= min_distance <= every || throw(
        ArgumentError("`min_distance` is from 1 step to `every`, here $every")
    )
    tolerance > 0 || throw(ArgumentError("the tolerance has to be positive"))
    sharpness > 0 || throw(ArgumentError("the sharpness has to be positive"))
    return Changepoints(
        Int(n), Int(every), Int(min_distance), tolerance, sharpness
    )
end

_windows(b::Changepoints) = (b.n - 1) ÷ b.every
parameter_space(b::Changepoints) =
    (; delay = as(Array, asℝ₊, b.every, _windows(b)))
nhistory(::Changepoints) = 0
function build(b::Changepoints, θ)
    size(θ.delay) == (b.every, _windows(b)) || throw(
        DimensionMismatch(
            "`delay` has a row for each of the $(b.every) steps of a window " *
                "and a column for each of the $(_windows(b)) windows, got " *
                "size $(size(θ.delay))"
        )
    )
    return (forward = _Switch(b, θ.delay), inverse = nothing)
end

# The series from its values.
struct _Switch{B <: Changepoints, D}
    block::B
    delay::D
end
Adapt.adapt_structure(to, s::_Switch) = _Switch(s.block, adapt(to, s.delay))

_run(s::_Switch, x::AbstractVector, history) =
    vec(_run(s, reshape(x, 1, :), history))
function _run(s::_Switch, x::AbstractMatrix, history)
    windows = _windows(s.block)
    size(x, 2) == windows + 1 || throw(
        DimensionMismatch(
            "these changepoints join $(windows + 1) values, so the blocks " *
                "before them need $(windows + 1) draws for each series, got " *
                "$(size(x, 2))"
        )
    )
    T = float(promote_type(eltype(x), eltype(s.delay)))
    y = similar(x, T, size(x, 1), s.block.n)
    return _hold!(y, s.block, x, s.delay)
end

# In loops, which compile and run several times faster in a gradient than the
# broadcasts that other arrays need.
function _hold!(y::Array, b, x::Array, delay::Array)
    (; n, every, min_distance, tolerance, sharpness) = b
    windows = _windows(b)
    lead = n - every * windows
    # How much of the value before is left at each step of a window. The window
    # before is read ahead of where the next one is written.
    left = similar(y, every)
    for r in axes(x, 1)
        for t in 1:lead
            y[r, t] = x[r, 1]
        end
        for w in 1:windows
            from, to = x[r, w], x[r, w + 1]
            differ = _differ(from, to, tolerance)
            total = sum(view(delay, :, w))
            gone = zero(total)
            for i in 1:every
                gone += delay[i, w]
                stays = 1 - gone / total
                if w > 1 && i < min_distance
                    before = left[every - min_distance + i]
                    stays = _softmax(stays, differ * before, sharpness)
                end
                left[i] = stays
                y[r, lead + (w - 1) * every + i] =
                    from * stays + to * (1 - stays)
            end
        end
    end
    return y
end
function _hold!(y, b, x, delay)
    (; n, every, min_distance, tolerance, sharpness) = b
    windows, rows, T = _windows(b), size(x, 1), eltype(y)
    lead = n - every * windows
    y[:, 1:lead] .= view(x, :, 1:1)
    near = 1:(min_distance - 1)
    # The share of its change that each window, a row, has made by each step.
    gone = Recurrence([1])(; add = permutedims(delay)) ./
        vec(sum(delay; dims = 1))
    left = similar(x, T, rows, every)
    for w in 1:windows
        from, to = view(x, :, w:w), view(x, :, (w + 1):(w + 1))
        next = similar(x, T, rows, every)
        next .= 1 .- view(gone, w:w, :)
        if w > 1 && min_distance > 1
            last_window = view(left, :, (every - min_distance) .+ near)
            next[:, near] .= _softmax.(
                view(next, :, near),
                _differ.(from, to, tolerance) .* last_window, sharpness
            )
        end
        y[:, (lead + (w - 1) * every) .+ (1:every)] .=
            from .* next .+ to .* (1 .- next)
        left = next
    end
    return y
end

# The larger of two, as a mean weighted towards it.
_softmax(a, b, sharpness) = b + (a - b) * _switch(sharpness * (a - b))
# Near 1 when two values differ, and 0 when they are within the tolerance, with
# the steepness of 4 that EpiSewer has.
_differ(a, b, tolerance) = _switch(4 * (abs2((a - b) / tolerance) - 1))
# A logistic curve, written so that nothing overflows, which gives `NaN` under
# Enzyme, and nothing branches, which a compiled ReverseDiff tape replays wrong.
_switch(x) = (1 + tanh(x / 2)) / 2

_forward_resume(::_Switch, x, history) = throw(
    ArgumentError(
        "changepoints cover a fixed number of steps and cannot be forecast: " *
            "build them for the steps to come as well"
    )
)
function _input_steps(b::Changepoints, n)
    n == b.n || throw(
        ArgumentError("these changepoints cover $(b.n) steps, and not $n")
    )
    return _windows(b) + 1
end

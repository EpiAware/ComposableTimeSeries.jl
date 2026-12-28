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
Its prior is [`changepoint_timing`](@ref), which a formula, `to_wren` and
`to_turing` use unless they are given another.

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

@doc raw"""
    changepoint_timing(changepoints; concentration = 1)

The prior for the `delay` of a [`Changepoints`](@ref), a `Dirichlet`
distribution for each window.

A change is as likely to pass its half way point at one step of its window as at
any other, where equal weights would put that near the middle.
After the first window the prior allows for the delay that `min_distance` adds,
so it favours the early steps.
When `min_distance` is `every`, a change is never earlier in its window than the
one before, so later windows tend to change late, and the prior is that for a
`min_distance` of one step less.

A formula, `to_wren` and `to_turing` use this prior unless they are given
another for `delay`.
In a model of your own, build it once outside the model and pass it in.

# Arguments
- `changepoints`: the block, on its own.

# Keyword Arguments
- `concentration`: the mean of the `Dirichlet` parameters.
  A small one gives sudden changes and can be hard to sample.
  A large one splits each change between the first and last steps of its window,
  as only that leaves every step the same chance.

The method is that of EpiSewer by Adrian Lison and colleagues, used under its
MIT licence.

# Examples

```jldoctest
using ComposableTimeSeries: Changepoints, changepoint_timing
using Distributions: mean
prior = changepoint_timing(Changepoints(11; every = 5, min_distance = 3))
round.(mean(prior); digits = 2)

# output

5×2 Matrix{Float64}:
 0.33  0.41
 0.12  0.09
 0.1   0.05
 0.12  0.12
 0.33  0.33
```

For more sudden changes in a part of a larger model:

```julia
steps = Changepoints(84)
delay = changepoint_timing(steps; concentration = 0.2)
part = to_wren(
    chain(RandomWalk(), steps); length = 84,
    priors = (; σ = Exponential(0.2), delay)
)
```
"""
function changepoint_timing(b::Changepoints; concentration::Real = 1)
    concentration > 0 || throw(
        ArgumentError("the concentration has to be positive")
    )
    total = float(concentration * b.every)
    # With a gap of a whole window every change would have to come at the first
    # step, which leaves the other steps no weight.
    gap = min(b.min_distance, b.every - 1)
    first_window = _timing(total, b.every, 1)
    later = _timing(total, b.every, gap)
    return product_distribution(
        first_window, ntuple(_ -> later, _windows(b) - 1)...
    )
end
# The weights of a `Dirichlet`. Enzyme refuses its density when a constant
# `Vector` holds them.
struct _Weights{N, T <: Real} <: AbstractVector{T}
    values::NTuple{N, T}
end
Base.size(::_Weights{N}) where {N} = (N,)
Base.@propagate_inbounds Base.getindex(w::_Weights, i::Int) = w.values[i]
# After `changepoint_dirichlet_prior` in EpiSewer, copyright (c) 2023 EpiSewer
# authors, under the MIT licence.
#
# The share of a change made by step `i` has a beta distribution, with the
# weight up to `i` against the rest. The weight found here puts that share over
# a half with chance `i / every`. Within `gap` steps, the change before also has
# to be half done `gap` steps earlier, with chance `(every - gap + i) / every`,
# so the share needs the ratio of the two.
function _timing(total, every, gap)
    up_to = map(1:(every - 1)) do i
        _weight_up_to(total, i / (i < gap ? every - gap + i : every))
    end
    weights = diff([zero(total); up_to; total])
    return Dirichlet(_Weights(Tuple(weights)))
end
# By bisection, as the chance rises with the weight.
function _weight_up_to(total, chance)
    low, high = zero(total), total
    for _ in 1:60
        middle = (low + high) / 2
        if ccdf(Beta(middle, total - middle), 1 // 2) < chance
            low = middle
        else
            high = middle
        end
    end
    return (low + high) / 2
end

# The prior that a model gives its parameter `k`, or `nothing`.
function _default_prior(model, k)
    k === :delay || return nothing
    i = findfirst(b -> b isa Changepoints, blocks(model))
    return i === nothing ? nothing : changepoint_timing(blocks(model)[i])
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

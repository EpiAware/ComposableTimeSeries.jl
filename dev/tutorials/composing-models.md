# Composing models

Verbs build models from blocks, and most return a block, so they nest. Each section shows what one verb does to a series. This page also uses ComposableRecurrences, Distributions, TransformVariables, AlgebraOfGraphics and CairoMakie.
Packages and plotting helpers

```julia
using ComposableTimeSeries: AR, Differencing, RandomWalk, WhiteNoise,
    LocalTrend, DummySeasonal, TrigSeasonal, ARIMA, SARIMA, ARIMAX, INGARCH,
    chain, add, replicate, link, observe, custom, simulate
using ComposableRecurrences: ComposableRecurrences, Recurrence
using Distributions: Poisson, TDist
using Random: Xoshiro
using AlgebraOfGraphics, CairoMakie
using TransformVariables: asℝ₊, as𝕀
```

`stacked` plots named series one above the other, and `together` on one axis.

```julia
function long(; series...)
    n = length(first(values(series)))
    labels = replace.(string.(keys(series)), "_" => " ")
    return (
        t = repeat(1:n, length(series)), y = reduce(vcat, values(series)),
        series = repeat(collect(labels); inner = n),
    )
end
stacked(; series...) = draw(
    data(long(; series...)) * visual(Lines) *
        mapping(
        :t => "Time", :y => "";
        row = :series => sorter(string.(keys(series)))
    );
    facet = (; linkyaxes = :none)
)
together(; series...) = draw(
    data(long(; series...)) * mapping(:t => "Time", :y; color = :series) *
        visual(Lines)
);
```

## `chain`

`chain` runs blocks in series: each block's output is the next block's input. Only the first block may have noise. Here an autoregression drives a cumulative sum.

```julia
ε = randn(Xoshiro(1), 100)
θ = (φ = [0.8], σ = 1.0)
stacked(
    noise = ε,
    autoregression = simulate(AR(1), θ, ε),
    summed = simulate(chain(AR(1), Differencing(1)), θ, ε)
)
```

![](gunyxal.png){width=600px height=450px}

`ARIMA` is a chain of `MA`, `AR` and `Differencing`. `SARIMA` adds seasonal blocks, which act at a lag of one period.

```julia
season = SARIMA((1, 0, 0), (1, 0, 0), 12)
θ_season = (σ = 1.0, φ = [0.3], Φ = [0.9])
together(
    AR = simulate(AR(1), (φ = [0.3], σ = 1.0), ε),
    SARIMA = simulate(season, θ_season, ε)
)
```

![](blluesq.png){width=600px height=450px}

### Smooth and weekly trends

`Spline` draws a smooth curve through a few coefficients, one more each week here, which the blocks before it make. There is a draw for each coefficient and not for each day. With `degree = 0` it holds a value for each week.

```julia
using ComposableTimeSeries: RandomWalk, Spline

smooth = chain(RandomWalk(), Spline(100; every = 7))
weekly = chain(RandomWalk(), Spline(100; every = 7, degree = 0))
together(
    smooth = simulate(smooth, (; σ = 1.0), ε[1:18]),
    weekly = simulate(weekly, (; σ = 1.0), ε[1:15])
)
```

![](ukqdzug.png){width=600px height=450px}

### Sudden changes

`Changepoints` holds a value until it changes, once in each window of 14 steps. It suits a series that jumps, and `Spline` a smooth one. Each column of `delay` weighs the steps at which the change of one window can happen, and has a `Dirichlet` prior. [`changepoint_timing`](/lib/public#ComposableTimeSeries.changepoint_timing) builds that prior, so that a change can come at any step with the same chance. A small `concentration` gives sudden changes, and the default of 1 spreads each change over its window. `WhiteNoise` with a scale for each value makes some changes large and others close to nothing.

```julia
using ComposableTimeSeries: Changepoints, changepoint_timing

steps = Changepoints(100)
jumps = chain(WhiteNoise(), Differencing(1), steps)
σ_jumps = [0.5, 0.05, 2.0, 0.05, 0.05, 1.5, 0.05, 1.0]
delays(concentration) =
    rand(Xoshiro(9), changepoint_timing(steps; concentration))
together(
    sudden = simulate(jumps, (σ = σ_jumps, delay = delays(0.02)), ε[1:8]),
    spread = simulate(jumps, (σ = σ_jumps, delay = delays(1)), ε[1:8])
)
```

![](wklqefb.png){width=600px height=450px}

A formula, `to_wren` and `to_turing` use this prior unless they are given another. In a model that you write yourself, pass it in as `timing` and write `delay ~ timing`.

### Noise

The noise is normal unless the model is given another distribution, here a t distribution with 2 degrees of freedom.

```julia
heavy = AR(1)(θ; length = 100, noise = θ -> θ.σ * TDist(2))
together(
    normal = rand(Xoshiro(2), AR(1)(θ; length = 100)),
    t = rand(Xoshiro(4), heavy)
)
```

![](xixxyvz.png){width=600px height=450px}

### Starting a series

`history` holds the values from before the first step, oldest first, and is zero by default. A chain takes a tuple with one history for each block that starts from past values, or the history alone when only one does.

```julia
slow = (φ = [0.95], σ = 0.3)
together(
    from_zero = simulate(AR(1), slow, ε),
    from_ten = simulate(AR(1), slow, ε; history = [10.0])
)
```

![](rydaqfy.png){width=600px height=450px}

### A series around another level

The models above are centred on zero. [`Mean`](/lib/public#ComposableTimeSeries.Mean) adds a level `μ`, and `mean = true` puts one in an `ARIMA`, `SARIMA` or `ARIMAX`. Before differencing it is the mean change at each step, so the series drifts.

```julia
using ComposableTimeSeries: Mean

with_level = (; slow..., μ = 5.0)
together(
    level = simulate(chain(AR(1), Mean()), with_level, ε),
    drift = simulate(
        ARIMA(1, 1, 0; mean = true), (φ = [0.5], σ = 0.3, μ = 0.2), ε
    )
)
```

![](jxuasyv.png){width=600px height=450px}

## `add`

`add` sums named blocks, each with its own noise. Its parameters and draws are named tuples keyed by the block names.

```julia
parts = (trend = LocalTrend(), season = DummySeasonal(12), noise = WhiteNoise())
θ_parts = (
    trend = (σ_level = 0.1, σ_slope = 0.02), season = (; σ = 0.2),
    noise = (; σ = 0.3),
)
draws = (
    trend = randn(Xoshiro(3), 2, 96), season = randn(Xoshiro(4), 96),
    noise = randn(Xoshiro(5), 96),
)
stacked(;
    map(simulate, parts, θ_parts, draws)...,
    sum = simulate(add(; parts...), θ_parts, draws)
)
```

![](paflihf.png){width=600px height=450px}

This sum is `BasicStructuralModel(12)`. A sum has no inverse, so the [Kalman filter](/extensions/generalised-filters#extension-generalised-filters) gives its likelihood.

### A long period

`DummySeasonal` has a state for almost every step of its period. `TrigSeasonal` can take a few harmonics instead, here three for a year of daily values, with a noise scale for each.

```julia
season = TrigSeasonal(365.25; harmonics = 1:3)
yearly = simulate(
    season, (; σ = [0.02, 0.01, 0.005]), randn(Xoshiro(7), 6, 1095);
    history = [1.0; 0.0; 0.4; 0.0; 0.2; 0.0;;]
)
together(; yearly)
```

![](ooqhlqz.png){width=600px height=450px}

The size and timing of the pattern change from year to year, faster with larger scales.

## `replicate`

`replicate` runs several series with shared parameters, one per row.

```julia
many = replicate(RandomWalk(), 20)
paths = simulate(many, (; σ = 1.0), randn(Xoshiro(6), 20, 100))
table = (t = repeat(1:100; inner = 20), y = vec(paths), id = repeat(1:20, 100))
draw(
    data(table) *
        mapping(:t => "Time", :y; group = :id => nonnumeric) *
        visual(Lines; alpha = 0.4)
)
```

![](rezwuio.png){width=600px height=450px}

## `regress`

`regress` adds the effect of covariates to a block, each with its own weights on recent lags. The model's input is the covariate matrix, one row per covariate. `ARIMAX` is regression on covariates with ARIMA errors, here with an event from step 40 to step 60.

```julia
event = [40 <= t <= 60 ? 1.0 : 0.0 for t in 1:100]
arimax = ARIMAX(1, 0, 0, 1)
θ_event = (σ = 0.5, φ = [0.6], β = [4.0;;])
together(
    without = simulate(arimax, θ_event, ε; input = zeros(1, 100)),
    with_event = simulate(arimax, θ_event, ε; input = permutedims(event))
)
```

![](tyetrtt.png){width=600px height=450px}

## `link`

`link` passes each output through a function, here `exp` for a positive series. The block can be a sum, as in `link(add(; trend, season), exp)`.

```julia
growth = RandomWalk()
stacked(
    walk = simulate(growth, (; σ = 0.1), ε),
    exp = simulate(link(growth, exp), (; σ = 0.1), ε)
)
```

![](dxtmciv.png){width=600px height=450px}

## `observe`

`observe` adds an observation model on top of a block. Here counts are Poisson around the linked walk, and uniform draws pick each count.

```julia
counts = observe(link(growth, exp), (μ, θ) -> Poisson(20μ))
u = rand(Xoshiro(7), 100)
together(
    mean = 20 .* simulate(link(growth, exp), (; σ = 0.1), ε),
    counts = simulate(counts, (; σ = 0.1), ε, u)
)
```

![](ymmuvrr.png){width=600px height=450px}

In an INGARCH model the mean follows the past counts, so it needs no latent draws.

```julia
ingarch = observe(INGARCH(1, 1), (λ, θ) -> Poisson(λ))
θ_ingarch = (ω = 1.0, α = [0.6], β = [0.3])
together(counts = simulate(ingarch, θ_ingarch, nothing, u))
```

![](ugvttse.png){width=600px height=450px}

## `custom`

`custom` wraps your own ComposableRecurrences operators as a block. A modifier changes each step of a recurrence, carrying a state that starts at `init`. This one caps the series softly at `±c`.

```julia
struct Cap{C}
    c::C
end
ComposableRecurrences.init(::Cap, θ, history) = last(history)
function ComposableRecurrences.step(::Cap, θ, v, s)
    y = θ.c * tanh(v / θ.c)
    return y, y
end

capped = custom(
    θ -> Recurrence([θ.φ]; modifiers = (Cap(θ.c),));
    parameter_space = (φ = as𝕀, σ = asℝ₊, c = asℝ₊), nhistory = 1
)
together(
    AR = simulate(AR(1), (φ = [0.95], σ = 1.0), ε),
    capped = simulate(capped, (φ = 0.95, σ = 1.0, c = 3.0), ε)
)
```

![](kkrqpqp.png){width=600px height=450px}

It has no inverse, so it has no likelihood; pass `inverse` to `custom` to add one.

## A latent process in a larger model

A model also serves as one part of a larger model, such as the growth of an epidemic behind reported cases. Here the log of the expected cases follows an ARIMA(1, 1, 0) model, and fewer cases are reported at weekends.

```julia
trend = simulate(ARIMA(1, 1, 0), (σ = 0.05, φ = [0.5]), ε)
weekday = [1.1, 1.1, 1.1, 1.1, 1.1, 0.8, 0.7]
expected = 50 .* exp.(trend) .* weekday[mod1.(1:100, 7)]
cases = rand.(Xoshiro(8), Poisson.(expected))
draw(
    data((; day = 1:100, cases, expected)) * (
        mapping(:day, :cases) * visual(Scatter) +
            mapping(:day, :expected) * visual(Lines)
    );
    axis = (xlabel = "Day", ylabel = "Cases")
)
```

![](ujlmeas.png){width=600px height=450px}

[InferenceAdapters](/extensions/inference-adapters#extension-inference-adapters) shows how to draw a series and its parameters inside a larger Wren or Turing model.

## Next steps

[Multivariate models](/tutorials/multivariate-models#multivariate-models) builds models for several series that affect each other. [Using other packages](/tutorials/using-other-packages#using-other-packages) lists the ways to filter and fit a model. The [API reference](/lib/public#public-api) lists every model and block, such as exponential smoothing.

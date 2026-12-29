# [Filter a series using GeneralisedFilters](@id extension-generalised-filters)

A model with more noise terms than series, such as a sum of blocks, gets its likelihood from a filter.
[GeneralisedFilters.jl](https://github.com/TuringLang/SSMProblems.jl) provides the Kalman filter and smoother.
This page also uses GeneralisedFilters, Distributions, AlgebraOfGraphics and CairoMakie.

Here a series is a random walk plus noise.
A filter starts from the stationary distribution of the state.
A random walk has none, so this one needs the covariance of its initial state, the level and the noise.

```@example gf
using ComposableTimeSeries: LocalLevelModel, simulate
using Distributions: logpdf
using GeneralisedFilters: GeneralisedFilters, KalmanFilter
using Random: Xoshiro

model = LocalLevelModel()
θ = (level = (; σ = 0.3), irregular = (; σ = 0.8))
draws = (level = randn(Xoshiro(2), 100), irregular = randn(Xoshiro(3), 100))
y = simulate(model, θ, draws)

d = model(θ; filter = KalmanFilter(), cov = [1.0 0.0; 0.0 0.0])
logpdf(d, y)
```

`GeneralisedFilters.filter` gives the state at each step from the series up to that step, here the level with a 90% interval.
`GeneralisedFilters.smooth` does the same from the whole series.

```@example gf
using AlgebraOfGraphics, CairoMakie

states = GeneralisedFilters.filter(d, y)
level = [s.μ[1] for s in states]
width = [1.64sqrt(s.Σ[1, 1]) for s in states]
table = (; t = 1:100, y, level, lower = level .- width, upper = level .+ width)
draw(
    data(table) * (
        mapping(:t, :lower, :upper) * visual(Band; alpha = 0.3) +
            mapping(:t, :level) * visual(Lines) +
            mapping(:t, :y) * visual(Scatter; markersize = 6)
    );
    axis = (xlabel = "Time", ylabel = "y")
)
```

## Missing days and noise that changes

A series may hold `missing` where nothing was observed.
The filter carries its state over such a step, and the step adds nothing to the log density.
The scale of the noise may be a vector with one value per step, for observations that are more certain on some days than on others.

Here the series has a gap, and its last ten steps have three times the noise.

```@example gf
σ = [t > 90 ? 2.4 : 0.8 for t in 1:100]
gappy = Vector{Union{Missing, Float64}}(
    simulate(model, (level = (; σ = 0.3), irregular = (; σ)), draws)
)
gappy[41:55] .= missing

changing = model(
    (level = (; σ = 0.3), irregular = (; σ));
    filter = KalmanFilter(), cov = [1.0 0.0; 0.0 0.0]
)
logpdf(changing, gappy)
```

The interval for the level widens over the gap and at the end.

```@example gf
states = GeneralisedFilters.smooth(changing, gappy)
level = [s.μ[1] for s in states]
width = [1.64sqrt(s.Σ[1, 1]) for s in states]
table = (; t = 1:100, level, lower = level .- width, upper = level .+ width)
seen = findall(!ismissing, gappy)
draw(
    data(table) * (
        mapping(:t, :lower, :upper) * visual(Band; alpha = 0.3) +
            mapping(:t, :level) * visual(Lines)
    ) + data((; t = seen, y = Float64.(gappy[seen]))) *
        mapping(:t, :y) * visual(Scatter; markersize = 6);
    axis = (xlabel = "Time", ylabel = "y")
)
```

A scale that is not finite is ignored on a step with nothing observed, so one worked out from the observations needs no special case there.
A [`forecast`](@ref ComposableTimeSeries.forecast) needs a scale for each step of the series and each step ahead.

[`linear_gaussian`](@ref ComposableTimeSeries.linear_gaussian) gives the GeneralisedFilters model itself, for its other algorithms.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTimeSeries, :ComposableTimeSeriesGeneralisedFiltersExt)]
```

# Filter a series using GeneralisedFilters

A model with more noise terms than series, such as a sum of blocks, gets its likelihood from a filter. [GeneralisedFilters.jl](https://github.com/TuringLang/SSMProblems.jl) provides the Kalman filter and smoother.

Here a series is a random walk plus noise. A filter starts from the stationary distribution of the state. A random walk has none, so this one needs the covariance of its initial state, the level and the noise.

```julia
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

```ansi
-133.5761541708994
```

`GeneralisedFilters.filter` gives the state at each step from the series up to that step, here the level with a 90% interval. `GeneralisedFilters.smooth` does the same from the whole series.

```julia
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

![](kgnzflq.png){width=600px height=450px}

[`linear_gaussian`](/lib/public#ComposableTimeSeries.linear_gaussian) gives the GeneralisedFilters model itself, for its other algorithms.

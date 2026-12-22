# Filter a series using GeneralisedFilters

A model with more noise terms than series, such as a sum of blocks, gets its likelihood from a filter. [GeneralisedFilters.jl](https://github.com/TuringLang/SSMProblems.jl) provides the Kalman filter and smoother.

Here a series is a random walk plus noise. The filter needs the mean and covariance of the initial state, the level and the noise.

```julia
using ComposableTimeSeries: LocalLevelModel, linear_gaussian, simulate
using Distributions: logpdf
using GeneralisedFilters: GeneralisedFilters, KalmanFilter
using Random: Xoshiro

model = LocalLevelModel()
θ = (level = (; σ = 0.3), irregular = (; σ = 0.8))
draws = (level = randn(Xoshiro(2), 100), irregular = randn(Xoshiro(3), 100))
y = simulate(model, θ, draws)

start = (mean = zeros(2), cov = [1.0 0.0; 0.0 0.0])
logpdf(model(θ; filter = KalmanFilter(), start...), y)
```

```ansi
-133.5761541708994
```

[`linear_gaussian`](/lib/public#ComposableTimeSeries.linear_gaussian) gives the GeneralisedFilters model, for its own filters and smoothers. Here it gives the level at each step from the series up to that step, with a 90% interval.

```julia
using AlgebraOfGraphics, CairoMakie

ssm = linear_gaussian(model, θ; start...)
states = map(1:100) do t
    state, _ = GeneralisedFilters.filter(
        ssm, KalmanFilter(), [[v] for v in y[1:t]]
    )
    state
end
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

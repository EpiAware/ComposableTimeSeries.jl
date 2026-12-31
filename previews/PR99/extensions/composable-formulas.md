# Series in a formula using ComposableFormulas

[ComposableFormulas.jl](https://github.com/EpiAware/ComposableFormulas.jl) turns a formula over a table into a number for each row. With it loaded, any model of one series can be a term of the formula. StatsModels gives `@formula`. This page also uses ComposableFormulas, StatsModels, Distributions, InferenceAdapters, Wren, ADTypes, ForwardDiff, AlgebraOfGraphics and CairoMakie.

Make the model first, then call it on the column that holds the time. Here weekly counts in two places follow a random walk each, around an average level that differs between the places. The weeks to forecast go in `levels`, so that each walk covers them too.

```julia
using ComposableFormulas: predictor
using ComposableTimeSeries: RandomWalk
using Distributions: Exponential, Poisson, logpdf
using InferenceAdapters: @uncertain, from_inference, to_wren
using StatsModels: @formula
using Wren: Wren
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff
using Random: Xoshiro

trend = RandomWalk()
rows(weeks) = [(; week, place) for week in weeks for place in ("north", "south")]
rate = predictor(
    @formula(log(cases) ~ 1 + place + (trend(week) | place)), rows(1:20);
    levels = rows(1:24)
)
rate = @uncertain rate begin
    trend_place.σ ~ Exponential(0.2)
end
```

The parameters of the term, `trend_place`, are those of the model and the standard draws `z`, with a row for each place.

```julia
truth = (
    intercept = 3.0, coef = [0.7],
    trend_place = (σ = 0.2, z = randn(Xoshiro(1), 2, 24)),
)
cases = rand.(Xoshiro(2), Poisson.(rate(truth)))
score(rate, cases) = sum(logpdf.(Poisson.(rate), cases))
chain = Wren.nuts(
    Xoshiro(3), to_wren(rate, cases; loglik = score), 300, 1;
    adtype = AutoForwardDiff(), progress = false
)
```

`predictor(rate, table)` gives the same prediction for other rows, here all 24 weeks. The bands hold 90% of the draws of the expected cases, and the points are the counts.

```julia
using AlgebraOfGraphics, CairoMakie
using Statistics: quantile

every = rows(1:24)
function forecast_plot(rate, chain, cases)
    draws = reduce(
        hcat, from_inference(predictor(rate, every), chain; each = true)
    )
    bands = (
        week = [row.week for row in every], place = [row.place for row in every],
        lower = [quantile(row, 0.05) for row in eachrow(draws)],
        upper = [quantile(row, 0.95) for row in eachrow(draws)],
    )
    counts = (
        week = [row.week for row in rows(1:20)],
        place = [row.place for row in rows(1:20)], cases,
    )
    return draw(
        (
            data(bands) * mapping(:week, :lower, :upper) *
                visual(Band; alpha = 0.3) +
                data(counts) * mapping(:week, :cases) * visual(Scatter)
        ) * mapping(; col = :place);
        axis = (xlabel = "Week", ylabel = "Cases")
    )
end
forecast_plot(rate, chain, cases)
```

![](tgfpoah.png){width=600px height=450px}

## Parameters that differ between groups

Counts can change much faster in the south than in the north. With `separate`, each place has a `σ` of its own.

```julia
own = predictor(
    @formula(log(cases) ~ 1 + place + (trend(week) | place)), rows(1:20);
    levels = rows(1:24), separate = (; trend_place = :σ)
)
own = @uncertain own begin
    trend_place.σ ~ Exponential(0.2)
end
truth = (
    intercept = 3.5, coef = [0.0],
    trend_place = (σ = [0.05, 0.4], z = randn(Xoshiro(1), 2, 24)),
)
cases = rand.(Xoshiro(2), Poisson.(own(truth)))
chain = Wren.nuts(
    Xoshiro(3), to_wren(own, cases; loglik = score), 300, 1;
    adtype = AutoForwardDiff(), progress = false
)
forecast_plot(own, chain, cases)
```

![](srzkgyr.png){width=600px height=450px}

The north hardly changes and its forecast stays narrow, while the south jumps and its forecast is wide.
- Any parameter of the model works in the same way, and several at once, as in `separate = (; trend_place = (:σ, :φ))`.

- With a formula, as in `separate = (; trend_place = (; σ = @formula(log(σ) ~ 1 + (1 | place))))`, the places inform each other. The page "Settings that differ between groups" in the ComposableFormulas documentation compares the two.

## What a term does
- `trend(week)` is one series, and `(trend(week) | place)` is one in each place, with the same parameters unless `separate` names them. The second needs a model with one draw at each step.

- Each series is taken around its own average over the steps with data, so the intercept is the average level.

- The steps run from the first time to the last, at the smallest gap between two of them, and a step can have no row. Times are numbers or dates.

- With `stationary = true` or `invertible = true` the coefficients of the formula are partial autocorrelations, which lie in (-1, 1).

- An [`HSGP`](/lib/public#ComposableTimeSeries.HSGP) covers a fixed number of steps: `n` for those with data, and `ahead` for those to forecast.

- Write a sum of blocks as a term for each block.

## Public API

The extension's docstrings render here.

ComposableTimeSeriesComposableFormulasExt.ComposableTimeSeriesComposableFormulasExt

```julia
ComposableTimeSeriesComposableFormulasExt
```

Lets a formula from ComposableFormulas.jl take a model as a term, as in `trend(week)` for one series or `(trend(week) | place)` for one in each place.

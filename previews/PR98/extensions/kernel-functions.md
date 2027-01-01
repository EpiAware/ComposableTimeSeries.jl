# Gaussian processes for counts using KernelFunctions

[`HSGP`](/lib/public#ComposableTimeSeries.HSGP) is a smooth latent path from a kernel of [KernelFunctions.jl](https://github.com/JuliaGaussianProcesses/KernelFunctions.jl). It suits counts and other noise that is not normal; for normal noise, [`StateSpaceGP`](/extensions/temporal-gps#extension-temporal-gps) is exact. This page also uses KernelFunctions, ComposableRecurrences, GeneralisedFilters, TemporalGPs, InferenceAdapters, Wren, Distributions, ADTypes, ForwardDiff, AlgebraOfGraphics and CairoMakie.

The length scale `ℓ`, in steps, sets how fast the path changes.

```julia
using ComposableTimeSeries: HSGP, link, observe, simulate
using KernelFunctions: Matern32Kernel
using Random: Xoshiro
using AlgebraOfGraphics, CairoMakie

gp = HSGP(Matern32Kernel(); m = 30, n = 100)
β = randn(Xoshiro(3), 30)
paths = [simulate(gp, (; ℓ, σ = 1.0, β), nothing) for ℓ in (8.0, 40.0)]
draw(
    data((
        t = repeat(1:100, 2), y = reduce(vcat, paths),
        ℓ = repeat(["8", "40"]; inner = 100),
    )) * mapping(:t => "Time", :y; color = :ℓ => "Length scale") *
        visual(Lines)
)
```

![](xwlfngt.png){width=600px height=450px}

`m` is the number of basis functions that make up the path, and short length scales need more of them. Give `shortest` in its place, the shortest length scale to allow for, and the published rule for the kernel sets the number: `HSGP(Matern32Kernel(); shortest = 8, n = 100)` has 32.

`PeriodicKernel()` gives a path that repeats itself after `period` steps, for a season. Added to another block, it leaves the trend to that one.

```julia
using ComposableTimeSeries: RandomWalk, add
using KernelFunctions: PeriodicKernel

season = HSGP(PeriodicKernel(); m = 9, n = 100, period = 28)
both = add(trend = RandomWalk(), season = season)
θ_both = (
    trend = (; σ = 0.1), season = (ℓ = 0.5, σ = 1.0, β = randn(Xoshiro(6), 9)),
)
path = simulate(both, θ_both, (trend = randn(Xoshiro(7), 100), season = nothing))
draw(
    data((t = 1:100, y = path)) * mapping(:t => "Time", :y) * visual(Lines)
)
```

![](pduvnqz.png){width=600px height=450px}

Its `ℓ` has no unit, and is half that of Stan's `gp_periodic_cov`: a value below about 0.3 lets the pattern change fast within a period, and one above 1 gives close to one wave.

The weights `β` are parameters with standard normal priors, so a sampler draws the path. [`replicate`](/lib/public#ComposableTimeSeries.replicate) runs several series, each with a row of weights. Here Wren fits Poisson counts, and the band is a 90% interval for their mean.

```julia
using Distributions: Exponential, InverseGamma, Normal, Poisson
using InferenceAdapters: to_wren, from_inference
using Wren: Wren
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff
using Statistics: quantile

rate = link(gp, exp)
counts = observe(rate, (μ, θ) -> Poisson(10μ))
truth = (; ℓ = 25.0, σ = 0.8, β)
k = rand(Xoshiro(4), counts(truth; length = 100))

priors = (ℓ = InverseGamma(5, 100), σ = Exponential(1), β = Normal())
prior_model = counts(truth; priors)
samples = Wren.nuts(
    Xoshiro(5), to_wren(prior_model, [k]), 300, 1;
    adtype = AutoForwardDiff(), progress = false
)
fits = from_inference(prior_model, samples; each = true)
means = 10 .* reduce(hcat, [simulate(rate, f.θ, nothing) for f in fits])
band = (
    t = 1:100, lower = quantile.(eachrow(means), 0.05),
    upper = quantile.(eachrow(means), 0.95),
)
draw(
    data(band) * mapping(:t, :lower, :upper) * visual(Band; alpha = 0.3) +
        data((t = 1:100, k = k)) * mapping(:t, :k) *
        visual(Scatter; markersize = 6);
    axis = (xlabel = "Time", ylabel = "Count")
)
```

![](brnlfxw.png){width=600px height=450px}

## A reproduction number that changes smoothly

With [`Differencing`](/lib/public#ComposableTimeSeries.Differencing) after it, an HSGP gives the daily change of a path rather than the path. Here the log reproduction number of two regions follows such a path. The sum over days is part of the basis, so it takes no more time than the HSGP alone.

```julia
using ComposableTimeSeries: Differencing, chain, replicate

daily_change = HSGP(Matern32Kernel(); m = 15, n = 60)
walks = replicate(chain(daily_change, Differencing(1)), 2)
```

A sampler works better with the mean of each path than with its first day, but it is the first day that has a prior. Each path is its mean plus `z`, which has mean zero, so the prior on the first day moves by `z[1]` to become the prior on the mean. This submodel works for any path, one series per row.

```julia
using LinearAlgebra: I
using Statistics: mean
using Wren: Dists, @observe, @track, @wren

@wren function from_mean(walk, μ, σ)
    z = walk .- mean(walk; dims = 2)
    average ~ Dists.MvNormalScale(μ .- z[:, 1], σ * I)
    return average .+ z
end
```

Infections follow from the reproduction number through a `Recurrence` over the generation interval, and the cases are Poisson counts.

```julia
using ComposableRecurrences: Recurrence

@wren function epidemic(cases, walks, generation)
    ℓ ~ InverseGamma(5, 60)
    σ ~ Exponential(0.05)
    η ~ Dists.MvNormalScale(zeros(30), I)
    walk = simulate(walks, (; ℓ, σ, β = reshape(η, 2, 15)), nothing)
    log_R = level ~ from_mean(walk, zeros(2), 0.5)
    @track R = exp.(log_R)
    history = fill(50.0, 2, length(generation))
    infections = Recurrence(generation)(R; history)
    # A long step of the sampler can overflow. The Poisson of Wren rejects it,
    # where that of Distributions raises an error.
    for i in eachindex(cases)
        @observe cases[i] ~ Dists.Poisson(infections[i])
    end
end

generation = [0.2, 0.4, 0.3, 0.1]
t = 1:60
true_R = exp.(0.25 .* [sin.(t ./ 10)'; cos.(t ./ 10)'])
infections = Recurrence(generation)(true_R; history = fill(50.0, 2, 4))
cases = rand.(Xoshiro(7), Poisson.(infections))

samples = Wren.nuts(
    Xoshiro(8), epidemic(cases, walks, generation), 300, 1;
    adtype = AutoForwardDiff(), progress = false
)
paths_R = stack(vec(samples[:R]))
days = (t = repeat(t; inner = 2), region = repeat(["A", "B"], 60))
band = (;
    days..., lower = vec(mapslices(x -> quantile(x, 0.05), paths_R; dims = 3)),
    upper = vec(mapslices(x -> quantile(x, 0.95), paths_R; dims = 3)),
)
draw(
    data(band) * mapping(:t => "Day", :lower, :upper; color = :region => "Region") *
        visual(Band; alpha = 0.3) +
        data((; days..., R = vec(true_R))) *
        mapping(:t => "Day", :R; color = :region => "Region") * visual(Lines);
    axis = (ylabel = "Reproduction number",)
)
```

![](ffixdxk.png){width=600px height=450px}

The lines are the values that gave the cases, and the bands hold 90% of the samples.

## Forecast

To forecast, build the model with room for the steps `ahead`. Here the HSGP and the exact [`StateSpaceGP`](/extensions/temporal-gps#extension-temporal-gps) continue the same series with normal noise and the same kernel. The bands hold 90% of the forecasts. For normal noise use the exact one; the HSGP forecasts counts and other noise in the same way.

```julia
using ComposableTimeSeries: StateSpaceGP, WhiteNoise, add, forecast
using GeneralisedFilters: KalmanFilter
using TemporalGPs: TemporalGPs

kernel = (σ = 1.0, ℓ = 15.0)
exact = StateSpaceGP(Matern32Kernel())
noisy = add(gp = exact, noise = WhiteNoise())
θ = (gp = kernel, noise = (; σ = 0.3))
draws = (gp = randn(Xoshiro(1), 2, 80), noise = randn(Xoshiro(2), 80))
y = simulate(noisy, θ, draws)

filtered = noisy(θ; filter = KalmanFilter())

approximate = observe(
    HSGP(Matern32Kernel(); m = 40, n = 80, ahead = 20),
    (μ, θ) -> Normal(μ, 0.3)
)
prior_model = approximate(
    (; kernel..., β = zeros(40)); priors = (; β = Normal())
)
samples = Wren.nuts(
    Xoshiro(6), to_wren(prior_model, [y]), 1000, 1;
    adtype = AutoForwardDiff(), progress = false
)
fits = from_inference(prior_model, samples; each = true)

function interval(models, name)
    paths = stack(
        forecast(Xoshiro(i), d, y, 20) for (i, d) in enumerate(models)
    )
    return (
        t = 81:100, lower = quantile.(eachrow(paths), 0.05),
        upper = quantile.(eachrow(paths), 0.95), model = fill(name, 20),
    )
end
bands = map(
    vcat, interval(fits, "HSGP"), interval(fill(filtered, 1000), "Exact")
)
draw(
    data(bands) * mapping(:t, :lower, :upper; color = :model) *
        visual(Band; alpha = 0.3) +
        data((t = 1:80, y = y)) * mapping(:t, :y) *
        visual(Scatter; markersize = 6);
    axis = (xlabel = "Time", ylabel = "y")
)
```

![](nhscdxc.png){width=600px height=450px}

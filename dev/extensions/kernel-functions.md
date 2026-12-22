# Gaussian processes for counts using KernelFunctions

[`HSGP`](/lib/public#ComposableTimeSeries.HSGP) is a smooth latent path from a kernel of [KernelFunctions.jl](https://github.com/JuliaGaussianProcesses/KernelFunctions.jl). It suits counts and other noise that is not normal; for normal noise, [`StateSpaceGP`](/extensions/temporal-gps#extension-temporal-gps) is exact.

Its length scale `ℓ`, in steps, sets how fast the path changes.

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

![](dgwtike.png){width=600px height=450px}

Its weights `β` are parameters with standard normal priors, so a sampler draws the path. [`replicate`](/lib/public#ComposableTimeSeries.replicate) runs several series, each with a row of weights. Here Wren fits Poisson counts, and the band is a 90% interval for their mean.

```julia
using Distributions: Exponential, InverseGamma, Normal, Poisson
using DistributionsInference: to_wren, from_inference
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
chain = Wren.nuts(
    Xoshiro(5), to_wren(prior_model, [k]), 300, 1;
    adtype = AutoForwardDiff(), progress = false
)
fits = from_inference(prior_model, chain; each = true)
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

![](wncpvhn.png){width=600px height=450px}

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
chain = Wren.nuts(
    Xoshiro(6), to_wren(prior_model, [y]), 1000, 1;
    adtype = AutoForwardDiff(), progress = false
)
fits = from_inference(prior_model, chain; each = true)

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

![](lqjrilc.png){width=600px height=450px}

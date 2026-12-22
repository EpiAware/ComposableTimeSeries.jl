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

Its weights `β` are parameters with standard normal priors, so a sampler draws the path. Here Wren fits Poisson counts, and the band is a 90% interval for their mean.

```julia
using Distributions: Exponential, InverseGamma, Normal, Poisson
using DistributionsInference: distribution_to_wren, inference_to_distribution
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
    Xoshiro(5), distribution_to_wren(prior_model, [k]), 300, 1;
    adtype = AutoForwardDiff(), progress = false
)
fits = inference_to_distribution(prior_model, chain; each = true)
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

# Exact Gaussian processes using TemporalGPs

[`StateSpaceGP`](/lib/public#ComposableTimeSeries.StateSpaceGP) is a Matérn Gaussian process in the state-space form of [TemporalGPs.jl](https://github.com/JuliaGaussianProcesses/TemporalGPs.jl). With normal noise the [Kalman filter](/extensions/generalised-filters#extension-generalised-filters) scores a series exactly, so a sampler draws the kernel and noise parameters but not the path. For counts, use [`HSGP`](/extensions/kernel-functions#extension-kernel-functions). This page also uses TemporalGPs, KernelFunctions, GeneralisedFilters, InferenceAdapters, Wren, Distributions, ADTypes, ForwardDiff, AlgebraOfGraphics and CairoMakie.

Here Wren fits a Gaussian process plus white noise to a series.

```julia
using ComposableTimeSeries: StateSpaceGP, WhiteNoise, add, simulate
using KernelFunctions: Matern32Kernel
using TemporalGPs: TemporalGPs
using GeneralisedFilters: GeneralisedFilters, KalmanFilter
using Distributions: Exponential, InverseGamma
using InferenceAdapters: to_wren, from_inference
using Wren: Wren
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff
using Random: Xoshiro
using Statistics: mean

gp = StateSpaceGP(Matern32Kernel())
model = add(gp = gp, noise = WhiteNoise())
truth = (gp = (σ = 1.0, ℓ = 12.0), noise = (; σ = 0.4))
draws = (gp = randn(Xoshiro(8), 2, 100), noise = randn(Xoshiro(9), 100))
y = simulate(model, truth, draws)

priors = (
    gp = (σ = Exponential(1), ℓ = InverseGamma(5, 40)),
    noise = (; σ = Exponential(1)),
)
prior_model = model(truth; filter = KalmanFilter(), priors)
chain = Wren.nuts(
    Xoshiro(10), to_wren(prior_model, [y]), 300, 1;
    adtype = AutoForwardDiff(), progress = false
)
```

`GeneralisedFilters.smooth` gives the state at each step from the whole series, here at the posterior mean and with a 90% interval for the process.

```julia
using AlgebraOfGraphics, CairoMakie

fitted = from_inference(prior_model, chain, mean)
states = GeneralisedFilters.smooth(fitted, y)
path = [s.μ[1] for s in states]
width = [1.64sqrt(s.Σ[1, 1]) for s in states]
table = (; t = 1:100, y, path, lower = path .- width, upper = path .+ width)
draw(
    data(table) * (
        mapping(:t, :lower, :upper) * visual(Band; alpha = 0.3) +
            mapping(:t, :path) * visual(Lines) +
            mapping(:t, :y) * visual(Scatter; markersize = 6)
    );
    axis = (xlabel = "Time", ylabel = "y")
)
```

![](dgwtike.png){width=600px height=450px}

# Exact Gaussian processes using TemporalGPs

[`StateSpaceGP`](/lib/public#ComposableTimeSeries.StateSpaceGP) is a Matérn Gaussian process in the state-space form of [TemporalGPs.jl](https://github.com/JuliaGaussianProcesses/TemporalGPs.jl). With normal noise the [Kalman filter](/extensions/generalised-filters#extension-generalised-filters) scores a series exactly, so a sampler draws the kernel and noise parameters but not the path. For counts, use [`HSGP`](/extensions/kernel-functions#extension-kernel-functions).

Here Wren fits a Gaussian process plus white noise to a series. `statespace(gp, θ).P` is the covariance that the process starts from.

```julia
using ComposableTimeSeries: StateSpaceGP, WhiteNoise, add, linear_gaussian,
    simulate, statespace
using KernelFunctions: Matern32Kernel
using TemporalGPs: TemporalGPs
using GeneralisedFilters: GeneralisedFilters, KalmanFilter, KalmanSmoother
using Distributions: Exponential, InverseGamma
using DistributionsInference: distribution_to_wren, inference_to_distribution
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
P = statespace(gp, truth.gp).P
cov = [P zeros(2); zeros(1, 3)]
prior_model = model(truth; filter = KalmanFilter(), cov, priors)
chain = Wren.nuts(
    Xoshiro(10), distribution_to_wren(prior_model, [y]), 300, 1;
    adtype = AutoForwardDiff(), progress = false
)
θ = inference_to_distribution(prior_model, chain, mean).θ
```

```ansi
(gp = (σ = 1.1800441175634262, ℓ = 8.787921250413818), noise = (σ = 0.3552303341249553,))
```

The Kalman smoother then gives the path from the whole series, with a 90% interval.

```julia
using AlgebraOfGraphics, CairoMakie

ssm = linear_gaussian(model, θ; cov)
states = map(1:100) do t
    state, _ = GeneralisedFilters.smooth(
        ssm, KalmanSmoother(), [[v] for v in y]; t_smooth = t
    )
    state
end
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

![](paflihf.png){width=600px height=450px}

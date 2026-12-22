# Using other packages

A model with parameter values is a distribution with a log density, which other packages filter and fit. GeneralisedFilters gives the Kalman filter, Optim maximum likelihood, DistributionsInference priors, and Turing and Wren sampling. DistributionsInference installs from GitHub, as `Pkg.add(url = "https://github.com/EpiAware/DistributionsInference.jl")`.

```julia
using ComposableTimeSeries
using ComposableTimeSeries: LocalLevelModel, linear_gaussian, parameter_space,
    simulate
using Distributions: Exponential, Normal, logpdf
using TransformVariables: as, dimension, transform
using Random: Xoshiro
```

## Filtering with GeneralisedFilters

A local level model is a random walk plus noise. It has more noise terms than series, so the noise cannot be recovered from the series, and its likelihood comes from a Kalman filter. With GeneralisedFilters loaded, binding a filter and the initial state gives the exact log likelihood.

```julia
using GeneralisedFilters: GeneralisedFilters, KalmanFilter
level = LocalLevelModel()
θ_level = (level = (; σ = 0.3), irregular = (; σ = 0.6))
z = simulate(
    level, θ_level,
    (level = randn(Xoshiro(2), 200), irregular = randn(Xoshiro(3), 200))
)
P, μ = [1.0e6 0.0; 0.0 0.0], [z[1], 0.0]
logpdf(level(θ_level; filter = KalmanFilter(), cov = P, mean = μ), z)
```

```ansi
-247.93541210145492
```

`linear_gaussian` gives the GeneralisedFilters model itself, for its own filters and smoothers. Here the filter gives the state after the last step, the level and the noise.

```julia
ssm = linear_gaussian(level, θ_level; cov = P, mean = μ)
state, ll = GeneralisedFilters.filter(ssm, KalmanFilter(), [[v] for v in z])
state.μ
```

```ansi
2-element Vector{Float64}:
 -5.487852884464856
 -0.026895899082546616
```

## A series to fit

The series comes from an ARIMA(1, 0, 0) model with known values.

```julia
model = ARIMA(1, 0, 0)
truth = (θ = Float64[], σ = 0.5, φ = [0.6])
y = simulate(model, truth, randn(Xoshiro(1), 300))
```

```ansi
300-element Vector{Float64}:
  0.030966370157040065
  0.15778272917622413
 -0.2032425701762916
 -0.09861584731908409
  0.48372750238018764
 -0.4980459598648795
 -0.21085758026839033
  0.3061758545436284
 -1.2114349900484764
 -1.6728687731420422
  ⋮
 -0.4619490923786879
  0.13314852291649806
  0.3144665889686093
  0.9205591474359899
  0.07340468920734203
  0.5300550107047173
  1.091237968900519
  0.3626437572860259
  0.4514606470706092
```

## Maximum likelihood with Optim

`logpdf(model(θ), y)` is the likelihood conditional on the history, zeros by default.

```julia
using Optim: Optim, LBFGS
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff

t = as(parameter_space(model))
function maximise(loglik, t)
    res = Optim.optimize(
        x -> -loglik(transform(t, x)), zeros(dimension(t)), LBFGS();
        autodiff = AutoForwardDiff()
    )
    return transform(t, Optim.minimizer(res))
end
θ_ml = maximise(θ -> logpdf(model(θ), y), t)
```

```ansi
(θ = Float64[], σ = 0.5271317019141555, φ = [0.6442812076625347])
```

The one-step fitted values are the series minus its innovations at these values; they follow the data.

```julia
using ComposableTimeSeries: innovations
using AlgebraOfGraphics, CairoMakie

fitted = y .- innovations(model, θ_ml, y)
steps = 201:300
fit_data = (
    t = repeat(steps, 2), value = vcat(y[steps], fitted[steps]),
    series = repeat(["data", "fitted"]; inner = length(steps)),
)
draw(
    data(fit_data) * mapping(:t, :value; color = :series) * visual(Lines);
    axis = (xlabel = "Time", ylabel = "y")
)
```

![](gwfkczb.png){width=600px height=450px}

The same works for the exact likelihood of the local level model from the Kalman filter.

```julia
exact(θ) = logpdf(level(θ; filter = KalmanFilter(), cov = P, mean = μ), z)
maximise(exact, as(parameter_space(level)))
```

```ansi
(level = (σ = 0.23997906123688892,), irregular = (σ = 0.6695458306891963,))
```

## Priors with DistributionsInference

Priors given when the model is bound mark the parameters to estimate. `distribution_to_logdensity` turns the model and the data into a log density over those parameters, on the unconstrained scale with `unconstrained = true` and Bijectors loaded. `objective_to_distribution` rebuilds the model at the optimiser's answer, here the posterior mode.

```julia
using DistributionsInference: DistributionsInference as DI,
    distribution_to_logdensity, objective_to_distribution
using LogDensityProblems: LogDensityProblems
import Bijectors

priors = (σ = Exponential(1), φ = Normal(0, 1))
d = model((θ = Float64[], σ = 1.0, φ = [0.0]); priors)
prob = distribution_to_logdensity(d, [y]; unconstrained = true)
res = Optim.optimize(
    x -> -LogDensityProblems.logdensity(prob, x), DI.to_unconstrained(prob),
    LBFGS(); autodiff = AutoForwardDiff()
)
objective_to_distribution(prob, Optim.minimizer(res)).θ
```

```ansi
(θ = Float64[], σ = 0.5275479796704646, φ = [0.6430224659841989])
```

## Turing

`distribution_to_turing` gives a DynamicPPL model over the estimated parameters, scored by the bound model. It joins a larger model as a submodel, so a time series can be one part of a joint model. Sample it with Turing's own tools.

```julia
using DistributionsInference: distribution_to_turing
import DynamicPPL

DynamicPPL.@model function joint(series)
    fit ~ DynamicPPL.to_submodel(series)
    return fit
end
turing = joint(distribution_to_turing(d, [y]))
sites = collect(keys(DynamicPPL.VarInfo(turing)))
```

```ansi
2-element Vector{AbstractPPL.VarName}:
 fit.d.σ
 fit.d.φ[1]
```

Its log joint at a point is the log density of DistributionsInference at the same point.

```julia
DynamicPPL.logjoint(turing, Dict(sites .=> [0.5, 0.6])) ≈
    DI.logdensity(distribution_to_logdensity(d, [y]), [0.5, 0.6])
```

```ansi
true
```

## Wren

`distribution_to_wren` gives a Wren model over the same parameters. Wren samples it with NUTS, and `inference_to_distribution` reads the draws back onto the model, here at their posterior mean.

```julia
using DistributionsInference: distribution_to_wren, inference_to_distribution
using Wren: Wren
using Statistics: mean

wren = distribution_to_wren(d, [y])
chain = Wren.nuts(
    Xoshiro(4), wren, 300, 1; adtype = AutoForwardDiff(), progress = false
)
inference_to_distribution(d, chain, mean).θ
```

```ansi
(θ = Float64[], σ = 0.5301757740544648, φ = [0.6411907110885483])
```

## Fitting with the Kalman filter

A model bound to the Kalman filter fits the same way, with the latent level integrated out by the filter. Here Wren samples the two noise scales of the local level model from the filtering section.

```julia
priors_level = (
    level = (; σ = Exponential(1)), irregular = (; σ = Exponential(1)),
)
d_level = level(
    θ_level; filter = KalmanFilter(), cov = P, mean = μ, priors = priors_level
)
chain_level = Wren.nuts(
    Xoshiro(11), distribution_to_wren(d_level, [z]), 300, 1;
    adtype = AutoForwardDiff(), progress = false
)
θ_fit = inference_to_distribution(d_level, chain_level, mean).θ
```

```ansi
(level = (σ = 0.25193077716426004,), irregular = (σ = 0.6720114299429106,))
```

GeneralisedFilters steps the filter one observation at a time, so the filtered level at each step follows from the fitted values.

```julia
function filtered_level(ssm, z)
    state = GeneralisedFilters.initialise(
        GeneralisedFilters.SSMProblems.prior(ssm), KalmanFilter()
    )
    return map(eachindex(z)) do t
        state, _ = GeneralisedFilters.step(
            ssm, KalmanFilter(), t, state, [z[t]]
        )
        return state.μ[1]
    end
end
filtered = filtered_level(linear_gaussian(level, θ_fit; cov = P, mean = μ), z)
draw(
    data((t = eachindex(z), y = z)) * mapping(:t, :y) * visual(Scatter) +
        data((t = eachindex(z), y = filtered)) * mapping(:t, :y) *
        visual(Lines; color = :black);
    axis = (xlabel = "Time", ylabel = "Level")
)
```

![](uctmeai.png){width=600px height=450px}

The Turing model is built the same way, and with Turing loaded, `sample(turing_level, NUTS(), 300)` samples it. Its log joint at the Wren posterior mean is the log density of DistributionsInference there.

```julia
turing_level = distribution_to_turing(d_level, [z])
sites_level = collect(keys(DynamicPPL.VarInfo(turing_level)))
x_fit = [θ_fit.level.σ, θ_fit.irregular.σ]
DynamicPPL.logjoint(turing_level, Dict(sites_level .=> x_fit)) ≈
    DI.logdensity(distribution_to_logdensity(d_level, [z]), x_fit)
```

```ansi
true
```

## Gaussian process counts with KernelFunctions

`HSGP` gives a Gaussian process over a fixed number of steps in the Hilbert space approximation. It takes the spectral density of a kernel, which KernelFunctions kernels supply. Its basis weights `β` are parameters with standard normal priors, so Wren samples the latent path of a count model.

```julia
using ComposableTimeSeries: HSGP, observe, link
using KernelFunctions: Matern32Kernel
using Distributions: Poisson, InverseGamma

gp = HSGP(Matern32Kernel(); m = 10, n = 60)
counts = observe(link(gp, exp), (μ, θ) -> Poisson(μ))
θ_gp = (ℓ = 10.0, σ = 0.8, β = randn(Xoshiro(5), 10))
k = rand(Xoshiro(6), counts(θ_gp; length = 60))
priors_gp = (ℓ = InverseGamma(5, 40), σ = Exponential(1), β = Normal())
d_gp = counts(θ_gp; priors = priors_gp)
chain_gp = Wren.nuts(
    Xoshiro(7), distribution_to_wren(d_gp, [k]), 200, 1;
    adtype = AutoForwardDiff(), progress = false
)
inference_to_distribution(d_gp, chain_gp, mean).θ.ℓ
```

```ansi
10.538979281791905
```

## Gaussian process series with TemporalGPs

With TemporalGPs and KernelFunctions loaded, `StateSpaceGP` gives a Matérn Gaussian process in its exact state-space form. Added to white noise, the Kalman filter scores a series with the latent path integrated out, so Wren samples only the kernel and noise parameters.

```julia
using ComposableTimeSeries: StateSpaceGP, WhiteNoise, add, statespace
using KernelFunctions: Matern32Kernel
using TemporalGPs: TemporalGPs

gp = StateSpaceGP(Matern32Kernel())
smooth = add(gp = gp, noise = WhiteNoise())
θ_smooth = (gp = (σ = 1.0, ℓ = 8.0), noise = (; σ = 0.3))
draws = (gp = randn(Xoshiro(8), 2, 80), noise = randn(Xoshiro(9), 80))
z = simulate(smooth, θ_smooth, draws)
```

```ansi
80-element Vector{Float64}:
  0.3360700442838674
  0.9174072692671749
  0.47231359012242324
  1.4782608475695298
  1.079843260187517
  1.234172038356294
  1.5681142902001348
  2.151946025428998
  1.9967698267563232
  2.4790349231208215
  ⋮
  1.6765623674792955
  1.524311521618631
  0.7693885237131513
  0.15167674208673626
 -0.19700472244366932
 -0.5940308351525088
 -0.9616344414325284
 -0.6416750119421328
 -0.6729005468677116
```

The process starts from its stationary covariance; the noise state needs none.

```julia
P_gp = statespace(gp, θ_smooth.gp).P
cov_smooth = [P_gp zeros(2); zeros(1, 3)]
priors_smooth = (
    gp = (σ = Exponential(1), ℓ = InverseGamma(5, 40)),
    noise = (; σ = Exponential(1)),
)
d_smooth = smooth(
    θ_smooth; filter = KalmanFilter(), cov = cov_smooth, priors = priors_smooth
)
chain_smooth = Wren.nuts(
    Xoshiro(10), distribution_to_wren(d_smooth, [z]), 200, 1;
    adtype = AutoForwardDiff(), progress = false
)
inference_to_distribution(d_smooth, chain_smooth, mean).θ.gp
```

```ansi
(σ = 1.3514430653447647, ℓ = 7.155794111978426)
```

## Next steps

The [API reference](/lib/public#public-api) lists every model, block and verb, and the extension pages under it describe what each extension adds.

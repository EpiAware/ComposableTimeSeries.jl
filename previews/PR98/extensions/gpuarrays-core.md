# Observation models on a GPU

An [`observe`](/lib/public#ComposableTimeSeries.observe) model scores a series held on a GPU, with any GPU array package, such as CUDA. [GPUs and threads](/tutorials/gpus-and-threads#gpus-and-threads) shows how to run many series at once on a device.

Here a GARCH model, in which the variance of each step follows the past ones, scores a series on the device for a grid of values of `α`. JLArrays stands in for a GPU, so the page runs without one. This page also uses JLArrays, Adapt, Distributions, KernelFunctions, AlgebraOfGraphics and CairoMakie.

```julia
using ComposableTimeSeries: GARCH, build, observe
using Adapt: adapt
using Distributions: Normal, logpdf
using JLArrays: JLArray
using Random: Xoshiro
using AlgebraOfGraphics, CairoMakie

garch = GARCH(1, 1)
model = observe(garch, (v, θ) -> Normal(0, sqrt(v)))
θ = (ω = 0.2, α = [0.4], β = [0.4])
y = JLArray(rand(Xoshiro(1), model(θ; length = 500)))

αs = range(0.05, 0.6; length = 40)
loglik = map(αs) do α
    θα = (; θ..., α = [α])
    logpdf(model(θα; operators = adapt(JLArray, build(garch, θα))), y)
end
draw(
    data((α = αs, loglik = loglik)) * visual(Lines) *
        mapping(:α, :loglik => "Log likelihood")
)
```

![](nhscdxc.png){width=600px height=450px}

On a device the observation model `obs(μ, θ)` can read every number in `θ`. It can also read the vectors named in the `parameter_space` given to `observe`, which arrive as tuples. Other arrays in `θ` stay on the host, so reading one raises an error.

ForwardDiff and Mooncake can differentiate the score on a CUDA GPU. With Mooncake, give a truncated distribution as the `noise` of the model, not inside its observation model. Hold counts on the device as integers, such as `CuArray{Int}`. Mooncake takes a derivative in floats, and a count model has none in its counts.

## Gaussian processes

An [`HSGP`](/lib/public#ComposableTimeSeries.HSGP) stores its basis, which `adapt` moves to the device. Move a model that holds one before using it, or each call copies the basis again. The number type of the weights sets that of the path, and `Float32` is faster on most GPUs.

```julia
using ComposableTimeSeries: HSGP, replicate, simulate
using KernelFunctions: Matern32Kernel

gp = adapt(JLArray{Float32}, replicate(HSGP(Matern32Kernel(); m = 20, n = 100), 50))
weights = JLArray(randn(Xoshiro(2), Float32, 50, 20))
θ = (ℓ = 15.0f0, σ = 1.0f0, β = weights)
paths = simulate(gp, θ, nothing; operators = adapt(JLArray, build(gp, θ)))
typeof(paths)
```

```ansi
JLArrays.JLArray{Float32, 2}
```

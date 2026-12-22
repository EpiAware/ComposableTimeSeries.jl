# Observation models on a GPU

An [`observe`](/lib/public#ComposableTimeSeries.observe) model scores a series held on a GPU, with any GPU array package, such as CUDA. [GPUs and threads](/tutorials/gpus-and-threads#gpus-and-threads) shows how to run many series at once on a device.

Here a GARCH model, in which the variance of each step follows the past ones, scores a series on the device for a grid of values of `α`. JLArrays stands in for a GPU, so the page runs without one.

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

![](quuywnc.png){width=600px height=450px}

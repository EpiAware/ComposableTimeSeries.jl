```@meta
EditURL = "gpus-and-threads.jl"
```

# [GPUs and threads](@id gpus-and-threads)

This page runs many series at once on GPU arrays and across CPU threads.
Every model runs on ComposableRecurrences operators, so it takes their backends: an operator moved to a device runs there, and an executor spreads the work across threads.

## Packages

This page uses ComposableTimeSeries, ComposableRecurrences, Adapt, JLArrays, Distributions, TransformVariables, ForwardDiff, AlgebraOfGraphics and CairoMakie.
JLArrays stands in for a GPU, so the page runs without one.
On a GPU, load its array package, such as CUDA, and use its array type, such as `CuArray`, in place of `JLArray`.

````@example gpus-and-threads
using ComposableTimeSeries
using ComposableTimeSeries: build, parameters, replicate, simulate
using Adapt: adapt
using JLArrays: JLArray
using Distributions: logpdf
using AlgebraOfGraphics, CairoMakie
using Random: Xoshiro
````

## Many series on a device

`replicate` runs many series with shared parameters as the rows of one call.
`build` gives the model's operators, and `adapt` moves them to the device.

````@example gpus-and-threads
model = replicate(ARIMA(1, 1, 1), 500)
θ = (θ = [0.3], σ = 0.7, φ = [0.5])
operators = adapt(JLArray, build(model, θ))
````

Draws on the device give series on the device.

````@example gpus-and-threads
draws = JLArray(randn(Xoshiro(1), 500, 100))
y = simulate(model, θ, draws; operators)
typeof(y)
````

`Array` copies the series back to the host, here to plot the spread of the 500 series at each step.

````@example gpus-and-threads
host = Array(y)
spread = (
    t = repeat(1:100, 3),
    y = vcat(
        [sort(c)[13] for c in eachcol(host)], vec(sum(host; dims = 1)) ./ 500,
        [sort(c)[488] for c in eachcol(host)]
    ),
    line = repeat(["2.5%", "mean", "97.5%"]; inner = 100),
)
draw(
    data(spread) * mapping(:t, :y; color = :line) * visual(Lines);
    axis = (xlabel = "Time", ylabel = "y")
)
````

The model bound to the device operators scores the series on the device.

````@example gpus-and-threads
logpdf(model(θ; operators), y)
````

## Gradients on a device

Forward-mode gradients run with dual numbers on the device.
Here the operators are rebuilt and moved for each parameter value.

````@example gpus-and-threads
using TransformVariables: as, transform
using ForwardDiff: ForwardDiff

t = as(parameters(model))
function loglik(x)
    θx = transform(t, x)
    return logpdf(model(θx; operators = adapt(JLArray, build(model, θx))), y)
end
ForwardDiff.gradient(loglik, [0.3, 0.0, 0.5])
````

## Many series across threads

On host arrays, the `Threaded` executor spreads each step's work across CPU threads.
It runs a step in order when its work is small, so it pays off for many or long series.
Start Julia with several threads, as `julia --threads auto`, to use it.

````@example gpus-and-threads
using ComposableRecurrences: EXECUTOR, Threaded
using Base.ScopedValues: with

threaded = with(EXECUTOR => Threaded()) do
    simulate(model, θ, randn(Xoshiro(1), 500, 100))
end
threaded ≈ host
````

## What runs on the host

Some steps run on host arrays only.

- The Kalman filter of GeneralisedFilters, which scores models without an inverse such as structural models.
- `rand` draws its noise on the host, so on a device pass draws made there to `simulate`.
- Drawing from an observed INGARCH or GARCH model, which feeds each draw back into the next mean; scoring one runs on the device.

## Next steps

[Using other packages](@ref using-other-packages) fits these models with optimisers and samplers.


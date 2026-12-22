# GPUs and threads

Models run many series at once on GPU arrays and across CPU threads. An operator moved to a device runs there, and an executor spreads the work across threads. JLArrays stands in for a GPU, so the page runs without one. On a GPU, load its array package, such as CUDA, and use its array type, such as `CuArray`, in place of `JLArray`.

```julia
using ComposableTimeSeries
using ComposableTimeSeries: build, parameter_space, replicate, simulate
using Adapt: adapt
using JLArrays: JLArray
using Distributions: logpdf
using AlgebraOfGraphics, CairoMakie
using Random: Xoshiro
```

## Many series on a device

`replicate` runs many series with shared parameters as the rows of one call. `build` gives the model's operators, and `adapt` moves them to the device.

```julia
model = replicate(ARIMA(1, 1, 1), 500)
θ = (θ = [0.3], σ = 0.7, φ = [0.5])
operators = adapt(JLArray, build(model, θ))
```

```ansi
(forward = (ComposableRecurrences.Convolution{JLArrays.JLArray{Float64, 1}, ComposableRecurrences.Direct}([1.0, 0.3]), ComposableRecurrences.Recurrence{JLArrays.JLArray{Float64, 1}, LinearAlgebra.UniformScaling{Int64}, Tuple{}, nothing}([0.5], LinearAlgebra.UniformScaling{Int64}(1), ()), ComposableRecurrences.Recurrence{JLArrays.JLArray{Int64, 1}, LinearAlgebra.UniformScaling{Int64}, Tuple{}, nothing}([1], LinearAlgebra.UniformScaling{Int64}(1), ())), inverse = (ComposableRecurrences.Recurrence{JLArrays.JLArray{Float64, 1}, LinearAlgebra.UniformScaling{Int64}, Tuple{}, nothing}([-0.3], LinearAlgebra.UniformScaling{Int64}(1), ()), ComposableRecurrences.Convolution{JLArrays.JLArray{Float64, 1}, ComposableRecurrences.Direct}([1.0, -0.5]), ComposableRecurrences.Convolution{JLArrays.JLArray{Int64, 1}, ComposableRecurrences.Direct}([1, -1])))
```

Draws on the device give series on the device.

```julia
draws = JLArray(randn(Xoshiro(1), 500, 100))
y = simulate(model, θ, draws; operators)
typeof(y)
```

```ansi
JLArrays.JLArray{Float64, 2}
```

`Array` copies the series back to the host, here to plot the spread of the 500 series at each step.

```julia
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
```

![](mnvhesy.png){width=600px height=450px}

The model bound to the device operators scores the series on the device.

```julia
logpdf(model(θ; operators), y)
```

```ansi
-53196.70758077176
```

## Gradients on a device

Forward-mode gradients run with dual numbers on the device. Here the operators are rebuilt and moved for each parameter value.

```julia
using TransformVariables: as, transform
using ForwardDiff: ForwardDiff

t = as(parameter_space(model))
function loglik(x)
    θx = transform(t, x)
    return logpdf(model(θx; operators = adapt(JLArray, build(model, θx))), y)
end
ForwardDiff.gradient(loglik, [0.3, 0.0, 0.5])
```

```ansi
3-element Vector{Float64}:
   -175.8976062316679
 -25418.142444874757
   -151.92922646269145
```

## Many series across threads

On host arrays, the `Threaded` executor spreads each step's work across CPU threads. It runs a step in order when its work is small, so it pays off for many or long series. Start Julia with several threads, as `julia --threads auto`, to use it.

```julia
using ComposableRecurrences: EXECUTOR, Threaded
using Base.ScopedValues: with

threaded = with(EXECUTOR => Threaded()) do
    simulate(model, θ, randn(Xoshiro(1), 500, 100))
end
threaded ≈ host
```

```ansi
true
```

## What runs on the host

The Kalman filter, `rand` and draws from an observed INGARCH or GARCH model run on host arrays only. On a device, pass draws made there to `simulate`.

## Next steps

[Using other packages](/tutorials/using-other-packages#using-other-packages) fits these models with optimisers and samplers.

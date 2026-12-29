# # [GPUs and threads](@id gpus-and-threads)
#
# Models run many series at once on GPU arrays and across CPU threads.
# An operator moved to a device runs there, and an executor spreads the work across threads.
# JLArrays stands in for a GPU, so the page runs without one.
# On a GPU, load its array package, such as CUDA, and use its array type, such as `CuArray`, in place of `JLArray`.
# This page also uses JLArrays, Adapt, ComposableRecurrences, Distributions, ForwardDiff, TransformVariables, AlgebraOfGraphics and CairoMakie.

using ComposableTimeSeries
using ComposableTimeSeries: build, parameter_space, replicate, simulate
using Adapt: adapt
using JLArrays: JLArray
using Distributions: logpdf
using AlgebraOfGraphics, CairoMakie
using Random: Xoshiro

# ## Many series on a device
#
# `replicate` runs many series with shared parameters as the rows of one call.
# `build` gives the model's operators, and `adapt` moves them to the device.

model = replicate(ARIMA(1, 1, 1), 500)
θ = (θ = [0.3], σ = 0.7, φ = [0.5])
operators = adapt(JLArray, build(model, θ));

# Draws on the device give series on the device.

draws = JLArray(randn(Xoshiro(1), 500, 100))
y = simulate(model, θ, draws; operators)
typeof(y)

# `Array` copies the series back to the host, here to plot the spread of the 500 series at each step.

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

# The model bound to the device operators scores the series on the device.

logpdf(model(θ; operators), y)

# ## Gradients on a device
#
# On a CUDA GPU, use ForwardDiff for a few parameters and Mooncake for many.
# Enzyme fails on CUDA arrays for most models.
#
# ForwardDiff runs with dual numbers on the device.
# Here the operators are rebuilt and moved for each parameter value.

using TransformVariables: as, transform
using ForwardDiff: ForwardDiff

t = as(parameter_space(model))
function loglik(x)
    θx = transform(t, x)
    return logpdf(model(θx; operators = adapt(JLArray, build(model, θx))), y)
end
ForwardDiff.gradient(loglik, [0.3, 0.0, 0.5])

# With Mooncake the draws, or the weights of an [`HSGP`](@ref ComposableTimeSeries.HSGP), can be the parameters, as they are in a fit.
# This is the gradient for 50,000 draws, and needs a CUDA GPU:
#
# ```julia
# using CUDA
# using DifferentiationInterface: AutoMooncake, gradient
# using Mooncake: Mooncake
#
# on_gpu = adapt(CuArray, build(model, θ))
# y_gpu = CuArray(host)
# function logposterior(draws)
#     path = simulate(model, θ, draws; operators = on_gpu)
#     return -(sum(abs2, draws) + sum(abs2, y_gpu .- path)) / 2
# end
# gradient(logposterior, AutoMooncake(; config = nothing), CUDA.randn(500, 100))
# ```
#
# ## Compile a model with Reactant
#
# [Reactant](https://github.com/EnzymeAD/Reactant.jl) compiles a function and its Enzyme gradient into one program for a CPU or a GPU.
# The operators need no `adapt`, and compiling takes seconds to a minute for each model.
#
# ```julia
# using Reactant, Enzyme
#
# loss(σ, draws) = sum(abs2, simulate(model, (θ = [0.3], σ, φ = [0.5]), draws))
# slope(σ, draws) = Enzyme.gradient(Reverse, loss, σ, Const(draws))[1]
# compiled = @compile slope(ConcreteRNumber(0.7), Reactant.to_rarray(host))
# compiled(ConcreteRNumber(0.7), Reactant.to_rarray(host))
# ```
#
# These work, in value and in gradient:
#
# - `simulate`, and `logpdf` with the default noise, for the autoregressive, moving average, exponential smoothing, vector and seasonal models.
# - `simulate` for structural models, Gaussian processes, splines and changepoints.
# - A term of a ComposableFormulas formula.
# - Observed models, and models with noise of your own, when the distribution is one of `Wren.Dists`, as in `observe(model, (λ, θ) -> Wren.Dists.Poisson(λ))`.
#
# These stop with an error:
#
# - A model that builds a distribution of Distributions.jl from its parameters, which includes `StochasticVolatility` and `StateSpaceGP`, or that has one as a prior.
# - The Kalman filter, and `statespace` for a sum of blocks.
#
# A compiled program cannot stop at a bad value, so a negative noise scale or a series outside the range of a link gives `NaN` in place of an error.
# In a compiled program, the gradient of `atanh` has the wrong sign and that of `acosh` is wrong, with the right value and no error.
# This reaches any function that calls them, such as the inverse of a `tanh` link.
# In place of `atanh(x)`, write `(log1p(x) - log1p(-x)) / 2`, and in place of `acosh(x)`, `log(x + sqrt(x^2 - 1))`: with these the gradients are right, as checked with Reactant 0.2.328.
# To read one parameter from an array, write `Reactant.@allowscalar x[1]`.

# ## Many series across threads
#
# On host arrays, the `Threaded` executor spreads each step's work across CPU threads.
# It runs a step in order when its work is small, so it pays off for many or long series.
# Start Julia with several threads, as `julia --threads auto`, to use it.

using ComposableRecurrences: EXECUTOR, Threaded
using Base.ScopedValues: with

threaded = with(EXECUTOR => Threaded()) do
    simulate(model, θ, randn(Xoshiro(1), 500, 100))
end;

# ## What runs on the host
#
# The Kalman filter, `rand` and draws from an observed INGARCH or GARCH model run on host arrays only.
# On a device, pass draws made there to `simulate`.
#
# ## Next steps
#
# [Using other packages](@ref using-other-packages) fits these models with optimisers and samplers.

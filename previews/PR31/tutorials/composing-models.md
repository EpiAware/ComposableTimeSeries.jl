# Composing models

This page builds models from blocks with the verbs, one section per verb. Each verb returns something that behaves as a block, so verbs nest. The package is at an early stage, and these names may change.

```julia
using ComposableTimeSeries: AR, MA, Difference, RandomWalk, ARIMA, SARIMA,
    chain, add, replicate, link, observe, simulate, innovations, loglik,
    parameters
using Distributions: Normal, Poisson
using Random: Xoshiro
```

## `chain`

`chain` runs blocks in series: each block's output is the next block's input. Only the first block may have noise. A moving average, then an autoregression without noise of its own, then one sum, is an ARIMA(1, 1, 1) model.

```julia
model = chain(MA(1), AR(1; noise = false), Difference(1))
keys(parameters(model))
```

```ansi
(:θ, :σ, :φ)
```

`ARIMA` builds the same chain and adds a normal noise model as the default for `loglik`.

```julia
θ = (θ = [0.3], σ = 1.0, φ = [0.6])
ε = randn(Xoshiro(1), 100)
y = simulate(ARIMA(1, 1, 1), θ, ε)
y == simulate(model, θ, ε)
```

```ansi
true
```

`innovations` runs the chain backwards and recovers the noise.

```julia
innovations(ARIMA(1, 1, 1), θ, y) ≈ θ.σ .* ε
```

```ansi
true
```

The log likelihood uses the default noise model of `ARIMA`. For the hand-built chain, pass the noise model.

```julia
loglik(ARIMA(1, 1, 1), θ, y) ≈ loglik(model, θ, y, θ -> Normal(0, θ.σ))
```

```ansi
true
```

Seasonal blocks act at a lag of one period. Chaining them with the other blocks multiplies the lag polynomials, which is how `SARIMA` is defined.

```julia
seasonal = SARIMA((1, 0, 1), (1, 1, 0), 12)
keys(parameters(seasonal))
```

```ansi
(:θ, :σ, :Θ, :φ, :Φ)
```

## `add`

`add` sums named blocks, each with its own noise. A random-walk level plus an autoregressive cycle is one example. Its parameters and draws are named tuples keyed by the block names.

```julia
structural = add(level = RandomWalk(), cycle = AR(1))
θ_sum = (level = (; σ = 0.1), cycle = (φ = [0.8], σ = 0.5))
draws = (level = randn(Xoshiro(5), 20), cycle = randn(Xoshiro(6), 20))
simulate(structural, θ_sum, draws)
```

```ansi
20-element Vector{Float64}:
 -0.456466040179048
 -0.05334470210209122
 -0.2321007567900586
  0.3183972892228435
  1.0254579592635393
  1.8281204035037224
  0.5046569381203012
  1.0574513456862913
  0.6224130024984685
  1.1910605714967781
  1.1322818690678222
  1.239482754508866
  1.2915582725455952
  0.4854450247029513
 -0.3160678140001264
 -1.0366461653843038
 -0.4982821396503712
 -0.11793277458265758
 -0.23842620287782923
 -0.37455699273681176
```

A sum has no inverse, so its likelihood waits for the Kalman filter.

## `replicate`

`replicate` runs several series with shared parameters in one call. Draws and outputs are matrices with one row per series.

```julia
many = replicate(ARIMA(1, 1, 0), 3)
θ_many = (θ = Float64[], σ = 1.0, φ = [0.5])
paths = simulate(many, θ_many, randn(Xoshiro(7), 3, 10))
size(paths)
```

```ansi
(3, 10)
```

## `link`

`link` passes each output through a function, here `exp` to give a positive series.

```julia
positive = link(RandomWalk(), exp)
simulate(positive, (; σ = 0.1), randn(Xoshiro(2), 5))
```

```ansi
5-element Vector{Float64}:
 0.999426440088382
 1.188823184139123
 1.070334700753011
 1.1337248028779652
 1.0928287304223525
```

## `observe`

`observe` adds an observation model on top of a block. Here counts are Poisson with a mean that follows a log-scale random walk. Simulation takes uniform draws through the observation quantile.

```julia
counts = observe(positive, (μ, θ) -> Poisson(10μ))
ε, u = randn(Xoshiro(3), 30), rand(Xoshiro(4), 30)
cases = simulate(counts, (; σ = 0.1), ε, u)
```

```ansi
30-element Vector{Int64}:
 12
 10
 12
 10
 12
 11
 11
 12
  7
  3
  ⋮
  3
  2
  3
  6
  7
  8
  9
  7
  5
```

`loglik` scores observed counts given the draws of the latent path.

```julia
loglik(counts, (; σ = 0.1), cases, ε)
```

```ansi
-67.9739378959701
```

The API reference lists every block and verb.

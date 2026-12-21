# Composing models

This page builds models from blocks with the verbs, one section per verb. Each verb returns something that behaves as a block, so verbs nest.

```julia
using ComposableTimeSeries: AR, MA, Difference, RandomWalk, ARIMA, SARIMA,
    chain, add, replicate, link, observe, custom, ARIMAX, BasicStructuralModel,
    statespace, ETS, simulate, innovations, loglik, parameters
using ComposableRecurrences: ComposableRecurrences, Recurrence
using Distributions: Normal, Poisson
using Random: Xoshiro
using TransformVariables: as, asℝ, asℝ₊, as𝕀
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
θ_seasonal = (θ = [0.3], σ = 1.0, Θ = Float64[], φ = [0.5], Φ = [0.4])
monthly = simulate(seasonal, θ_seasonal, randn(Xoshiro(9), 48))
loglik(seasonal, θ_seasonal, monthly)
```

```ansi
-68.02494194982413
```

An exponential smoothing model, `ETS`, is a block with a single noise term, so it can lead a chain. Here Holt's linear trend model describes the changes in a series, and `Difference(1)` sums them.

```julia
holt = chain(ETS(:A, :A, :N), Difference(1))
θ_holt = (α = 0.4, β = 0.1, σ = 1.0)
level = simulate(holt, θ_holt, randn(Xoshiro(3), 60))
loglik(holt, θ_holt, level)
```

```ansi
-83.3675741892449
```

The likelihood is conditional on the starting state, which is zero unless `history` is given. A series that starts near 100 needs its starting level passed in, or it looks very unlikely.

```julia
ses = ETS(:A, :N, :N)
θ_ses = (α = 0.4, σ = 1.0)
start = fill(100.0, 1, 1)
sales = simulate(ses, θ_ses, randn(Xoshiro(4), 40); history = start)
loglik(ses, θ_ses, sales), loglik(ses, θ_ses, sales; history = start)
```

```ansi
(-7777.5034277702825, -65.56126428483383)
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

Structural models are sums of state-space blocks. `BasicStructuralModel(s)` adds a local linear trend, a seasonal of period `s` and irregular noise, and `statespace` gives the arrays of its linear Gaussian form.

```julia
bsm = BasicStructuralModel(4)
θ_bsm = (
    trend = (σ_level = 0.1, σ_slope = 0.05), season = (; σ = 0.2),
    irregular = (; σ = 0.3),
)
draws_bsm = (
    trend = randn(Xoshiro(12), 2, 24), season = randn(Xoshiro(13), 24),
    irregular = randn(Xoshiro(14), 24),
)
simulate(bsm, θ_bsm, draws_bsm)
size(statespace(bsm, θ_bsm).T)
```

```ansi
(6, 6)
```

A sum has no inverse, so it has no `loglik`.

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

## `regress`

`regress` adds the effect of covariates to a block, each covariate with its own weights on recent lags. The model's input is the covariate matrix, one row per covariate. `ARIMAX` is regression on covariates with ARIMA errors.

```julia
arimax = ARIMAX(1, 0, 0, 2; lags = 1)
θ_x = (θ = Float64[], σ = 1.0, φ = [0.5], β = [1.0 0.5; -0.5 0.0])
covariates = randn(Xoshiro(10), 2, 30)
y_x = simulate(arimax, θ_x, randn(Xoshiro(11), 30); input = covariates)
loglik(arimax, θ_x, y_x; input = covariates)
```

```ansi
-44.13431485241101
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
loglik(counts, (; σ = 0.1), cases; latent = ε)
```

```ansi
-67.9739378959701
```

## `custom`

`custom` wraps a user's own ComposableRecurrences operators as a block. Here a user-written modifier smooths each step and then caps it softly. A modifier defines `init` for its starting state and `step` for one step.

```julia
struct SmoothCap{A, C}
    a::A
    c::C
end
ComposableRecurrences.init(::SmoothCap, θ, history) = last(history)
function ComposableRecurrences.step(::SmoothCap, θ, v, s)
    s′ = θ.a * s + (1 - θ.a) * v
    return θ.c * tanh(s′ / θ.c), s′
end

capped = custom(
    θ -> Recurrence(θ.φ; modifiers = (SmoothCap(θ.a, θ.c),));
    parameters = (φ = as(Vector, asℝ, 1), σ = asℝ₊, a = as𝕀, c = asℝ₊),
    nstate = 1
)
capped_θ = (φ = [0.9], σ = 1.0, a = 0.5, c = 2.0)
simulate(chain(capped, Difference(1)), capped_θ, randn(Xoshiro(8), 10))
```

```ansi
10-element Vector{Float64}:
  0.9945834654854309
  2.0339176356987974
  3.530399441487453
  4.796022350867007
  5.6106359515700674
  6.782040528564698
  7.683420692237763
  8.495956855769274
  9.400559903824721
 10.186181310682068
```

The block composes with the verbs, as here with `chain`. It has no inverse, so it has no likelihood; pass `inverse` to `custom` to add one.

The API reference lists every block and verb.

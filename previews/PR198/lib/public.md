# Public API — ComposableTimeSeries.jl

    ComposableTimeSeries

Composable time series models built from small blocks.

Each block describes one part of a model, such as
autoregression or differencing.
Verbs combine blocks into larger models, and named models such as ARIMA are
constructors over blocks and verbs.

`ARIMA`, `SARIMA`, `ARIMAX`, `ETS` and the structural models are exported.
The other models, the blocks, the verbs and the interface functions are public
but not exported: import them by name, as in
`using ComposableTimeSeries: chain, simulate`.

# Examples

```jldoctest
using ComposableTimeSeries: AR, simulate
simulate(AR(1), (φ = [0.5], σ = 1.0), [1.0, 0.0])

# output

2-element Vector{Float64}:
 1.0
 0.5
```

## `AR`

    AR(p; noise = true, stationary = false)

An autoregression of order `p`:

```math
y_t = \sum_{l=1}^{p} \phi_l y_{t-l} + u_t,
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `φ`, a vector of length `p` on the real line, and, with noise,
`σ` positive.
With `stationary = true`, `φ` is mapped from unconstrained values through
partial autocorrelations (Monahan 1984), so every value gives a stationary
autoregression; the conditional likelihood does not need this, so the
default leaves `φ` unbounded.
With InferenceAdapters.jl, a prior on `φ` is then one on each partial
autocorrelation, in ``(-1, 1)``; the ``k``th is the last coefficient of the
autoregression of order ``k``.
Values of `φ` outside that region give an explosive path without an error.
For coefficients that change over time, pass `φ` as a matrix with `p` rows
and a column for each step.
The history is the last `p` outputs.
The order `p` is at least 0; with `p = 0` the input passes through.

# Examples

```jldoctest
using ComposableTimeSeries: AR, parameter_space
keys(parameter_space(AR(2)))

# output

(:φ, :σ)
```

## `ARIMA`

    ARIMA(p, d, q; mean = false, stationary = false, invertible = false)

An ARIMA model: a moving average of order `q`, then an autoregression of
order `p`, then `d` cumulative sums.

```math
\phi(B) (1 - B)^d y_t = \theta(B) \sigma \epsilon_t,
```

where ``\phi(B) = 1 - \sum_l \phi_l B^l`` and
``\theta(B) = 1 + \sum_l \theta_l B^l``.
This is `chain(MA(q), AR(p; noise = false), Differencing(d))`.

The model is centred on zero, so a series around another level needs
`mean = true`, which adds a parameter `μ`, the mean of the differenced series:

```math
\phi(B) \left((1 - B)^d y_t - \mu\right) = \theta(B) \sigma \epsilon_t.
```

With `d = 0`, `μ` is the level of the series, and with `d = 1` it is the mean
change at each step, a drift.
This is [`Mean`](@ref) before the differencing, so a history for the
autoregression is of values less `μ`.
The first differences start from zero unless a history gives the values before
the series, so with `d > 0` pass one or start the series at zero.

Parameters: `θ` (length `q`), `σ` positive and `φ` (length `p`), and `μ` with
`mean`.

# Arguments
- `p`: the order of the autoregression.
- `d`: the order of differencing.
- `q`: the order of the moving average.

# Keyword Arguments
- `mean`: whether to fit a mean `μ`.
- `stationary`: whether to keep the autoregression in its stationary region,
  as for [`AR`](@ref).
- `invertible`: whether to keep the moving average in its invertible region,
  as for [`MA`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: ARIMA, simulate
using Distributions: logpdf
θ = (θ = [0.3], σ = 1.0, φ = [0.5])
y = simulate(ARIMA(1, 1, 1), θ, [1.0, 0.0, 0.0])
logpdf(ARIMA(1, 1, 1)(θ), y) ≈ -1 / 2 - 3 * log(2π) / 2

# output

true
```

A series around 100:

```jldoctest
using ComposableTimeSeries: ARIMA, simulate
model = ARIMA(1, 0, 0; mean = true)
simulate(model, (σ = 1.0, φ = [0.5], μ = 100.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 101.0
 100.5
 100.25
```

## `ARIMAX`

    ARIMAX(p, d, q, k; max_lag = 0, mean = false, stationary = false,
        invertible = false)

Regression on `k` covariates with ARIMA errors:

```math
y_t = \eta_t + \sum_{j=1}^{k} \sum_{l=0}^{L} \beta_{j,l} x_{j,t-l},
```

where ``\eta_t`` follows `ARIMA(p, d, q)` and ``L`` is `max_lag`.
This is `regress(ARIMA(p, d, q), Covariates(k; max_lag))`.
The input is the `k × T` covariate matrix.

Parameters: `θ`, `σ`, `φ` and `β`, and `μ` with `mean`.

# Arguments
- `p`, `d`, `q`: the ARIMA orders of the errors.
- `k`: the number of covariates.

# Keyword Arguments
- `max_lag`: the number of lags of each covariate beyond lag 0.
- `mean`, `stationary`, `invertible`: as for [`ARIMA`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: ARIMAX, parameter_space
keys(parameter_space(ARIMAX(1, 0, 1, 2; max_lag = 1)))

# output

(:θ, :σ, :φ, :β)
```

## `AbstractBlock`

    AbstractBlock

A block: one part of a time series model, holding structure only.

A block maps an input series to an output series through
ComposableRecurrences operators, optionally adding its own noise to the
input first.
A block holds orders, periods and whether it has noise, never parameter
values.
A series is a vector over time, and several series are a matrix with one row
per series.

# Interface

  - [`parameter_space`](@ref): the parameters as a named tuple of
    TransformVariables.jl transformations, which map unconstrained values to
    the parameters and give the log Jacobian.
  - [`nhistory`](@ref): the number of past values the block starts from.
  - [`nnoise`](@ref): the number of standard draws the block takes per step.
  - [`build`](@ref): the `forward` and `inverse` operators from parameter
    values.
  - [`noise_scale`](@ref): the scale on the standard draws, for a block with
    noise.

Every block implements `parameter_space`, `nhistory` and `build`, which may
give `inverse = nothing` for a block with no inverse.
A block with noise also implements `nnoise` and `noise_scale`.
[`simulate`](@ref), [`innovations`](@ref) and the distribution
`block(θ)`, with `logpdf` and `rand`, work for any block that implements
these.
[`custom`](@ref) builds a block from operators without a new type.

    (model::AbstractBlock)(θ; length = nothing, input = nothing,
        history = nothing, noise = nothing, filter = nothing, cov = nothing,
        mean = nothing, operators = nothing, priors = nothing)

The distribution of the series under `model` with parameter values `θ`.
This binds the model to `θ` and to any keywords given.

The result works with Distributions.jl: `logpdf(d, y)` and
`loglikelihood(d, y)` score a series, and `rand(d)` draws one.
The log density is that of the noise at each step, from the inverse of the
model, plus the log Jacobian of the map from the series to the noise,
which is zero unless the model includes a [`link`](@ref).
It is conditional on `history`, zeros by default, so for a series that does
not start near zero, centre it or pass a history.
A [`replicate`](@ref) model is a distribution over a matrix with one row
per series.

A model without an inverse, such as a sum of blocks, is scored by a filter:
with GeneralisedFilters.jl loaded, pass `filter = KalmanFilter()`.
The filter starts from the stationary distribution of the state, worked out
at `θ`.
Values with no such distribution, as for an explosive [`AR`](@ref), have a log
density of `-Inf`.
A state without one at any values, such as a random walk, needs the covariance
`cov` of the initial state, and optionally its `mean`.
Such a model has normal noise, and takes no `noise`, `input`, `history` or
`operators`.
The series may hold `missing` where nothing was observed, and the filter carries
its state over such a step.
[The GeneralisedFilters page](@ref extension-generalised-filters) has an
example.

With Enzyme.jl, an array whose elements have no single type of number, such as
`Vector{Real}`, needs `set_runtime_activity`, or converting with `Float64.(x)`
before the gradient.

In a Turing.jl model, `y ~ model(θ; length)` samples the series, as [the
Bijectors page](@ref extension-bijectors) shows.

# Arguments
- `θ`: the parameter values, a named tuple with the keys of
  [`parameter_space`](@ref).
  One with no values, such as `θ` of an `ARIMA(1, 0, 0)`, can be left out.
  Other names raise an error, except with `noise`, which can read parameters of
  its own.

# Keyword Arguments
- `length`: the number of steps, needed for `rand` without an input.
- `input`, `history`, `operators`: as for [`simulate`](@ref), with the
  operators from [`build`](@ref) when `nothing`.
- `noise`: a function from `θ` to the distribution of the noise at each
  step, a Distributions.jl distribution or any object with
  `DensityInterface.logdensityof` and `rand(rng, dist, dims...)` methods.
  By default it is normal with scale `σ`, independent across series.
  A gradient with ForwardDiff.jl is `NaN` for a `σ` below about `1e-154` when
  `σ` itself is the variable; use its log, as `parameter_space` does.
- `filter`, `cov`, `mean`: a filter and the initial state, for a model
  without an inverse.
- `priors`: priors for fitting with InferenceAdapters.jl, a named
  tuple with some of the keys of `θ`: a distribution for a scalar, and a
  distribution or an array of them for an array.
  Parameters without a prior are held fixed.
  [The InferenceAdapters page](@ref extension-inference-adapters)
  has an example.

# Examples

```jldoctest
using ComposableTimeSeries: ARIMA
using Distributions: logpdf
d = ARIMA(1, 0, 0)((σ = 1.0, φ = [0.5]))
logpdf(d, [1.0, 0.5, 0.25]) ≈ -3 * log(2π) / 2 - 1 / 2

# output

true
```

## `BasicStructuralModel`

    BasicStructuralModel(s; seasonal = DummySeasonal(s))

The basic structural model: a local linear trend, a seasonal of period `s`
and irregular noise,
`add(trend = LocalTrend(), season = seasonal, irregular = WhiteNoise())`.
Pass `seasonal = TrigSeasonal(s)` for the trigonometric form.

Parameters: `trend = (; σ_level, σ_slope)`, `season = (; σ)` and
`irregular = (; σ)`.

# Arguments
- `s`: the seasonal period.

# Keyword Arguments
- `seasonal`: the seasonal block.

# Examples

```jldoctest
using ComposableTimeSeries: BasicStructuralModel, parameter_space
keys(parameter_space(BasicStructuralModel(12)))

# output

(:trend, :season, :irregular)
```

## `Changepoints`

    Changepoints(
        n; every = 14, min_distance = min(7, every), tolerance = 0.05,
        sharpness = 25
    )

A series over `n` steps that holds a value until it changes, with a change in
each window of `every` steps and the step of each change estimated.

It follows the block that makes the values in a [`chain`](@ref), so that block
takes a draw for each value and not for each step.
`chain(RandomWalk(), Changepoints(84))` is a random walk that moves once in each
window.
`chain(WhiteNoise(), Differencing(1), Changepoints(84))` takes a vector for `σ`,
with a scale for each value, so some changes can be large and others close to
nothing.

It is for a series that jumps.
A fit finds each jump but spreads it over some steps, so the steps around a jump
are less certain than their intervals say.
For a smooth series, where a sampler may not converge, use a [`Spline`](@ref),
an [`HSGP`](@ref) or a [`RandomWalk`](@ref).

The last window ends at the last step, and the steps before the first window
have the first value.
So there are `(n - 1) ÷ every` windows, and one value more than windows.

The parameter `delay` has a row for each step of a window and a column for each
window.
It holds positive weights for the change to happen at each step, and only their
sizes relative to each other matter, as each column is divided by its sum.
Weight on several steps gives a gradual change over them, which is what makes
the step of a change something a gradient can move.
Its prior is [`changepoint_timing`](@ref), which a formula, `to_wren` and
`to_turing` use unless they are given another.

It has no noise and no inverse, so a model with one has no likelihood of its
own.
Score observations of it with [`observe`](@ref).

# Arguments
- `n`: the number of steps, more than `every`.

# Keyword Arguments
- `every`: the length of a window, in steps.
- `min_distance`: the fewest steps between two changes, no more than `every`.
  A change is delayed until this long after the one in the window before.
- `tolerance`: when two values differ by less than about this, their change is
  as good as none, so it is not delayed.
  The change after it still waits for it.
- `sharpness`: how closely the smooth version of this rule follows it.

The method is the soft changepoint model of EpiSewer by Adrian Lison and
colleagues, used under its MIT licence.

# Examples

```jldoctest
using ComposableTimeSeries: Changepoints, RandomWalk, chain, simulate
model = chain(RandomWalk(), Changepoints(8; every = 3, min_distance = 1))
delay = [0.0 0.5; 1.0 0.5; 0.0 0.0]
simulate(model, (; σ = 1.0, delay), [1.0, 1.0, 2.0])

# output

8-element Vector{Float64}:
 1.0
 1.0
 1.0
 2.0
 2.0
 3.0
 4.0
 4.0
```

## `Covariates`

    Covariates(k; max_lag = 0)

The effect of `k` covariates, each with its own weights on lags 0 to
`max_lag`:

```math
y_t = \sum_{j=1}^{k} \sum_{l=0}^{L} \beta_{j,l} x_{j,t-l},
```

where ``L`` is `max_lag`.
The input is a `k × T` matrix of covariates, and the output one series.
It has no noise and no inverse, so on its own it has no likelihood; it
enters a model through [`regress`](@ref).

Parameters: `β`, a `k × (max_lag + 1)` matrix on the real line, lag 0 first.
The history is the last `max_lag` values of each covariate, a `k × max_lag`
matrix.

# Examples

```jldoctest
using ComposableTimeSeries: Covariates, simulate
x = [1.0 2.0 3.0; 0.0 1.0 0.0]
β = [1.0 0.5; 2.0 0.0]
simulate(Covariates(2; max_lag = 1), (; β), nothing; input = x)

# output

3-element Vector{Float64}:
 1.0
 4.5
 4.0
```

## `Cycle`

    Cycle()

A stochastic cycle: a damped rotation of two states with frequency
``\lambda`` and damping ``\rho``, each state with noise of scale ``\sigma``,

```math
\begin{pmatrix} c_t \\ c^*_t \end{pmatrix} = \rho
\begin{pmatrix} \cos\lambda & \sin\lambda \\ -\sin\lambda & \cos\lambda
\end{pmatrix}
\begin{pmatrix} c_{t-1} \\ c^*_{t-1} \end{pmatrix} + \sigma \epsilon_t,
```

with output ``c_t``.
The draws are a `2 × T` matrix and the history a `2 × 1` matrix.

Parameters: `ρ` in ``(0, 1)``, `λ` in ``(0, \pi)`` and `σ` positive.

# Examples

```jldoctest
using ComposableTimeSeries: Cycle, simulate
y = simulate(Cycle(), (ρ = 1.0, λ = π / 2, σ = 1.0), [1.0 0.0; 0.0 0.0])
round.(y) .+ 0.0

# output

2-element Vector{Float64}:
 1.0
 0.0
```

## `Differencing`

    Differencing(d; period = 1)

Differencing of order `d` at lag `period`, with no parameters and no noise.

The forward operator sums its input `d` times at that lag, and the inverse
operator differences its output `d` times:

```math
(1 - B^s)^d y_t = u_t,
```

where ``B`` is the backshift operator and ``s`` the period.
The history is the last `d s` outputs, oldest first, as levels and not
as differences.
The order `d` is at least 0, with `d = 0` passing the input through, and
the period at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: Differencing, simulate
simulate(Differencing(1), (;), nothing; input = [1.0, 2.0, 3.0])

# output

3-element Vector{Float64}:
 1.0
 3.0
 6.0
```

With second differences of zero, a series continues in a straight line.

```jldoctest
using ComposableTimeSeries: Differencing, simulate
simulate(Differencing(2), (;), nothing; input = zeros(3), history = [5.0, 7.0])

# output

3-element Vector{Float64}:
  9.0
 11.0
 13.0
```

## `DummySeasonal`

    DummySeasonal(s)

A dummy seasonal of period `s`, whose last `s` values sum to the noise:

```math
\gamma_t = -\sum_{j=1}^{s-1} \gamma_{t-j} + u_t,
```

where ``u_t`` is the input plus ``\sigma \epsilon_t``.

Parameters: `σ` positive.
The history is the last `s - 1` values.

# Examples

```jldoctest
using ComposableTimeSeries: DummySeasonal, simulate
simulate(DummySeasonal(3), (; σ = 1.0), [1.0, 2.0, 0.0, 0.0])

# output

4-element Vector{Float64}:
  1.0
  1.0
 -2.0
  1.0
```

## `DynamicFactorModel`

    DynamicFactorModel(m, k; p = 1)

A dynamic factor model: `k` latent factors that follow a VAR of order `p`,
loaded onto `m` series, each with noise of its own:

```math
y_t = \Lambda f_t + \sigma \odot \epsilon_t, \qquad
f_t = \sum_{l=1}^{p} \phi_l f_{t-l} + \sigma^f \odot \eta_t.
```

This is `add(factors = loadings(VAR(k, p), k, m), irregular = VAR(m, 0))`.
Its parameters are `factors`, with `φ`, `σ` and `Λ`, and `irregular`, with
an empty `φ` and `σ`.
Draws are named tuples of a `k`-row matrix for the factors and an `m`-row
matrix for the irregular terms.
The model has more noise terms than series, so its likelihood needs a filter.
Fix the factors' `σ`, such as to ones, when fitting; see [`loadings`](@ref).

# Arguments
- `m`: the number of series.
- `k`: the number of factors.

# Keyword Arguments
- `p`: the order of the factors' VAR.

# Examples

```jldoctest
using ComposableTimeSeries: DynamicFactorModel, parameter_space
keys(parameter_space(DynamicFactorModel(5, 2)))

# output

(:factors, :irregular)
```

## `ETS`

    ETS(error, trend, season; period = 0)

An exponential smoothing model in innovations state-space form, with a
single noise term that drives both the output and the states,

```math
y_t = w' x_{t-1} + \epsilon_t, \quad x_t = F x_{t-1} + g \epsilon_t,
```

with ``\epsilon_t \sim N(0, \sigma^2)`` by default.
The state ``x_t`` holds the level ``\ell_t``, the slope ``b_t`` when
there is a trend, and the last ``m`` seasonal terms
``s_t, \dots, s_{t - m + 1}`` when there is a season, with ``m`` equal to
`period`, so that

```math
\begin{aligned}
y_t &= \ell_{t-1} + \phi b_{t-1} + s_{t-m} + \epsilon_t, \\
\ell_t &= \ell_{t-1} + \phi b_{t-1} + \alpha \epsilon_t, \\
b_t &= \phi b_{t-1} + \beta \epsilon_t, \\
s_t &= s_{t-m} + \gamma \epsilon_t.
\end{aligned}
```

The codes follow the ETS naming.
`error` must be `:A`, as only additive errors are supported.
`trend` is `:N` (none), `:A` (additive, ``\phi = 1``) or `:Ad` (damped).
`season` is `:N` (none) or `:A` (additive, with `period` at least 2).

It has an inverse, so `logpdf(model(θ), y)` gives its likelihood.
The draws and output are vectors.
The history is a matrix with a row for each of the level, slope and seasonal
term that the model has, and a column for each of the last `period` steps,
oldest first, or one column without a season.
Only the seasonal term is read from the columns before the last.
The likelihood is conditional on the history, which is zero unless given, so
centre the series or pass a history that starts the level near the first value.
It cannot be replicated.
[`statespace`](@ref) gives its arrays, with the noise as an extra first
state.

Parameters: `α`, then `β` with a trend, `φ` with a damped trend and `γ`
with a season, each in ``(0, 1)``, and `σ` positive.
The usual extra limits, such as ``\beta < \alpha``, are not imposed.

# Arguments
- `error`, `trend`, `season`: the ETS codes above.

# Keyword Arguments
- `period`: the length of the season, given only with a season.

# Examples

```jldoctest
using ComposableTimeSeries: ETS, simulate
simulate(ETS(:A, :A, :N), (α = 0.5, β = 0.5, σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 1.0
 1.5
```

## `GARCH`

    GARCH(p, q)

A generalised autoregressive conditional heteroscedasticity model
(Bollerslev 1986), whose variance follows the past squared residuals and
its own past values:

```math
\sigma^2_t = \omega + \sum_{i=1}^{p} \alpha_i \epsilon^2_{t-i}
    + \sum_{j=1}^{q} \beta_j \sigma^2_{t-j}.
```

As in the Python package `arch`, `p` counts the lags of the squared
residuals and `q` those of the variance.
The block takes the residuals ``\epsilon_t`` as its input and gives the
variance ``\sigma^2_t``: a `Convolution` of the past squared residuals,
then a `Recurrence` on the variance.
[`observe`](@ref) adds the distribution of the residuals, such as
`observe(GARCH(1, 1), (v, θ) -> Normal(0, sqrt(v)))`; its `logpdf` scores
the residuals at the variance they give, and `simulate` and `rand` draw
each residual through the quantile of the observation at a uniform draw,
feeding it into the next variance.

Parameters: `ω`, a vector `α` of length `p` and a vector `β` of length
`q`, all positive.
The usual extra limit for a stationary variance, ``\sum \alpha + \sum
\beta < 1``, is not imposed.
The history is a named tuple `(; input, output)` of the last `p` residuals
and the last `q` variances; zeros by default, so the likelihood is
conditional on these.
The order `p` is at least 1 and `q` at least 0.

# Examples

```jldoctest
using ComposableTimeSeries: GARCH, simulate
θ = (ω = 1.0, α = [0.5], β = [0.25])
simulate(GARCH(1, 1), θ, nothing; input = [2.0, 0.0, 1.0])

# output

3-element Vector{Float64}:
 1.0
 3.25
 1.8125
```

## `HSGP`

    HSGP(kernel; n, shortest, ahead = 0, c = 3 // 2)
    HSGP(kernel; n, m, ahead = 0, c = 3 // 2)
    HSGP(PeriodicKernel(); n, shortest, period, ahead = 0)
    HSGP(density; n, m, ahead = 0, c = 3 // 2)

A Gaussian process over `n` steps in the Hilbert space approximation of
Riutort-Mayol et al. (2023): `m` basis functions of the Laplacian on
``[-L, L]``, weighted by the spectral density of a kernel,

```math
f_t = \sum_{j=1}^m \phi_j(x_t) \sqrt{\sigma^2 S_\ell(\sqrt{\lambda_j})}
\, \beta_j, \quad
\phi_j(x) = \frac{\sin(\sqrt{\lambda_j} (x + L))}{\sqrt{L}}, \quad
\sqrt{\lambda_j} = \frac{\pi j}{2L},
```

with the ``N`` steps, `n` and those left to forecast, `ahead`, centred,
``x_t = t - (N + 1) / 2``, and ``L = c (N - 1) / 2``.
``S_\ell`` is the spectral density of the kernel with length scale ``\ell``,
in steps, so the covariance of ``f`` approaches ``\sigma^2 k_\ell`` as `m`
grows.

The weights ``\beta`` are parameters with standard normal priors, so a
sampler draws the latent path, as for counts through [`observe`](@ref).
The block has no noise and takes no draws: `simulate(block, θ, nothing)`
gives its `n` steps.
[`forecast`](@ref) continues it for up to `ahead` steps, at the same basis
functions and weights.
In place of draws the block takes a number of steps, as in
`forecast(d, y, h, u)`.

[`replicate`](@ref) runs several series, each with its own row of weights, so
``\beta`` is a matrix with a column per basis function.
They share ``\ell`` and ``\sigma``, unless these are vectors with a value for
each series.

Building the block works out its basis.
The last 16 bases are kept and shared, so a model can build its block on each
call at little cost, unless `c` is fitted.

The path has the number type of ``\beta``, so `Float32` weights give a `Float32`
path.
To run on a device, move the operators there with `adapt`, as for any block, and
pass ``\beta`` as an array on the device.
`adapt` also moves the basis of a finished model, which is otherwise converted
and copied on each call: `adapt(CuArray{Float32}, model)` for `Float32` weights
on a CUDA GPU, or `adapt(Array{Float32}, model)` on the CPU.

`density(ξ)` is the spectral density of the kernel at unit length scale and
variance, over ordinary frequency ``\xi``, in cycles per unit of distance:

```math
k(\tau) = \int S(\xi) e^{2 \pi i \xi \tau} \, d\xi,
```

so it integrates to one.
With KernelFunctions.jl loaded, a kernel gives its own density:
`SqExponentialKernel()`, `ExponentialKernel()` (Matérn 1/2),
`Matern32Kernel()` or `Matern52Kernel()`.
`PeriodicKernel()` repeats itself instead, with a cosine and a sine for each
harmonic of its `period` as the basis:

```math
k(\tau) = \sigma^2 \exp\left(-\frac{\sin^2(\pi \tau / P)}{2 \ell^2}\right).
```

Its ``\ell`` has no unit, and is half that of Stan's `gp_periodic_cov`, so halve
a prior or a value that comes from there.
[The KernelFunctions page](@ref extension-kernel-functions) fits counts with
one.

Parameters: the length scale `ℓ` and the standard deviation `σ`, both
positive, and the weights `β`, a vector of `m` real values.

# Arguments
- `density`: a function from a frequency to the spectral density there, or a
  `kernel` from KernelFunctions.jl with unit length scale and variance.
  A function can capture numbers, or a struct of them, but Enzyme.jl refuses
  one that captures a constant vector.

# Keyword Arguments
- `n`: the number of steps.
- `shortest`: the shortest length scale `ℓ` to allow for, such as a low quantile
  of its prior.
  It sets the number of basis functions, by the rule of Riutort-Mayol et al. for
  each kernel: ``1.75 L / \ell`` for a squared exponential, ``2.65 L / \ell``
  for a Matérn 5/2 and ``3.42 L / \ell`` for a Matérn 3/2.
  They give none for a Matérn 1/2 or a density of your own, which need `m`.
- `m`: the number of basis functions, in place of `shortest`.
  More of them allow for shorter length scales, and take longer to fit.
- `ahead`: the most steps to forecast after them.
- `c`: the boundary factor; the basis covers ``c`` times the half range of
  the steps.
  A float such as `1.5` is treated as a value that may be fitted, and costs more
  when the block is built inside a model, so write `3 // 2` for a fixed one.
  A fitted `c` needs `m`.
  Long length scales need a larger one: Riutort-Mayol et al. advise at least
  1.2, and at least ``3.2 \ell / S`` for a squared exponential kernel,
  ``4.1 \ell / S`` for a Matérn 5/2 and ``4.5 \ell / S`` for a Matérn 3/2, where
  ``S = (N - 1) / 2``.
- `period`: the steps after which a periodic kernel repeats itself, a whole
  number or a fraction such as `1461 // 4`.
  It has a constant and two basis functions for each harmonic, and `shortest`
  gives ``1.86 / \ell`` harmonics.
  Below an ``\ell`` of 0.05 the size of each harmonic is approximate, to about
  1%, as the curve needs far more of them there.

# Examples

```jldoctest
using ComposableTimeSeries: HSGP, simulate
using KernelFunctions: Matern32Kernel
block = HSGP(Matern32Kernel(); m = 10, n = 5)
f = simulate(block, (ℓ = 2.0, σ = 1.0, β = zeros(10)), nothing)
f == zeros(5)

# output

true
```

A density of your own, here that of the squared exponential kernel:

```jldoctest
using ComposableTimeSeries: HSGP, simulate
using KernelFunctions: SqExponentialKernel
θ = (ℓ = 2.0, σ = 1.0, β = [1.0, -0.5, 0.2])
own = HSGP(ξ -> sqrt(2π) * exp(-2π^2 * ξ^2); m = 3, n = 5)
theirs = HSGP(SqExponentialKernel(); m = 3, n = 5)
simulate(own, θ, nothing) ≈ simulate(theirs, θ, nothing)

# output

true
```

## `INGARCH`

    INGARCH(p, q; loglinear = false)

An integer-valued GARCH model of counts (Ferland, Latour and Oraichi 2006),
whose mean follows the past counts and its own past values:

```math
\lambda_t = \omega + \sum_{i=1}^{p} \alpha_i y_{t-i}
    + \sum_{j=1}^{q} \beta_j \lambda_{t-j}.
```

With `loglinear = true` it is the log-linear form (Fokianos and Tjøstheim
2011), on the log of the mean and the log of one plus the counts:

```math
\nu_t = \omega + \sum_{i=1}^{p} \alpha_i \log(1 + y_{t-i})
    + \sum_{j=1}^{q} \beta_j \nu_{t-j}, \qquad \lambda_t = e^{\nu_t}.
```

The block takes the observed counts as its input and gives the mean
``\lambda_t``: a `Convolution` of the past counts, then a `Recurrence` on
the mean.
[`observe`](@ref) adds the distribution of the counts, such as
`observe(INGARCH(1, 1), (λ, θ) -> Poisson(λ))`; its `logpdf` scores the
counts at the mean they give, and `simulate` and `rand` draw each count
through the quantile of the observation at a uniform draw, feeding it into
the next mean.
The draws are not differentiable in the parameters.

Parameters: `ω`, a vector `α` of length `p` and a vector `β` of length
`q`, all positive, or all on the real line with `loglinear = true`.
The usual extra limit for a stationary mean, ``\sum \alpha + \sum \beta <
1``, is not imposed.
The history is a named tuple `(; input, output)` of the last `p` counts
and the last `q` values of the recurrence, ``\lambda`` or ``\nu``; zeros
by default, so the likelihood is conditional on these.
The order `p` is at least 1 and `q` at least 0.

# Examples

```jldoctest
using ComposableTimeSeries: INGARCH, simulate
θ = (ω = 1.0, α = [0.5], β = [0.25])
simulate(INGARCH(1, 1), θ, nothing; input = [2.0, 0.0, 4.0])

# output

3-element Vector{Float64}:
 1.0
 2.25
 1.5625
```

## `IntegratedRandomWalk`

    IntegratedRandomWalk(k)

An integrated random walk of order `k`: `k` states, each the running sum
of the next, with noise on the last,

```math
x_{i,t} = x_{i,t-1} + x_{i+1,t-1}, \quad i < k, \qquad
x_{k,t} = x_{k,t-1} + \sigma \epsilon_t,
```

with output ``x_{1,t}``.
Order 1 is a random walk, and order 2 is the discrete prior of a cubic
smoothing spline.
The draws are a `1 × T` matrix; the history is the states before the
first step, a `k × 1` matrix.
Its likelihood needs a filter.

Parameters: `σ` positive.

# Arguments
- `k`: the order, at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: IntegratedRandomWalk, simulate
simulate(IntegratedRandomWalk(2), (; σ = 1.0), [1.0 0.0 0.0 0.0])

# output

4-element Vector{Float64}:
 0.0
 1.0
 2.0
 3.0
```

## `LocalLevelModel`

    LocalLevelModel()

A local level model: a random walk level plus irregular noise,
`add(level = RandomWalk(), irregular = WhiteNoise())`.

Parameters: `level = (; σ)` and `irregular = (; σ)`.

# Examples

```jldoctest
using ComposableTimeSeries: LocalLevelModel, parameter_space
keys(parameter_space(LocalLevelModel()))

# output

(:level, :irregular)
```

## `LocalLinearTrendModel`

    LocalLinearTrendModel(; damped = false)

A local linear trend model: a [`LocalTrend`](@ref) plus irregular noise,
`add(trend = LocalTrend(; damped), irregular = WhiteNoise())`.

Parameters: `trend = (; σ_level, σ_slope)`, with `φ` when damped, and
`irregular = (; σ)`.

# Keyword Arguments
- `damped`: whether the slope shrinks towards zero at each step.

# Examples

```jldoctest
using ComposableTimeSeries: LocalLinearTrendModel, parameter_space
keys(parameter_space(LocalLinearTrendModel(; damped = true)))

# output

(:trend, :irregular)
```

## `LocalTrend`

    LocalTrend(; damped = false)

A local linear trend: a level and a slope, each with its own noise,

```math
\mu_t = \mu_{t-1} + \beta_{t-1} + \sigma_\mu \epsilon_{1,t}, \quad
\beta_t = \phi \beta_{t-1} + \sigma_\beta \epsilon_{2,t},
```

with output ``\mu_t``, and ``\phi = 1`` unless `damped = true`.
The draws are a `2 × T` matrix, level first; the history is the level and
slope before the first step, a `2 × 1` matrix.
It has no inverse, so its likelihood needs a filter.

Parameters: `σ_level` and `σ_slope` positive, and with damping `φ` in
``(0, 1)``.

# Keyword Arguments
- `damped`: whether the slope shrinks towards zero at each step.

# Examples

```jldoctest
using ComposableTimeSeries: LocalTrend, simulate
ε = [0.0 0.0 0.0; 1.0 0.0 0.0]
simulate(LocalTrend(), (σ_level = 1.0, σ_slope = 1.0), ε)

# output

3-element Vector{Float64}:
 0.0
 1.0
 2.0
```

## `MA`

    MA(q; noise = true, invertible = false)

A moving average of order `q`:

```math
y_t = u_t + \sum_{l=1}^{q} \theta_l u_{t-l},
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `θ`, a vector of length `q` on the real line, and, with noise,
`σ` positive.
With `invertible = true`, `θ` is mapped from unconstrained values through
partial autocorrelations, as for a stationary [`AR`](@ref) with the sign
flipped, so every value gives an invertible moving average; by default `θ`
is unbounded.
With InferenceAdapters.jl, a prior on `θ` is then one on each of these,
as for a stationary autoregression.
For coefficients that change over time, pass `θ` as a matrix with `q` rows
and a column for each step.
The history is the last `q` values of ``u``, so standard draws from before
the first step are multiplied by `σ` first.
The order `q` is at least 0; with `q = 0` the input passes through.

# Examples

```jldoctest
using ComposableTimeSeries: MA, simulate
simulate(MA(1), (θ = [0.5], σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 0.5
 0.0
```

## `Mean`

    Mean()

A mean added to the series: ``y_t = \mu + x_t`` for the input ``x``.

It has no noise, so it follows another block in a [`chain`](@ref), as
`chain(AR(1), Mean())`.
[`ARIMA`](@ref) and [`SARIMA`](@ref) take `mean = true` for one.

Parameter: `μ`, on the real line.

# Examples

```jldoctest
using ComposableTimeSeries: AR, Mean, chain, simulate
model = chain(AR(1), Mean())
simulate(model, (φ = [0.5], σ = 1.0, μ = 10.0), [1.0, 0.0])

# output

2-element Vector{Float64}:
 11.0
 10.5
```

## `RandomWalk`

    RandomWalk()

A random walk:

```math
y_t = y_{t-1} + u_t,
```

where ``u_t`` is the input plus ``\sigma \epsilon_t``.

Parameters: `σ` positive.
The history is the last output.

# Examples

```jldoctest
using ComposableTimeSeries: RandomWalk, simulate
simulate(RandomWalk(), (; σ = 2.0), [1.0, -1.0]; history = [5.0])

# output

2-element Vector{Float64}:
 7.0
 5.0
```

## `SARIMA`

    SARIMA((p, d, q), (P, D, Q), s; mean = false, stationary = false,
        invertible = false)

A seasonal ARIMA model with period `s`:

```math
\phi(B) \Phi(B^s) (1 - B)^d (1 - B^s)^D y_t =
    \theta(B) \Theta(B^s) \sigma \epsilon_t.
```

This is `chain(MA(q), SeasonalMA(Q, s; noise = false),
AR(p; noise = false), SeasonalAR(P, s; noise = false), Differencing(d),
Differencing(D; period = s))`.

With `mean = true` a [`Mean`](@ref) comes before the differencing, as for
[`ARIMA`](@ref), so `μ` is the mean of the differenced series.

Parameters: `θ`, `σ`, `Θ`, `φ` and `Φ`, and `μ` with `mean`.

# Arguments
- `(p, d, q)`: the non-seasonal orders.
- `(P, D, Q)`: the seasonal orders.
- `s`: the period.

# Keyword Arguments
- `mean`: whether to fit a mean `μ`.
- `stationary`: whether to keep both autoregressions in their
  stationary regions, as for [`AR`](@ref).
- `invertible`: whether to keep both moving averages in their
  invertible regions, as for [`MA`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: SARIMA, parameter_space
keys(parameter_space(SARIMA((1, 0, 1), (1, 1, 0), 12)))

# output

(:θ, :σ, :Θ, :φ, :Φ)
```

## `SeasonalAR`

    SeasonalAR(P, s; noise = true, stationary = false)

A seasonal autoregression of order `P` and period `s`:

```math
y_t = \sum_{k=1}^{P} \Phi_k y_{t-ks} + u_t,
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `Φ`, a vector of length `P` on the real line, and, with noise,
`σ` positive.
`stationary = true` keeps `Φ` in the stationary region, as for [`AR`](@ref).
The history is the last `P s` outputs.
The order `P` is at least 0 and the period `s` at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalAR, simulate
simulate(SeasonalAR(1, 2), (Φ = [0.5], σ = 1.0), [1.0, 1.0, 0.0, 0.0])

# output

4-element Vector{Float64}:
 1.0
 1.0
 0.5
 0.5
```

## `SeasonalMA`

    SeasonalMA(Q, s; noise = true, invertible = false)

A seasonal moving average of order `Q` and period `s`:

```math
y_t = u_t + \sum_{k=1}^{Q} \Theta_k u_{t-ks},
```

where ``u_t`` is the input plus, with `noise = true`, ``\sigma \epsilon_t``.

Parameters: `Θ`, a vector of length `Q` on the real line, and, with noise,
`σ` positive.
`invertible = true` keeps `Θ` in the invertible region, as for [`MA`](@ref).
The history is the last `Q s` values of ``u``.
The order `Q` is at least 0 and the period `s` at least 1.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalMA, simulate
simulate(SeasonalMA(1, 2), (Θ = [0.5], σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 0.0
 0.5
```

## `SeasonalVAR`

    SeasonalVAR(m, P, s; noise = true)

A seasonal vector autoregression of order `P` and period `s` over `m`
series:

```math
y_t = \sum_{k=1}^{P} \Phi_k y_{t-ks} + u_t,
```

where ``\Phi_k`` is the ``m \times m`` coupling at lag ``k s`` and ``u_t``
is the input plus, with `noise = true`, ``\sigma \odot \epsilon_t``.

Parameters: `Φ`, an `m × m × P` array on the real line, and, with noise,
`σ`, a positive vector with one scale per series.
The history is the last `P s` outputs, oldest first.
Matrices and noise are as for [`VAR`](@ref).

# Arguments
- `m`: the number of series.
- `P`: the order.
- `s`: the period.

# Keyword Arguments
- `noise`: whether the block adds its own noise.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalVAR, simulate
Φ = reshape([0.5 0.0; 0.0 0.5], 2, 2, 1)
ε = [1.0 0.0 0.0; 1.0 0.0 0.0]
simulate(SeasonalVAR(2, 1, 2), (; Φ, σ = [1.0, 1.0]), ε)

# output

2×3 Matrix{Float64}:
 1.0  0.0  0.5
 1.0  0.0  0.5
```

## `SeasonalVMA`

    SeasonalVMA(m, Q, s; noise = true)

A seasonal vector moving average of order `Q` and period `s` over `m`
series:

```math
y_t = u_t + \sum_{k=1}^{Q} \Theta_k u_{t-ks},
```

where ``\Theta_k`` is the ``m \times m`` coupling at lag ``k s`` and
``u_t`` is the input plus, with `noise = true`, ``\sigma \odot \epsilon_t``.

Parameters: `Θ`, an `m × m × Q` array on the real line, and, with noise,
`σ`, a positive vector with one scale per series.
The history is the last `Q s` values of ``u``, oldest first.
Matrices and noise are as for [`VAR`](@ref).

# Arguments
- `m`: the number of series.
- `Q`: the order.
- `s`: the period.

# Keyword Arguments
- `noise`: whether the block adds its own noise.

# Examples

```jldoctest
using ComposableTimeSeries: SeasonalVMA, simulate
Θ = reshape([0.5 0.0; 0.0 0.5], 2, 2, 1)
ε = [1.0 0.0 0.0; 1.0 0.0 0.0]
simulate(SeasonalVMA(2, 1, 2), (; Θ, σ = [1.0, 1.0]), ε)

# output

2×3 Matrix{Float64}:
 1.0  0.0  0.5
 1.0  0.0  0.5
```

## `Spline`

    Spline(n; every, degree = 3)
    Spline(n; knots, degree = 3)

A smooth curve over `n` steps from a few coefficients, a B-spline.

It follows the block that makes the coefficients in a [`chain`](@ref), so that
block takes a draw for each coefficient and not for each step:

- `chain(RandomWalk(), Spline(84; every = 7))` is a curve whose coefficients
  follow a random walk.
- `chain(RandomWalk(), Spline(84; every = 7), Differencing(1))` has a curve for
  the change at each step.
- `chain(WhiteNoise(), Differencing(1), Spline(84; knots))` takes a vector for
  `σ`, so the steps of the walk can be smaller where the knots are closer.

With `degree = 0` it holds each coefficient for `every` steps, so
`chain(RandomWalk(), Spline(84; every = 7, degree = 0))` is a random walk that
moves once a week.

There are `degree + 1` coefficients more than knots between the first and last
steps, or between the ends of the curve where `knots` puts them further out.
With `degree = 1` or more the curve starts at the first coefficient.
It has no parameters, no noise and no inverse, so a model with one has no
likelihood of its own.
Score observations of it with [`observe`](@ref).
Its basis is worked out once and kept, so a model can build the block on each
call.

# Arguments
- `n`: the number of steps.

# Keyword Arguments
- `every`: the gap between knots, in steps from the first.
  The knots go on past the last step with the same gap, so the last step moves
  as much as the ones before it, and more steps leave the earlier ones as they
  are.
  The first step moves more than the others, about 3.5 times as much for a cubic
  over a random walk with `every = 7`.
  To avoid that give `knots` that start well before the first step, such as
  `-20:7:120` for 100 steps.
- `knots`: the knots themselves, in place of `every`: increasing steps, which
  need not be whole.
  Knots that are closer together let the curve change faster there.
  The first and last coefficients are the values at the ends of the curve.
  The curve starts at the first step and ends at the last one, unless the first
  of `knots` is before that or the last is after it.
  The curve then starts or ends there, and the steps show the part of it that
  they cover.
- `degree`: the degree of the curve between knots, 3 for a cubic.

# Examples

```jldoctest
using ComposableTimeSeries: RandomWalk, Spline, chain, simulate
weekly = chain(RandomWalk(), Spline(6; every = 3, degree = 0))
simulate(weekly, (; σ = 1.0), [1.0, 2.0])

# output

6-element Vector{Float64}:
 1.0
 1.0
 1.0
 3.0
 3.0
 3.0
```

## `StateSpaceGP`

    StateSpaceGP(kernel)

A Gaussian process with a Matérn kernel at unit steps, in its exact
state-space form (Hartikainen and Särkkä 2010), so a Kalman filter scores
it at a cost linear in the series length.

The state holds the process and its first ``p - 1`` derivatives, with
``p = \nu + 1/2``, and the output is the process.
Each step multiplies the state by ``A = e^{F / \ell}`` and adds noise of
covariance ``P_\infty - A P_\infty A^\top``, where ``F`` is the drift of
the kernel's stochastic differential equation at unit length scale and
``P_\infty`` the stationary covariance, so a state drawn from
``P_\infty`` stays stationary.
The draws are a ``p \times T`` matrix and the history the state before the
first step.
Its likelihood needs a filter, which starts from ``P_\infty``.
For counts, where the latent path is sampled, see [`HSGP`](@ref).

It needs TemporalGPs.jl and KernelFunctions.jl to be loaded, and takes
`Matern12Kernel()`, `Matern32Kernel()` or `Matern52Kernel()`, whose drifts
and stationary covariances come from TemporalGPs.jl.
[The TemporalGPs page](@ref extension-temporal-gps) fits one to a series.

Parameters: `σ`, the marginal standard deviation, and `ℓ`, the length
scale in steps, both positive.

# Arguments
- `kernel`: a Matérn KernelFunctions.jl kernel with unit length scale and
  variance.

# Examples

```jldoctest
using ComposableTimeSeries: StateSpaceGP, statespace
using KernelFunctions: Matern12Kernel
using TemporalGPs: TemporalGPs
ss = statespace(StateSpaceGP(Matern12Kernel()), (σ = 1.0, ℓ = 2.0))
ss.T[1, 1] ≈ exp(-1 / 2)

# output

true
```

## `StochasticVolatility`

    StochasticVolatility(p = 1)

A stochastic volatility model (Kim, Shephard and Chib 1998), whose log
variance follows an autoregression:

```math
y_t = \tau e^{h_t / 2} \epsilon_t, \qquad
h_t = \sum_{l=1}^{p} \phi_l h_{t-l} + \sigma \eta_t,
```

with ``\epsilon_t`` and ``\eta_t`` standard normal.
It is `observe(link(AR(p), exp), obs)`, with `obs` the normal distribution
of ``y_t`` given the variance ``e^{h_t}``, so `logpdf` of the model bound
to latent draws, `model(θ; latent = η)`, scores the series given ``h``.

Parameters: those of [`AR`](@ref), `φ` and `σ`, and the scale `τ`,
positive.

# Examples

```jldoctest
using ComposableTimeSeries: StochasticVolatility, parameter_space
keys(parameter_space(StochasticVolatility()))

# output

(:φ, :σ, :τ)
```

## `TrigSeasonal`

    TrigSeasonal(s; harmonics = 1:(s ÷ 2))

A trigonometric seasonal of period `s`: one stochastic rotation for each
harmonic ``j`` at frequency ``\lambda_j = 2 \pi j / s``, and output the sum of
the first state of each.
The noise of a harmonic lets its size and timing change, and with a scale of
zero it repeats exactly.

A few harmonics describe a smooth pattern over a long period with few states,
such as `harmonics = 1:3` for a year of daily values.
Each has two states, or one for the harmonic `s / 2`.
The period can be any number of at least 2, such as 365.25, and one that is not
whole needs `harmonics`.

The draws are a matrix with a row per state and the history a matrix with one
column.

Parameters: `σ` positive.
The scale can be a vector with a value for each harmonic, in the order of
`harmonics`.

# Arguments
- `s`: the seasonal period.

# Keyword Arguments
- `harmonics`: the harmonics to include, each from 1 to `s / 2`.

# Examples

```jldoctest
using ComposableTimeSeries: TrigSeasonal, simulate
y = simulate(TrigSeasonal(4), (; σ = 1.0), [1.0 0.0 0.0 0.0; zeros(2, 4)])
round.(y; digits = 12) .+ 0.0

# output

4-element Vector{Float64}:
  1.0
  0.0
 -1.0
  0.0
```

Two harmonics of a year of days, with a scale each:

```jldoctest
using ComposableTimeSeries: TrigSeasonal, simulate
year = TrigSeasonal(365.25; harmonics = 1:2)
size(simulate(year, (; σ = [0.1, 0.02]), randn(4, 730)))

# output

(730,)
```

## `VAR`

    VAR(m, p; noise = true)

A vector autoregression of order `p` over `m` series:

```math
y_t = \sum_{l=1}^{p} \phi_l y_{t-l} + u_t,
```

where ``y_t`` holds the `m` series at step ``t``, ``\phi_l`` is the
``m \times m`` coupling at lag ``l`` and ``u_t`` is the input plus, with
`noise = true`, ``\sigma \odot \epsilon_t``.

Draws, inputs, outputs and history are matrices with one row per series.
Parameters: `φ`, an `m × m × p` array on the real line with `φ[i, j, l]`
the effect of series `j` at lag `l` on series `i`, and, with noise, `σ`, a
positive vector with one scale per series.
The history is the last `p` outputs, oldest first.
The noise is normal and independent across series; [`correlate`](@ref) makes it
correlated, and `noise` takes another distribution over the series.

# Arguments
- `m`: the number of series.
- `p`: the order.

# Keyword Arguments
- `noise`: whether the block adds its own noise.

# Examples

```jldoctest
using ComposableTimeSeries: VAR, simulate
φ = reshape([0.5 0.2; 0.0 0.5], 2, 2, 1)
simulate(VAR(2, 1), (; φ, σ = [1.0, 1.0]), [1.0 0.0; 1.0 0.0])

# output

2×2 Matrix{Float64}:
 1.0  0.7
 1.0  0.5
```

## `VARIMA`

    VARIMA(m, p, d, q)

A vector ARIMA model over `m` series:

```math
\phi(B) (1 - B)^d y_t = \theta(B) (\sigma \odot \epsilon_t).
```

This is `chain(VMA(m, q), VAR(m, p; noise = false), Differencing(d))`.

Parameters: `θ`, `σ` and `φ`, as for [`VSARIMA`](@ref).

# Arguments
- `m`: the number of series.
- `p`, `d`, `q`: the orders.

# Examples

```jldoctest
using ComposableTimeSeries: VARIMA, parameter_space
keys(parameter_space(VARIMA(2, 1, 1, 1)))

# output

(:θ, :σ, :φ)
```

## `VMA`

    VMA(m, q; noise = true)

A vector moving average of order `q` over `m` series:

```math
y_t = u_t + \sum_{l=1}^{q} \theta_l u_{t-l},
```

where ``\theta_l`` is the ``m \times m`` coupling at lag ``l`` and ``u_t``
is the input plus, with `noise = true`, ``\sigma \odot \epsilon_t``.

Parameters: `θ`, an `m × m × q` array on the real line with `θ[i, j, l]`
the effect of the input of series `j` at lag `l` on series `i`, and, with
noise, `σ`, a positive vector with one scale per series.
The history is the last `q` values of ``u``, oldest first.
Matrices and noise are as for [`VAR`](@ref).

# Arguments
- `m`: the number of series.
- `q`: the order.

# Keyword Arguments
- `noise`: whether the block adds its own noise.

# Examples

```jldoctest
using ComposableTimeSeries: VMA, simulate
θ = reshape([0.5 0.2; 0.0 0.5], 2, 2, 1)
simulate(VMA(2, 1), (; θ, σ = [1.0, 1.0]), [1.0 0.0; 1.0 0.0])

# output

2×2 Matrix{Float64}:
 1.0  0.7
 1.0  0.5
```

## `VSARIMA`

    VSARIMA(m, (p, d, q), (P, D, Q), s)

A seasonal vector ARIMA model over `m` series with period `s`:

```math
\phi(B) \Phi(B^s) (1 - B)^d (1 - B^s)^D y_t =
    \theta(B) \Theta(B^s) (\sigma \odot \epsilon_t),
```

where each lag polynomial has ``m \times m`` couplings as coefficients and
each series is differenced on its own.

This is `chain(VMA(m, q), SeasonalVMA(m, Q, s; noise = false),
VAR(m, p; noise = false), SeasonalVAR(m, P, s; noise = false),
Differencing(d), Differencing(D; period = s))`.

Parameters: `θ`, `σ`, `Θ`, `φ` and `Φ`, as for [`SARIMA`](@ref) but with an
`m × m` coupling per lag and one scale per series.

# Arguments
- `m`: the number of series.
- `(p, d, q)`: the non-seasonal orders.
- `(P, D, Q)`: the seasonal orders.
- `s`: the period.

# Examples

```jldoctest
using ComposableTimeSeries: VSARIMA, parameter_space
keys(parameter_space(VSARIMA(2, (1, 0, 1), (1, 1, 0), 12)))

# output

(:θ, :σ, :Θ, :φ, :Φ)
```

## `WhiteNoise`

    WhiteNoise()

Independent noise, ``y_t = u_t + \sigma \epsilon_t``, for the irregular
term of a structural model.

Parameters: `σ` positive, one number or a vector with one value per step.
For several series, with [`replicate`](@ref), a vector has one value per series.
A model with a value per step is scored by a filter, as [the GeneralisedFilters
page](@ref extension-generalised-filters) shows.
It keeps no history.

# Examples

```jldoctest
using ComposableTimeSeries: WhiteNoise, simulate
simulate(WhiteNoise(), (; σ = 2.0), [1.0, -1.0])

# output

2-element Vector{Float64}:
  2.0
 -2.0
```

## `add`

    add(; blocks...)

The sum of named blocks, each run on the same input with its own noise.

Its parameters, draws and history are named tuples with one entry per
block, keyed by the block names.
The draws are `nothing` when no block takes any, as for two [`HSGP`](@ref)s.
A sum has no inverse, so [`innovations`](@ref) raises an error for it and its
likelihood needs a filter.

# Keyword Arguments
- `blocks`: the blocks, each under its own name.

# Examples

```jldoctest
using ComposableTimeSeries: add, RandomWalk, AR, simulate
m = add(level = RandomWalk(), cycle = AR(1))
θ = (level = (; σ = 1.0), cycle = (φ = [0.5], σ = 1.0))
simulate(m, θ, (level = [1.0, 0.0], cycle = [1.0, 0.0]))

# output

2-element Vector{Float64}:
 2.0
 1.5
```

## `blocks`

    blocks(model)

The blocks of `model` in the order they run, as a tuple.

A [`chain`](@ref), such as [`ARIMA`](@ref), gives the blocks it was built
from, with those of a chain inside it in their place.
A [`replicate`](@ref) model gives the blocks that each series runs.
Any other model is a single block, including a sum or a regression.

[`parameter_space`](@ref) and [`nhistory`](@ref) of each block give its
parameters and the number of values it starts from, and the history of a chain
of single blocks is a tuple in the same order.

# Arguments
- `model`: the model.

# Examples

```jldoctest
using ComposableTimeSeries: ARIMA, blocks, nhistory, parameter_space
bs = blocks(ARIMA(2, 1, 1))
map(b -> (keys(parameter_space(b)), nhistory(b)), bs)

# output

(((:θ, :σ), 1), ((:φ,), 2), ((), 1))
```

## `build`

    build(block, θ)

The ComposableRecurrences operators of `block` for parameter values `θ`, as
a named tuple of `forward` (input to output) and `inverse` (output to
input).

# Arguments
- `block`: the block.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameter_space`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: AR, build
keys(build(AR(1), (φ = [0.5], σ = 1.0)))

# output

(:forward, :inverse)
```

## `chain`

    chain(blocks...)

The blocks in series: each block's output is the next block's input.

Only the first block may have noise, so the chain is again a block whose
noise enters at the start.
Its parameters are those of its blocks, merged into one named tuple; two
blocks with a parameter of the same name raise an error.
Its history is a tuple with one history per block, each as for that block.
A block that starts from no past values, such as a link, can be left out, and
the history of a single block that does can be given alone.

The first block can be a sum from [`add`](@ref), as for a function of two
curves, and its parameters keep the names of its blocks.
Such a chain can be simulated, and observations of it scored with
[`observe`](@ref), but a series from it has no density.

# Arguments
- `blocks`: the blocks, first to last.

# Examples

```jldoctest
using ComposableTimeSeries: chain, MA, AR, Differencing, parameter_space
keys(parameter_space(chain(MA(1), AR(1; noise = false), Differencing(1))))

# output

(:θ, :σ, :φ)
```

## `changepoint_timing`

    changepoint_timing(changepoints; concentration = 1)

The prior for the `delay` of a [`Changepoints`](@ref), a `Dirichlet`
distribution for each window.

A change is as likely to pass its half way point at one step of its window as at
any other, where equal weights would put that near the middle.
After the first window the prior allows for the delay that `min_distance` adds,
so it favours the early steps.
When `min_distance` is `every`, a change is never earlier in its window than the
one before, so later windows tend to change late, and the prior is that for a
`min_distance` of one step less.

A formula, `to_wren` and `to_turing` use this prior unless they are given
another for `delay`.
In a model of your own, build it once outside the model and pass it in.

# Arguments
- `changepoints`: the block, on its own.

# Keyword Arguments
- `concentration`: the mean of the `Dirichlet` parameters.
  A small one gives sudden changes and can be hard to sample.
  A large one splits each change between the first and last steps of its window,
  as only that leaves every step the same chance.

The method is that of EpiSewer by Adrian Lison and colleagues, used under its
MIT licence.

# Examples

```jldoctest
using ComposableTimeSeries: Changepoints, changepoint_timing
using Distributions: mean
prior = changepoint_timing(Changepoints(11; every = 5, min_distance = 3))
round.(mean(prior); digits = 2)

# output

5×2 Matrix{Float64}:
 0.33  0.41
 0.12  0.09
 0.1   0.05
 0.12  0.12
 0.33  0.33
```

For more sudden changes in a part of a larger model:

```julia
steps = Changepoints(84)
delay = changepoint_timing(steps; concentration = 0.2)
part = to_wren(
    chain(RandomWalk(), steps); length = 84,
    priors = (; σ = Exponential(0.2), delay)
)
```

## `correlate`

    correlate(block)
    correlate(correlation, block; parameters)

`block` with noise that is correlated between its rows at each step.

The rows are the series of a [`VAR`](@ref) or of a [`replicate`](@ref) model,
or the states of a block such as [`LocalTrend`](@ref).
The noise of a step is ``\sigma \odot L \epsilon_t``, where ``L L^\top`` is the
correlation matrix and ``\sigma`` the noise scales of `block`, so its covariance
is that of the correlation at those scales.
It has the same effect on [`simulate`](@ref), `logpdf` and, for a block with a
state-space form, the Kalman filter.

`correlation` is a function of the parameter values that gives the correlation
matrix, for series that are related in a known way, such as by distance.
Without it every pair has a correlation of its own.
Its parameter is then `U`, the upper triangular factor of the correlation
matrix, as `cholesky(Ω).U` gives.
Its prior is an `LKJCholesky`, or one on the partial correlations in (-1, 1),
which for two series is the correlation itself.

A sum is not a `block` here, as each of its parts has draws of its own:
correlate the parts.
A block without noise cannot be correlated, nor can a single series.
A model with correlated noise takes no `noise` law when it is given its values,
as the law would replace the correlation.

# Arguments
- `correlation`: a function of the named tuple of parameter values that returns
  the correlation matrix.
- `block`: the block.

# Keyword Arguments
- `parameters`: a named tuple of transformations for the parameters that
  `correlation` reads and `block` does not have.

# Examples

Three series whose noise is more alike the closer they are:

```jldoctest
using ComposableTimeSeries: AR, correlate, replicate, simulate
using TransformVariables: asℝ₊
distance = [abs(i - j) for i in 1:3, j in 1:3]
near = correlate(
    θ -> exp.(-distance ./ θ.ℓ), replicate(AR(1), 3);
    parameters = (; ℓ = asℝ₊)
)
θ = (φ = [0.5], σ = 1.0, ℓ = 2.0)
round.(simulate(near, θ, [1.0 0.0; 0.0 0.0; 0.0 0.0]); digits = 2)

# output

3×2 Matrix{Float64}:
 1.0   0.5
 0.61  0.3
 0.37  0.18
```

## `custom`

    custom(forward; parameter_space, nhistory, inverse = nothing, noise = true)

A block from a user's own ComposableRecurrences operators.

`forward(θ)` returns the operator from the input to the output, and
`inverse(θ)`, if given, the operator back.
Each is a `Recurrence` or a `Convolution`, so a user-written operator
joins a model this way.
The inverse must undo the forward operator from the same history.
Without an inverse, [`innovations`](@ref) and `logpdf` raise an error.
To add a block as a new type instead, implement the
[`AbstractBlock`](@ref) interface.

# Arguments
- `forward`: a function from the parameter values to the forward operator.

# Keyword Arguments
- `parameter_space`: a named tuple of TransformVariables transformations; with
  noise it includes `σ`, the scale of the noise.
- `nhistory`: the number of past values the operators start from.
- `inverse`: a function from the parameter values to the inverse operator,
  or `nothing`.
- `noise`: whether the block adds `σ` times a standard draw to its input.

# Examples

```jldoctest
using ComposableTimeSeries: custom, simulate
using ComposableRecurrences: Recurrence
using TransformVariables: as, asℝ, asℝ₊
ar = custom(
    θ -> Recurrence(θ.φ); parameter_space = (φ = as(Vector, asℝ, 1), σ = asℝ₊),
    nhistory = 1
)
simulate(ar, (φ = [0.5], σ = 1.0), [1.0, 0.0])

# output

2-element Vector{Float64}:
 1.0
 0.5
```

## `forecast`

    forecast(d, y, ε; input = nothing, ε0 = nothing)

The steps after the series `y` under the bound model `d`, driven by the
standard draws `ε`.

The last values of `y`, or for a moving average its last innovations, give the
model's state at the end of `y`, and the forecast continues from that state.
A model with coefficients that change over time raises an error, as its
coefficients end with `y`.
Draws of zero give the forecast without further noise; draws from the
noise model divided by [`noise_scale`](@ref) give a sample path.

A model bound to a filter, `model(θ; filter = KalmanFilter())` with
GeneralisedFilters.jl loaded, starts from its filtered state at the end of
`y`, ``\mu + L \epsilon_0`` with ``L L^\top`` its covariance, and steps its
[`statespace`](@ref) form.
Its draws `ε` are a matrix with one row per noise term of that form, and
standard normal `ε` and `ε0` give draws from the forecast distribution.
A noise scale with one value per step covers the steps of `y` and those ahead.

# Arguments
- `d`: a model bound to its parameter values, `model(θ; ...)`.
- `y`: the observed series, as for `logpdf(d, y)`.
- `ε`: the standard draws for the steps ahead, as for [`simulate`](@ref).

# Keyword Arguments
- `input`: the input for the steps ahead, such as covariates, or
  `nothing`.
- `ε0`: for a model bound to a filter, standard draws for the filtered
  state, one per state; zeros, the filtered mean, when `nothing`.

# Examples

```jldoctest
using ComposableTimeSeries: AR, forecast
d = AR(1)((φ = [0.5], σ = 1.0))
forecast(d, [1.0, 2.0], zeros(2))

# output

2-element Vector{Float64}:
 1.0
 0.5
```

    forecast(d, y, ε, u; input = nothing)

The observations after `y` under the bound observed model `d`, from the
latent draws `ε` and the uniform draws `u`.

The latent draws bound to `d` give the state of the observed block at the
end of `y`, and the block continues from it with `ε`.
A feedback block, such as [`INGARCH`](@ref), takes its state from `y`
itself and continues with `ε = nothing`, each draw fed into the next mean.
Each step's observation is the quantile of its observation distribution at
that step's uniform draw, as for `simulate(observed, θ, ε, u)`.

# Arguments
- `d`: an observed model bound to its parameter values and latent draws,
  `observed(θ; latent)`.
- `y`: the observations, as for `logpdf(d, y)`.
- `ε`: the standard draws of the observed block for the steps ahead.
- `u`: one uniform draw in ``(0, 1)`` per step ahead.

# Keyword Arguments
- `input`: the input for the steps ahead, or `nothing`.

# Examples

```jldoctest
using ComposableTimeSeries: observe, link, RandomWalk, forecast
using Distributions: Poisson
counts = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
d = counts((; σ = 0.1); latent = zeros(3))
forecast(d, [1, 0, 2], zeros(2), [0.5, 0.9])

# output

2-element Vector{Int64}:
 1
 2
```

    forecast([rng], d, y, h::Integer; input = nothing)

One random path of the `h` steps after the series `y` under the bound model
`d`.

It draws the noise from the model's noise distribution, and for a model bound
to a filter also the state at the end of `y`.
For an observed model it draws the noise of the block, then each observation.
`forecast(d, y, zeros(h))` gives the path with no further noise instead.

# Arguments
- `rng`: the random number generator, the default one when left out.
- `d`: a model bound to its parameter values, `model(θ; ...)`.
- `y`: the observed series, as for `logpdf(d, y)`.
- `h`: the number of steps ahead.

# Keyword Arguments
- `input`: the input for the steps ahead, such as covariates, or `nothing`.

# Examples

```jldoctest
using ComposableTimeSeries: AR, forecast
using Random: Xoshiro
d = AR(1)((φ = [0.5], σ = 1.0))
paths = [forecast(Xoshiro(i), d, [1.0, 2.0], 5) for i in 1:100]
length(paths[1])

# output

5
```

## `innovations`

    innovations(block, θ, y; input = nothing, history = nothing,
        operators = nothing)

The noise of `block` that gives output `y`, conditional on `history` and
`input`.

This passes `y` through the inverse operator and subtracts `input`.

# Arguments
- `block`: the block.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameter_space`](@ref).
- `y`: the output series.

# Keyword Arguments
- `input`: a series subtracted after the inverse operator, or
  `nothing`.
- `history`: the [`nhistory`](@ref) values before the first step, oldest
  first; zeros of the series' type when `nothing`.
- `operators`: the operators to run, as for [`simulate`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: AR, innovations
innovations(AR(1), (φ = [0.5], σ = 1.0), [1.0, 0.5, 0.25])

# output

3-element Vector{Float64}:
 1.0
 0.0
 0.0
```

## `linear_gaussian`

    linear_gaussian(block, θ; cov = nothing, mean = zeros)

The linear Gaussian state-space model of `block` at parameter values `θ`,
as a GeneralisedFilters.jl model.
It needs GeneralisedFilters.jl to be loaded.

The model takes GeneralisedFilters.jl's Kalman filter and smoother,
`KalmanFilter()` and `KalmanSmoother()`, with the observations as a vector
of length-one vectors.
With a noise scale per step the model holds one transition for each step.
Its arrays come from [`statespace`](@ref), with the initial state
``\alpha_0 \sim \mathrm{N}(\text{mean}, \text{cov})`` and no observation
noise.
For the log likelihood alone, bind the filter:
`logpdf(block(θ; filter = KalmanFilter()), y)`.
[The GeneralisedFilters page](@ref extension-generalised-filters) filters a
series with it.

# Arguments
- `block`: a block with a state-space form.
- `θ`: the parameter values.

# Keyword Arguments
- `cov`: the covariance of the initial state, an ``m \times m`` matrix for
  ``m`` states.
  By default it is that of the stationary distribution at `θ`, and a state
  without one, such as a random walk, needs `cov`.
- `mean`: the mean of the initial state, zeros by default.

# Examples

```jldoctest
using ComposableTimeSeries: LocalLevelModel, linear_gaussian
using GeneralisedFilters: KalmanFilter, marginal_loglikelihood
θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
model = linear_gaussian(LocalLevelModel(), θ; cov = [1.0 0.0; 0.0 0.0])
round(marginal_loglikelihood(model, KalmanFilter(), [[0.1], [0.4]]); digits = 4)

# output

-1.7764
```

## `link`

    link(block, f)

The output of `block` passed through `f` at each step.

Any function will do for a path that is simulated, or that observations are
scored against, as with [`observe`](@ref).
The density of the series itself needs the inverse of `f` from
`InverseFunctions.inverse`, and the log Jacobian of that inverse from
`ChangesOfVariables.with_logabsdet_jacobian`.
`exp` and `log` have both.
Give the inverse of another function with
`InverseFunctions.setinverse(f, finv)`, and its log Jacobian with a method for
`finv`.
A series with a value that `f` cannot give, such as zero for `exp`, has a log
density of `-Inf`.

# Arguments
- `block`: the block.
- `f`: the function applied to each output.

# Examples

```jldoctest
using ComposableTimeSeries: link, RandomWalk, simulate
simulate(link(RandomWalk(), exp), (; σ = 1.0), [0.0, 1.0])

# output

2-element Vector{Float64}:
 1.0
 2.718281828459045
```

## `loadings`

    loadings(block, k, m)

The `k` series of `block` loaded onto `m` series:

```math
y_t = \Lambda x_t,
```

where ``x_t`` holds the `k` outputs of `block` at step ``t`` and
``\Lambda`` is the ``m \times k`` matrix of loadings.

A few latent factors loaded onto many series, plus noise for each series,
is a dynamic factor model, as [`DynamicFactorModel`](@ref) builds.
Its parameters are those of `block` and `Λ`, an `m × k` array on the real
line, and its draws and history are those of `block`.
It has no inverse, so its likelihood needs a filter and a state-space form of
`block`.
The scales of `Λ` and of the factors' noise are not separately identified;
fix one of them when fitting.

# Arguments
- `block`: a block whose output has `k` rows, such as [`VAR`](@ref).
- `k`: the number of series of `block`.
- `m`: the number of series it is loaded onto.

# Examples

```jldoctest
using ComposableTimeSeries: loadings, VAR, simulate
m = loadings(VAR(1, 1), 1, 2)
θ = (φ = fill(0.5, 1, 1, 1), σ = [1.0], Λ = reshape([1.0, 2.0], 2, 1))
simulate(m, θ, [1.0 0.0])

# output

2×2 Matrix{Float64}:
 1.0  0.5
 2.0  1.0
```

## `nhistory`

    nhistory(block)

The number of past values that `block` starts from.

The same values serve as history for both the forward and the inverse
operator.
A block made of other blocks gives a tuple or named tuple with one entry per
part.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, nhistory
nhistory(AR(3))

# output

3
```

## `nnoise`

    nnoise(block)

The number of standard draws that `block` takes at each step.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, Differencing, nnoise
(nnoise(AR(1)), nnoise(AR(1; noise = false)), nnoise(Differencing(1)))

# output

(1, 0, 0)
```

## `noise_scale`

    noise_scale(block, θ)

The scale that `block` puts on its standard draws, for parameter values
`θ`.

Only a block with noise defines it.

# Arguments
- `block`: a block with noise.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameter_space`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: AR, noise_scale
noise_scale(AR(1), (φ = [0.5], σ = 2.0))

# output

2.0
```

## `observe`

    observe(block, obs; parameter_space = (;))

Observations of the output of `block`.

`obs(μ, θ)` gives the distribution of the observation at a step whose
output is `μ`: a Distributions.jl distribution or any object with
`DensityInterface.logdensityof` and `Distributions.quantile` methods.
The observed model's parameters are those of `block` merged with
`parameter_space`, the observation model's own transformations.

Simulate with `simulate(observed, θ, ε, u)`, where `u` are uniform draws
passed through the observation quantile.
`observed(θ; latent = ε)` is the distribution of the observations given
the output from the latent draws `ε`, for `logpdf` and `rand`.
Both also take the keyword arguments of [`simulate`](@ref).

A feedback block, such as [`INGARCH`](@ref) or [`GARCH`](@ref), takes the
observations as its input, so its output follows them and it takes no
latent draws.
`observed(θ)` scores the observations at the output they give, and
`simulate(observed, θ, nothing, u)` draws each observation in turn,
feeding it into the next output.
[The GPU page](@ref extension-gpuarrays-core) scores such a model on a
device, where `obs` can read every number in `θ`, and the vectors named in
`parameter_space`, as tuples.

# Arguments
- `block`: the block whose output is observed.
- `obs`: a function from an output and the parameters to a distribution.

# Keyword Arguments
- `parameter_space`: a named tuple of TransformVariables transformations for
  the observation model.

# Examples

```jldoctest
using ComposableTimeSeries: observe, link, RandomWalk, simulate
using Distributions: Poisson
m = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
simulate(m, (; σ = 1.0), [0.0, 1.0], [0.5, 0.5])

# output

2-element Vector{Int64}:
 1
 3
```

## `parameter_space`

    parameter_space(block)

The parameters of `block`, as a named tuple of TransformVariables
transformations from unconstrained values.

# Arguments
- `block`: the block.

# Examples

```jldoctest
using ComposableTimeSeries: AR, parameter_space
using TransformVariables: as, dimension
dimension(as(parameter_space(AR(2))))

# output

3
```

## `regress`

    regress(block, covariates)

A block plus the effect of covariates: regression with errors that follow
`block`.

```math
y_t = \eta_t + \sum_{j} \sum_{l} \beta_{j,l} x_{j,t-l},
```

where ``\eta_t`` is the output of `block`.
With an ARIMA block this is regression with ARIMA errors, the same model as
R's `arima(xreg = )`.
The model's input is the covariate matrix, and the inverse removes the
covariate effect before the inverse of `block`, so [`innovations`](@ref)
and `logpdf` work when they work for `block`.
The parameters are those of `block` and `β`, and the history is a tuple of
the history of `block` and that of the covariates.

Unlike R's `arima(xreg = )`, `logpdf` is conditional on the history, and there
is no intercept unless `block` has one, as `ARIMA(p, d, q; mean = true)` does.
The history of `block` is that of the errors ``\eta``, so subtract the
covariate effect from observed values before passing them as history.

# Arguments
- `block`: the block for the errors.
- `covariates`: a [`Covariates`](@ref) block.

# Examples

```jldoctest
using ComposableTimeSeries: regress, Covariates, AR, simulate
m = regress(AR(1), Covariates(1))
simulate(m, (φ = [0.5], σ = 1.0, β = fill(2.0, 1, 1)), [1.0, 0.0];
    input = [1.0 1.0])

# output

2-element Vector{Float64}:
 3.0
 2.5
```

## `replicate`

    replicate(block, n)

`n` series of `block` with the same parameters, run as the rows of one call.

Draws, inputs, outputs and history are matrices with one row per series, and so
are the weights of an [`HSGP`](@ref).
The noise scale `σ` can be a vector with a value for each series.
A block with a vector state, such as [`LocalTrend`](@ref), already uses the
rows of its draws, so it cannot be replicated.

# Arguments
- `block`: the block each series follows.
- `n`: the number of series.

# Examples

```jldoctest
using ComposableTimeSeries: replicate, AR, simulate
simulate(replicate(AR(1), 2), (φ = [0.5], σ = 1.0), [1.0 0.0; 2.0 0.0])

# output

2×2 Matrix{Float64}:
 1.0  0.5
 2.0  1.0
```

## `simulate`

    simulate(block, θ, ε; input = nothing, history = nothing,
        operators = nothing, record = nothing)

The output of `block` with parameter values `θ`.

The block adds its noise, the standard draws `ε` times its scale, to
`input` and passes the sum through its forward operator.
With `record = ComposableRecurrences.Resume()` it returns `(; y, state)`,
where `state` is the history the steps after `y` start from.
Passing `state` as `history` continues the series, as one call over both
ranges would.

# Arguments
- `block`: the block.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameter_space`](@ref).
  One with no values, such as `θ` of an `ARIMA(1, 0, 0)`, can be left out.
- `ε`: the standard draws, a vector with one per step, or `nothing`.
  With `nothing` the block adds no noise, needs `input`, and the noise scale can
  be left out of `θ`.

# Keyword Arguments
- `input`: a series added to the noise before the forward operator, or
  `nothing`.
- `history`: the [`nhistory`](@ref) values before the first step, oldest
  first; zeros of the series' type when `nothing`.
  A model of several blocks takes a tuple with one for each, without those that
  start from no past values.
  When only one does, its history can be given alone, unless that is a tuple
  itself, as for a regression.
- `operators`: the operators to run, by default [`build`](@ref) of
  `block` and `θ`.
  To run on a device, pass them moved there with
  `Adapt.adapt(ArrayType, build(block, θ))`, as for any
  ComposableRecurrences operator.
- `record`: `nothing` for the output alone, or
  `ComposableRecurrences.Resume()` for the output and its state.

# Examples

```jldoctest
using ComposableTimeSeries: AR, simulate
simulate(AR(1), (φ = [0.5], σ = 1.0), [1.0, 0.0, 0.0])

# output

3-element Vector{Float64}:
 1.0
 0.5
 0.25
```

```jldoctest
using ComposableTimeSeries: AR, simulate
using ComposableRecurrences: Resume
θ = (φ = [0.5], σ = 1.0)
(; state) = simulate(AR(1), θ, [1.0, 0.0]; record = Resume())
simulate(AR(1), θ, [0.0]; history = state)

# output

1-element Vector{Float64}:
 0.25
```

## `statespace`

    statespace(block, θ)

The linear Gaussian state-space form of `block` for parameter values `θ`,
as a named tuple of arrays:

  - `T`, the ``m \times m`` transition;
  - `R`, the ``m \times r`` noise loading;
  - `Q`, the ``r \times r`` noise covariance, or an ``r \times r \times n``
    array with one for each of ``n`` steps when the noise changes over time;
  - `Z`, the length-``m`` observation vector, or for ``k`` series the
    ``m \times k`` observation matrix,

for ``m`` states and ``r`` noise terms, with

```math
\alpha_t = T \alpha_{t-1} + R \eta_t, \quad
\eta_t \sim \mathrm{N}(0, Q), \quad
y_t = Z^\top \alpha_t.
```

The output at ``t`` already includes that step's noise.
There is no observation variance `H`: an irregular term is a state with no
memory, as [`WhiteNoise`](@ref) gives.
[`linear_gaussian`](@ref) builds a GeneralisedFilters.jl model from these
arrays.

# Arguments
- `block`: a block with a linear Gaussian state-space form.
- `θ`: the parameter values, a named tuple with the keys of
  [`parameter_space`](@ref).

# Examples

```jldoctest
using ComposableTimeSeries: LocalTrend, statespace
statespace(LocalTrend(), (σ_level = 0.2, σ_slope = 0.1)).T

# output

2×2 Matrix{Float64}:
 1.0  1.0
 0.0  1.0
```

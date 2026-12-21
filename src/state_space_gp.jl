@doc raw"""
    StateSpaceGP(kernel)

A Gaussian process with a Matérn kernel at unit steps, in its exact
state-space form (Hartikainen and Särkkä 2010), so a Kalman filter scores
it exactly at a cost linear in the series length.

The state holds the process and its first ``p - 1`` derivatives, with
``p = \nu + 1/2``, and the output is the process.
Each step multiplies the state by ``A = e^{F / \ell}`` and adds noise of
covariance ``P_\infty - A P_\infty A^\top``, where ``F`` is the drift of
the kernel's stochastic differential equation at unit length scale and
``P_\infty`` the stationary covariance, so a state drawn from
``P_\infty`` stays stationary.
The draws are a ``p \times T`` matrix and the history the state before the
first step.
Its likelihood needs a filter: `model(θ; filter = KalmanFilter(), cov)`
with GeneralisedFilters.jl loaded, and `cov = statespace(model, θ).P` for a
stationary start.
For counts, where the latent path is sampled, see [`HSGP`](@ref).

It needs TemporalGPs.jl and KernelFunctions.jl to be loaded, and takes
`Matern12Kernel()`, `Matern32Kernel()` or `Matern52Kernel()`, whose drifts
and stationary covariances come from TemporalGPs.jl.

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
"""
function StateSpaceGP(kernel)
    throw(
        ArgumentError(
            "StateSpaceGP needs TemporalGPs.jl and KernelFunctions.jl: run " *
                "`using TemporalGPs, KernelFunctions` first"
        )
    )
end

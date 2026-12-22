@testitem "StateSpaceGP is the exact Matérn Gaussian process" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: StateSpaceGP, statespace, simulate,
        parameter_space
    using KernelFunctions: Matern12Kernel, Matern32Kernel, Matern52Kernel,
        SqExponentialKernel, kernelmatrix, with_lengthscale
    using TemporalGPs: TemporalGPs
    using GeneralisedFilters: KalmanFilter
    using Distributions: MvNormal, logpdf
    using LinearAlgebra: Symmetric, cholesky
    using StableRNGs: StableRNG

    rng = StableRNG(1)
    θ = (σ = 1.3, ℓ = 2.5)
    kernels = (
        (Matern12Kernel(), 1), (Matern32Kernel(), 2), (Matern52Kernel(), 3),
    )
    for (k, p) in kernels
        b = StateSpaceGP(k)
        ss = statespace(b, θ)
        @test size(ss.T) == (p, p)
        # A stationary state stays stationary.
        @test ss.T * ss.P * permutedims(ss.T) + ss.Q ≈ ss.P
        # The Kalman likelihood from the stationary state is the exact one.
        steps = collect(1.0:15)
        K = θ.σ^2 .* kernelmatrix(with_lengthscale(k, θ.ℓ), steps)
        y = rand(rng, MvNormal(Symmetric(K)))
        d = b(θ; filter = KalmanFilter(), cov = ss.P)
        @test logpdf(d, y) ≈ logpdf(MvNormal(Symmetric(K)), y)
        # Simulation steps the state with correlated noise.
        ε = randn(rng, p, 20)
        L = cholesky(Symmetric(ss.Q)).L
        x = zeros(p)
        path = Float64[]
        for t in 1:20
            x = ss.T * x + L * ε[:, t]
            push!(path, x[1])
        end
        @test simulate(b, θ, ε) ≈ path
        @test (@inferred logpdf(d, y)) isa Float64
    end
    @test statespace(StateSpaceGP(Matern12Kernel()), θ).T[1, 1] ≈
        exp(-1 / θ.ℓ)
    @test keys(parameter_space(StateSpaceGP(Matern32Kernel()))) == (:σ, :ℓ)
    @test_throws ArgumentError StateSpaceGP(SqExponentialKernel())
end

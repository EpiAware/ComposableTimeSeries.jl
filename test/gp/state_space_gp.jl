@testitem "StateSpaceGP is the exact Matérn Gaussian process" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: StateSpaceGP, _start_covariance, statespace,
        simulate, parameter_space
    using KernelFunctions: Matern12Kernel, Matern32Kernel, Matern52Kernel,
        SqExponentialKernel, kernelmatrix, with_lengthscale
    using TemporalGPs: TemporalGPs
    using GeneralisedFilters: KalmanFilter
    using Distributions: MvNormal, logpdf
    using LinearAlgebra: I, Symmetric, cholesky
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
        P = _start_covariance(b, θ)
        @test ss.T * P * permutedims(ss.T) + ss.Q ≈ P
        # The Kalman likelihood from the stationary state is the exact one.
        steps = collect(1.0:15)
        K = θ.σ^2 .* kernelmatrix(with_lengthscale(k, θ.ℓ), steps)
        y = rand(rng, MvNormal(Symmetric(K)))
        d = b(θ; filter = KalmanFilter())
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
    # At long length scales the step covariance is a small difference of
    # large terms, so take that difference in extended precision, from the
    # drift and the stationary covariance of each Matérn process.
    function step_covariance(p, σ, ℓ)
        λ = sqrt(big(2p - 1)) / ℓ
        F = BigFloat[
            i < p ? j == i + 1 : -binomial(p, j - 1) * λ^(p - j + 1)
                for i in 1:p, j in 1:p
        ]
        N = F + λ * I
        A = exp(-λ) * sum(N^j / factorial(j) for j in 0:(p - 1))
        P = p == 1 ? big.([1;;]) : p == 2 ? [1 0; 0 λ^2] :
            [1 0 -λ^2 / 3; 0 λ^2 / 3 0; -λ^2 / 3 0 λ^4]
        return Float64.(σ^2 .* (P - A * P * permutedims(A)))
    end
    for (k, p) in kernels, ℓ in (0.1, 0.5, 5.0, 1.0e3, 1.0e6)
        b = StateSpaceGP(k)
        Q = statespace(b, (; σ = 1.3, ℓ)).Q
        exact = setprecision(() -> step_covariance(p, 1.3, ℓ), BigFloat, 512)
        # Relative to the variances, as at a short length scale the states
        # are nearly independent.
        s = [sqrt(exact[i, i]) for i in 1:p]
        @test maximum(abs, (Q .- exact) ./ s ./ permutedims(s)) < 1.0e-13
        @test all(isfinite, simulate(b, (; σ = 1.3, ℓ), ones(p, 5)))
    end
    @test statespace(StateSpaceGP(Matern12Kernel()), θ).T[1, 1] ≈
        exp(-1 / θ.ℓ)
    @test keys(parameter_space(StateSpaceGP(Matern32Kernel()))) == (:σ, :ℓ)
    @test_throws ArgumentError StateSpaceGP(SqExponentialKernel())
end

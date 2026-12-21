@testsnippet SmoothBlocks begin
    using ComposableTimeSeries: IntegratedRandomWalk, Matern, RandomWalk,
        statespace, simulate, innovations, parameters
    using Distributions: MvNormal, logpdf
    using GeneralisedFilters: KalmanFilter
    using LinearAlgebra: Symmetric, cholesky
    using StableRNGs: StableRNG

    # The Matérn covariance at distance `r`.
    function matern_kernel(ν, r, σ, ℓ)
        ν == 1 / 2 && return σ^2 * exp(-r / ℓ)
        ν == 3 / 2 && return σ^2 * (1 + √3 * r / ℓ) * exp(-√3 * r / ℓ)
        return σ^2 * (1 + √5 * r / ℓ + 5r^2 / (3ℓ^2)) * exp(-√5 * r / ℓ)
    end
    # The states from `x_t = A x_{t-1} + u_t`, by a loop over time.
    function state_loop(A, u)
        x = zero(u)
        prev = zeros(size(u, 1))
        for t in axes(u, 2)
            x[:, t] = A * prev + u[:, t]
            prev = x[:, t]
        end
        return x
    end
end

@testitem "Integrated random walk matches a hand loop" setup =
    [SmoothBlocks] begin
    rng = StableRNG(381)
    for k in (1, 2, 3)
        b = IntegratedRandomWalk(k)
        θ = (; σ = 0.7)
        ε = randn(rng, 1, 30)
        A = statespace(b, θ).T
        u = vcat(zeros(k - 1, 30), θ.σ .* ε)
        @test simulate(b, θ, ε) ≈ state_loop(A, u)[1, :]
    end
    ε = randn(rng, 1, 30)
    @test simulate(IntegratedRandomWalk(1), (; σ = 0.7), ε) ≈
        simulate(RandomWalk(), (; σ = 0.7), vec(ε))
    @test keys(parameters(IntegratedRandomWalk(2))) == (:σ,)
    @test_throws ArgumentError IntegratedRandomWalk(0)
    @test_throws ArgumentError simulate(
        IntegratedRandomWalk(2), (; σ = 1.0), randn(rng, 2, 5)
    )
    @test_throws ArgumentError innovations(
        IntegratedRandomWalk(2), (; σ = 1.0), randn(rng, 5)
    )
end

@testitem "Integrated random walk Kalman likelihood" setup =
    [SmoothBlocks] begin
    rng = StableRNG(382)
    b, θ, T = IntegratedRandomWalk(2), (; σ = 0.7), 12
    # The output is linear in the draws and the starting state, which has
    # identity covariance.
    unit(j, n) = 1.0 .* (1:n .== j)
    L = reduce(hcat, [simulate(b, θ, reshape(unit(j, T), 1, T)) for j in 1:T])
    H = reduce(
        hcat, [
            simulate(b, θ, zeros(1, T); history = reshape(unit(j, 2), 2, 1))
                for j in 1:2
        ]
    )
    y = simulate(b, θ, randn(rng, 1, T); history = randn(rng, 2, 1))
    d = b(θ; filter = KalmanFilter(), cov = [1.0 0.0; 0.0 1.0])
    Σ = Symmetric(L * permutedims(L) + H * permutedims(H))
    @test logpdf(d, y) ≈ logpdf(MvNormal(Σ), y)
end

@testitem "Matérn Kalman likelihood is the Gaussian process" setup =
    [SmoothBlocks] begin
    rng = StableRNG(383)
    θ = (σ = 1.3, ℓ = 2.5)
    for ν in (1 / 2, 3 / 2, 5 / 2)
        b = Matern(ν)
        ss = statespace(b, θ)
        K = [matern_kernel(ν, abs(t - s), θ.σ, θ.ℓ) for t in 1:15, s in 1:15]
        y = rand(rng, MvNormal(Symmetric(K)))
        d = b(θ; filter = KalmanFilter(), cov = ss.P)
        @test logpdf(d, y) ≈ logpdf(MvNormal(Symmetric(K)), y)
        @test ss.T * ss.P * permutedims(ss.T) + ss.Q ≈ ss.P
        k = Int(ν + 1 / 2)
        ε = randn(rng, k, 20)
        L = cholesky(Symmetric(ss.Q)).L
        @test simulate(b, θ, ε) ≈ state_loop(ss.T, L * ε)[1, :]
    end
    @test statespace(Matern(1 / 2), θ).T[1, 1] ≈ exp(-1 / θ.ℓ)
    @test keys(parameters(Matern(3 / 2))) == (:σ, :ℓ)
    @test_throws ArgumentError Matern(1.0)
    @inferred parameters(Matern(5 / 2))
end

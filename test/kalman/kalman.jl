@testsnippet KalmanLoops begin
    using ComposableTimeSeries: AR, ETS, WhiteNoise, LocalTrend, Cycle,
        LocalLevelModel, BasicStructuralModel, add, statespace, simulate,
        linear_gaussian
    using GeneralisedFilters: GeneralisedFilters, KalmanFilter,
        KalmanSmoother, marginal_loglikelihood
    using Distributions: Normal, logpdf
    using LinearAlgebra: I
    using StableRNGs: StableRNG

    # The covariance Kalman filter by hand, from α₀ ~ N(μ, P).
    function kalman_loop(ss, μ, P, y)
        Q = ss.R * ss.Q * ss.R'
        ll = 0.0
        for yt in y
            μ = ss.T * μ
            P = ss.T * P * ss.T' + Q
            v = yt - ss.Z' * μ
            S = ss.Z' * P * ss.Z
            K = P * ss.Z / S
            μ = μ + K * v
            P = P - K * (ss.Z' * P)
            ll += -0.5 * (log(2π) + log(S) + v^2 / S)
        end
        return ll
    end
end

@testitem "Kalman logpdf matches a hand Kalman filter" setup = [
    KalmanLoops,
] begin
    y = randn(StableRNG(61), 40)
    cases = (
        (
            LocalLevelModel(),
            (level = (; σ = 0.3), irregular = (; σ = 0.5)),
        ),
        (
            BasicStructuralModel(4),
            (
                trend = (σ_level = 0.3, σ_slope = 0.1),
                season = (; σ = 0.2), irregular = (; σ = 0.5),
            ),
        ),
        (
            add(ar = AR(2), irregular = WhiteNoise()),
            (ar = (φ = [0.5, -0.2], σ = 0.4), irregular = (; σ = 0.3)),
        ),
        (
            LocalTrend(; damped = true),
            (σ_level = 0.3, σ_slope = 0.1, φ = 0.8),
        ),
        (Cycle(), (ρ = 0.9, λ = 0.5, σ = 0.3)),
    )
    for (block, θ) in cases
        ss = statespace(block, θ)
        m = size(ss.T, 1)
        μ = randn(StableRNG(62), m)
        P = Matrix(2.0I, m, m)
        kf = KalmanFilter()
        ℓ = logpdf(block(θ; cov = P, mean = μ, filter = kf), y)
        @test ℓ ≈ kalman_loop(ss, μ, P, y)
        @test logpdf(block(θ; cov = P, filter = kf), y) ≈
            kalman_loop(ss, zeros(m), P, y)
        model = linear_gaussian(block, θ; cov = P, mean = μ)
        observations = [[yt] for yt in y]
        @test marginal_loglikelihood(model, KalmanFilter(), observations) ≈ ℓ
        d = block(θ; cov = P, filter = kf)
        @test (@inferred logpdf(d, y)) isa Float64
        smoothed, ℓs = GeneralisedFilters.smooth(
            model, KalmanSmoother(), observations
        )
        @test ℓs ≈ ℓ
        @test length(smoothed.μ) == m
    end
end

@testitem "Kalman logpdf matches the innovations logpdf" setup = [
    KalmanLoops,
] begin
    # With the initial state known, the Kalman filter's one-step errors are
    # the innovations, so both paths give the same likelihood.
    y = randn(StableRNG(63), 30)
    θ = (φ = [0.5, -0.2], σ = 0.4)
    @test logpdf(AR(2)(θ; cov = zeros(2, 2), filter = KalmanFilter()), y) ≈
        logpdf(AR(2)(θ; noise = θ -> Normal(0, θ.σ)), y)
    block = ETS(:A, :Ad, :A; period = 4)
    θ = (α = 0.3, β = 0.1, φ = 0.9, γ = 0.2, σ = 0.5)
    h = randn(StableRNG(64), 6, 1)
    known = block(
        θ; cov = zeros(7, 7), mean = vcat(0.0, vec(h)),
        filter = KalmanFilter()
    )
    @test logpdf(known, y) ≈ logpdf(block(θ; history = h), y)
end

@testitem "A model with a filter draws from its initial state" setup = [
    KalmanLoops,
] begin
    using Distributions: MvNormal
    using LinearAlgebra: Symmetric
    using Statistics: mean, cov
    block = LocalLevelModel()
    θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    T, P, μ = 4, [2.0 0.0; 0.0 0.0], [10.0, 0.0]
    d = block(θ; filter = KalmanFilter(), cov = P, mean = μ, length = T)
    # A random walk from N(10, 2) with noise added at each step.
    Σ = [2 + 0.3^2 * min(s, t) + (s == t) * 0.5^2 for s in 1:T, t in 1:T]
    y = [9.0, 10.5, 11.0, 10.2]
    @test logpdf(d, y) ≈ logpdf(MvNormal(fill(10.0, T), Symmetric(Σ)), y)
    rng, n = StableRNG(65), 40_000
    draws = reduce(hcat, [rand(rng, d) for _ in 1:n])
    @test vec(mean(draws; dims = 2)) ≈ fill(10.0, T) atol = 0.05
    @test cov(draws; dims = 2) ≈ Σ rtol = 0.05
end

@testitem "logpdf with a filter throws clear errors" setup = [KalmanLoops] begin
    θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    m = LocalLevelModel()
    kf = KalmanFilter()
    y = ones(3)
    @test_throws DimensionMismatch logpdf(
        m(θ; cov = zeros(3, 3), filter = kf), y
    )
    @test_throws DimensionMismatch logpdf(
        m(θ; cov = zeros(2, 2), mean = zeros(3), filter = kf), y
    )
    @test_throws ArgumentError logpdf(m(θ; filter = kf), y)
    # The filter reads none of these, so binding them is an error.
    cov = [1.0 0.0; 0.0 0.0]
    @test_throws ArgumentError m(θ; cov, filter = kf, noise = θ -> Normal())
    @test_throws ArgumentError m(θ; cov, filter = kf, input = y)
    @test_throws ArgumentError m(θ; cov, filter = kf, history = (;))
    @test_throws ArgumentError m(θ; cov, filter = kf, operators = (;))
    @test_throws ArgumentError m(θ; cov)
    @test_throws ArgumentError m(θ; mean = zeros(2))
    err = try
        logpdf(m(θ), ones(3))
    catch e
        e
    end
    @test occursin("KalmanFilter()", sprint(showerror, err))
end

@testsnippet KalmanLoops begin
    using ComposableTimeSeries: AR, ETS, WhiteNoise, LocalTrend, Cycle,
        LocalLevelModel, BasicStructuralModel, add, statespace, simulate,
        loglik, linear_gaussian
    using GeneralisedFilters: GeneralisedFilters, KalmanFilter,
        KalmanSmoother, marginal_loglikelihood
    using Distributions: Normal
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

@testitem "Kalman loglik matches a hand Kalman filter" setup = [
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
        ℓ = loglik(block, θ, y, KalmanFilter(); cov = P, mean = μ)
        @test ℓ ≈ kalman_loop(ss, μ, P, y)
        @test loglik(block, θ, y, KalmanFilter(); cov = P) ≈
            kalman_loop(ss, zeros(m), P, y)
        model = linear_gaussian(block, θ; cov = P, mean = μ)
        observations = [[yt] for yt in y]
        @test marginal_loglikelihood(model, KalmanFilter(), observations) ≈ ℓ
        @test (@inferred loglik(block, θ, y, KalmanFilter(); cov = P)) isa
            Float64
        smoothed, ℓs = GeneralisedFilters.smooth(
            model, KalmanSmoother(), observations
        )
        @test ℓs ≈ ℓ
        @test length(smoothed.μ) == m
    end
end

@testitem "Kalman loglik matches loglik from a known state" setup = [
    KalmanLoops,
] begin
    # With the initial state known, the Kalman filter's one-step errors are
    # the innovations, so both paths give the same likelihood.
    y = randn(StableRNG(63), 30)
    θ = (φ = [0.5, -0.2], σ = 0.4)
    @test loglik(AR(2), θ, y, KalmanFilter(); cov = zeros(2, 2)) ≈
        loglik(AR(2), θ, y, θ -> Normal(0, θ.σ))
    block = ETS(:A, :Ad, :A; period = 4)
    θ = (α = 0.3, β = 0.1, φ = 0.9, γ = 0.2, σ = 0.5)
    h = randn(StableRNG(64), 6, 1)
    @test loglik(
        block, θ, y, KalmanFilter(); cov = zeros(7, 7),
        mean = vcat(0.0, vec(h))
    ) ≈ loglik(block, θ, y; history = h)
end

@testitem "loglik with a filter fails visibly" setup = [KalmanLoops] begin
    θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    m = LocalLevelModel()
    kf = KalmanFilter()
    @test_throws ArgumentError loglik(m, θ, ones(3), kf; cov = zeros(3, 3))
    @test_throws ArgumentError loglik(
        m, θ, ones(3), kf; cov = zeros(2, 2), mean = zeros(3)
    )
    err = try
        loglik(m, θ, ones(3))
    catch e
        e
    end
    @test occursin("KalmanFilter()", sprint(showerror, err))
end

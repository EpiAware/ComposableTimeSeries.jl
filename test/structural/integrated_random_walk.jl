@testsnippet SmoothBlocks begin
    using ComposableTimeSeries: IntegratedRandomWalk, RandomWalk,
        statespace, simulate, innovations, parameter_space
    using Distributions: MvNormal, logpdf
    using GeneralisedFilters: KalmanFilter
    using LinearAlgebra: Symmetric
    using StableRNGs: StableRNG
end

@testitem "Integrated random walk matches its state-space form" setup =
    [Loops, SmoothBlocks] begin
    rng = StableRNG(381)
    for k in (1, 2, 3)
        b = IntegratedRandomWalk(k)
        θ = (; σ = 0.7)
        ε = randn(rng, 1, 30)
        @test simulate(b, θ, ε) ≈ statespace_loop(statespace(b, θ), θ.σ .* ε)
    end
    ε = randn(rng, 1, 30)
    @test simulate(IntegratedRandomWalk(1), (; σ = 0.7), ε) ≈
        simulate(RandomWalk(), (; σ = 0.7), vec(ε))
    @test keys(parameter_space(IntegratedRandomWalk(2))) == (:σ,)
    @inferred parameter_space(IntegratedRandomWalk(2))
    @test_throws ArgumentError IntegratedRandomWalk(0)
    @test_throws DimensionMismatch simulate(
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

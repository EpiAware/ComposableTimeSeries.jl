@testitem "A vector block takes correlated noise" setup = [Loops] begin
    using ComposableTimeSeries: VAR
    using Distributions: MvNormal
    using TransformVariables: as, dimension
    rng = StableRNG(81)
    b, θ = VAR(3, 2), (φ = 0.3 .* randn(rng, 3, 3, 2), σ = [1.0, 0.5, 2.0])
    y, history = randn(rng, 3, 40), randn(rng, 3, 2)
    noise = MvNormal([1.0 0.3 0.0; 0.3 1.0 0.0; 0.0 0.0 1.0])
    @test logpdf(b(θ; history, noise = θ -> noise), y) ≈
        sum(logpdf(noise, e) for e in eachcol(innovations(b, θ, y; history)))
    @test dimension(as(parameter_space(b))) == 3 * 3 * 2 + 3
end

@testitem "A vector model over one series matches the scalar one" setup = [
    Loops,
] begin
    using ComposableTimeSeries: AR, VAR, VARIMA, VSARIMA
    ε = randn(StableRNG(93), 60)
    # One series' coefficients as `1 × 1 × k` couplings.
    vector(c) = reshape(c, 1, 1, :)
    vector(σ::Real) = [σ]
    for (many, one, θ) in (
            (VAR(1, 2), AR(2), (φ = [0.5, -0.2], σ = 0.7)),
            (
                VARIMA(1, 2, 1, 1), ARIMA(2, 1, 1),
                (θ = [0.2], σ = 0.8, φ = [0.4, -0.2]),
            ),
            (
                VSARIMA(1, (1, 1, 1), (1, 1, 1), 4),
                SARIMA((1, 1, 1), (1, 1, 1), 4),
                (θ = [0.3], σ = 1.2, Θ = [0.4], φ = [0.5], Φ = [-0.3]),
            ),
        )
        θv = map(vector, θ)
        y = simulate(many, θv, permutedims(ε))
        @test vec(y) ≈ simulate(one, θ, ε)
        @test logpdf(many(θv), y) ≈ logpdf(one(θ), vec(y))
        @test keys(parameter_space(many)) == keys(θ)
    end
end

@testitem "VARIMA is its chain" setup = [Loops] begin
    using ComposableTimeSeries: Differencing, SeasonalVAR, VAR, VARIMA, VMA,
        chain
    rng = StableRNG(94)
    θ = (
        θ = 0.3 .* randn(rng, 3, 3, 1), σ = [1.0, 0.5, 2.0],
        φ = 0.3 .* randn(rng, 3, 3, 2),
    )
    ε = randn(rng, 3, 50)
    m = VARIMA(3, 2, 1, 1)
    hand = chain(VMA(3, 1), VAR(3, 2; noise = false), Differencing(1))
    y = simulate(m, θ, ε)
    @test y == simulate(hand, θ, ε)
    @test innovations(m, θ, y) ≈ θ.σ .* ε
    @test logpdf(m(θ), y) ≈ sum(logpdf.(Normal.(0, θ.σ), θ.σ .* ε))
    @test size(rand(StableRNG(1), m(θ; length = 20))) == (3, 20)
    @test_throws ArgumentError VMA(0, 1)
    @test_throws ArgumentError SeasonalVAR(2, 1, 0)
    @test_throws DimensionMismatch simulate(
        VMA(2, 1), (θ = zeros(2, 2, 2), σ = [1.0, 1.0]), randn(2, 5)
    )
end

@testitem "VAR draws, chains and errors" setup = [Loops] begin
    using ComposableTimeSeries: Differencing, VAR, chain, replicate
    rng = StableRNG(84)
    θ = (φ = 0.3 .* randn(rng, 2, 2, 1), σ = [1.0, 2.0])
    d = VAR(2, 1)(θ; length = 25)
    @test size(d) == (2, 25)
    y = rand(StableRNG(1), d)
    @test size(y) == (2, 25)
    @test isfinite(logpdf(d, y))
    m = chain(VAR(2, 1), Differencing(1))
    z = rand(StableRNG(2), m(θ; length = 25))
    Δz = diff(hcat(zeros(2), z); dims = 2)
    @test innovations(m, θ, z) ≈ innovations(VAR(2, 1), θ, Δz)
    @test logpdf(m(θ), z) ≈ logpdf(d, Δz)
    @test_throws ArgumentError VAR(0, 1)
    @test_throws ArgumentError VAR(2, -1)
    @test_throws DimensionMismatch simulate(VAR(2, 1), θ, randn(3, 5))
    @test_throws DimensionMismatch simulate(VAR(2, 1), θ, randn(5))
    @test_throws DimensionMismatch simulate(
        VAR(2, 1), θ, randn(2, 5); history = zeros(3, 1)
    )
    @test_throws DimensionMismatch simulate(
        VAR(2, 1), (φ = zeros(2, 2, 2), σ = θ.σ), randn(2, 5)
    )
    @test_throws DimensionMismatch simulate(
        VAR(2, 1), (φ = θ.φ, σ = [1.0]), randn(2, 5)
    )
    @test_throws ArgumentError replicate(VAR(2, 1), 2)
end

@testitem "Vector block parameters are inferred" setup = [Loops] begin
    using ComposableTimeSeries: SeasonalVAR, SeasonalVMA, VAR, VMA, VSARIMA
    for b in (
            VAR(2, 1), VAR(2, 1; noise = false), VMA(2, 2),
            SeasonalVAR(2, 1, 4), SeasonalVMA(2, 1, 4; noise = false),
        )
        @inferred parameter_space(b)
    end
    @inferred parameter_space(VSARIMA(2, (1, 1, 1), (1, 0, 1), 4))
end

@testsnippet VectorSpread begin
    using ComposableTimeSeries: VAR, VMA, VARIMA,
        VSARIMA, SARIMA, ARIMA, chain, Differencing, simulate, innovations,
        parameter_space, nhistory
    using Distributions: Normal, logpdf
    using StableRNGs: StableRNG

    # Couplings `c` at every `s`-th lag, zero between, by a loop.
    function spread_loop(c, s)
        m, _, k = size(c)
        out = zeros(m, m, k * s)
        for l in 1:k
            out[:, :, l * s] = c[:, :, l]
        end
        return out
    end
    # One series' coefficients as `1 × 1 × k` couplings.
    as_coupling(c) = reshape(c, 1, 1, :)
end

@testitem "VMA matches a hand loop" setup = [VectorSpread] begin
    rng = StableRNG(91)
    b = VMA(2, 2)
    θ = (θ = 0.4 .* randn(rng, 2, 2, 2), σ = [1.0, 0.5])
    ε, h = randn(rng, 2, 30), randn(rng, 2, 2)
    y = simulate(b, θ, ε; history = h)
    u = hcat(h, θ.σ .* ε)
    hand = [
        u[:, t + 2] + θ.θ[:, :, 1] * u[:, t + 1] + θ.θ[:, :, 2] * u[:, t]
            for t in 1:30
    ]
    @test y ≈ reduce(hcat, hand)
    @test innovations(b, θ, y; history = h) ≈ θ.σ .* ε
    @test logpdf(b(θ; history = h), y) ≈
        sum(logpdf.(Normal.(0, θ.σ), θ.σ .* ε))
    @test keys(parameter_space(b)) == (:θ, :σ)
    @test nhistory(b) == 2
end

@testitem "Seasonal vector blocks spread their couplings" setup =
    [VectorSpread] begin
    rng = StableRNG(92)
    Φ, σ = 0.3 .* randn(rng, 2, 2, 2), [1.0, 2.0]
    ε = randn(rng, 2, 40)
    y = simulate(VAR(2, 2; period = 3), (; Φ, σ), ε)
    @test y ≈ simulate(VAR(2, 6), (φ = spread_loop(Φ, 3), σ), ε)
    @test innovations(VAR(2, 2; period = 3), (; Φ, σ), y) ≈ σ .* ε
    @test nhistory(VAR(2, 2; period = 3)) == 6
    z = simulate(VMA(2, 2; period = 3), (Θ = Φ, σ), ε)
    @test z ≈ simulate(VMA(2, 6), (θ = spread_loop(Φ, 3), σ), ε)
    @test innovations(VMA(2, 2; period = 3), (Θ = Φ, σ), z) ≈ σ .* ε
end

@testitem "VSARIMA over one series is a SARIMA" setup = [VectorSpread] begin
    rng = StableRNG(93)
    θ = (θ = [0.3], σ = 1.2, Θ = [0.4], φ = [0.5], Φ = [-0.3])
    vθ = (
        θ = as_coupling(θ.θ), σ = [θ.σ], Θ = as_coupling(θ.Θ),
        φ = as_coupling(θ.φ), Φ = as_coupling(θ.Φ),
    )
    ε = randn(rng, 60)
    m = VSARIMA(1, (1, 1, 1), (1, 1, 1), 4)
    y = simulate(m, vθ, permutedims(ε))
    @test vec(y) ≈ simulate(SARIMA((1, 1, 1), (1, 1, 1), 4), θ, ε)
    @test logpdf(m(vθ), y) ≈
        logpdf(SARIMA((1, 1, 1), (1, 1, 1), 4)(θ), vec(y))
    @test keys(parameter_space(m)) == (:θ, :σ, :Θ, :φ, :Φ)
    a = VARIMA(1, 2, 1, 1)
    aθ = (θ = as_coupling([0.2]), σ = [0.8], φ = as_coupling([0.4, -0.2]))
    z = simulate(a, aθ, permutedims(ε))
    @test vec(z) ≈
        simulate(ARIMA(2, 1, 1), (θ = [0.2], σ = 0.8, φ = [0.4, -0.2]), ε)
end

@testitem "VARIMA is its chain" setup = [VectorSpread] begin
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
    @test_throws ArgumentError VAR(2, 1; period = 0)
    @test_throws ArgumentError VSARIMA(2, (1, 0, 0), (1, 0, 0), 1)
    @test_throws DimensionMismatch simulate(
        VMA(2, 1), (θ = zeros(2, 2, 2), σ = [1.0, 1.0]), randn(2, 5)
    )
end

@testitem "Vector block parameters are inferred" setup = [VectorSpread] begin
    using Test: @inferred
    for b in (
            VAR(2, 1), VAR(2, 1; noise = false), VMA(2, 2),
            VAR(2, 1; period = 4), VMA(2, 1; period = 4, noise = false),
        )
        @inferred parameter_space(b)
    end
    @inferred parameter_space(VSARIMA(2, (1, 1, 1), (1, 0, 1), 4))
end

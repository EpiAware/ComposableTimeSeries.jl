@testitem "A bound model is a distribution over series" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, replicate, observe, link, simulate,
        innovations
    using Distributions: Distribution, Multivariate, Matrixvariate, Normal,
        TDist, Poisson, logpdf, loglikelihood
    using StableRNGs: StableRNG

    θ = (θ = [0.3], σ = 1.0, φ = [0.5])
    m = ARIMA(1, 1, 1)
    d = m(θ; length = 40)
    @test d isa Distribution{Multivariate}
    @test length(d) == 40
    y = rand(StableRNG(1), d)
    @test length(y) == 40
    ε = randn(StableRNG(1), 40)
    @test y == simulate(m, θ, ε)
    @test loglikelihood(d, y) == logpdf(d, y)
    @test logpdf(d, y) ≈ sum(logpdf.(Normal(0, θ.σ), θ.σ .* ε))
    @test logpdf(m(θ), y) == logpdf(d, y)
    @test (@inferred logpdf(d, y)) isa Float64

    # A noise model of another family draws and scores its own noise.
    tnoise = θ -> TDist(4) * θ.σ
    dt = AR(1)((φ = [0.5], σ = 2.0); length = 30, noise = tnoise)
    yt = rand(StableRNG(2), dt)
    e = innovations(AR(1), (φ = [0.5], σ = 2.0), yt)
    @test logpdf(dt, yt) ≈ sum(logpdf.(TDist(4) * 2.0, e))

    # A replicated model is a distribution over a matrix, one row per series.
    r = replicate(m, 3)(θ; length = 20)
    @test r isa Distribution{Matrixvariate}
    @test size(r) == (3, 20)
    Y = rand(StableRNG(3), r)
    @test size(Y) == (3, 20)
    @test logpdf(r, Y) ≈ sum(logpdf(m(θ), Y[i, :]) for i in 1:3)

    # Observations are scored given the latent draws.
    counts = observe(link(AR(1), exp), (μ, θ) -> Poisson(μ))
    θc = (φ = [0.5], σ = 0.3)
    εc = randn(StableRNG(4), 25)
    oc = counts(θc; latent = εc, length = 25)
    yc = rand(StableRNG(5), oc)
    μ = exp.(simulate(AR(1), θc, εc))
    @test logpdf(oc, yc) ≈ sum(logpdf.(Poisson.(μ), yc))
    @test length(rand(StableRNG(6), counts(θc; length = 10))) == 10

    # The number of steps comes from the input when there is one.
    x = randn(StableRNG(7), 2, 15)
    dx = ARIMAX(1, 0, 0, 2)(
        (θ = Float64[], σ = 1.0, φ = [0.5], β = ones(2, 1));
        input = x
    )
    @test length(rand(StableRNG(8), dx)) == 15

    @test_throws ArgumentError rand(m(θ))
    @test_throws ArgumentError logpdf(AR(1)((φ = [0.5], σ = 1.0)), y)
    @test_throws ArgumentError logpdf(counts(θc), yc)
end

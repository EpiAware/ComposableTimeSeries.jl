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
    @test_throws ArgumentError logpdf(counts(θc), yc)
end

@testitem "A bound model draws several series" begin
    using ComposableTimeSeries: LocalLevelModel, AR, link, observe, replicate
    using Distributions: MultivariateDistribution, Poisson
    using GeneralisedFilters: KalmanFilter
    using Random: rand!
    using StableRNGs: StableRNG

    θ = (φ = [0.5], σ = 1.0)
    counts = observe(link(AR(1), exp), (μ, θ) -> Poisson(μ))
    level = LocalLevelModel()(
        (level = (; σ = 0.3), irregular = (; σ = 0.5));
        filter = KalmanFilter(), cov = [1.0 0.0; 0.0 0.0], length = 8
    )
    for d in (
            AR(1)(θ; length = 8), counts(θ; length = 8), level,
            replicate(AR(1), 3)(θ; length = 8),
        )
        rng = StableRNG(1)
        each = [rand(rng, d) for _ in 1:4]
        x = zeros(size(first(each)))
        @test rand!(StableRNG(1), d, x) == first(each)
        @test vec(rand(StableRNG(1), d, 2, 2)) == each
        # As in Distributions.jl, series are columns, or a vector of matrices.
        several = rand(StableRNG(1), d, 4)
        @test (d isa MultivariateDistribution ? eachcol(several) : several) ==
            each
    end
end

@testitem "Every block with noise has normal noise by default" begin
    using ComposableTimeSeries: AR, MA, SeasonalAR, SeasonalMA, RandomWalk,
        WhiteNoise, DummySeasonal, VMA, Covariates, chain, custom, regress,
        innovations, noise_scale
    using ComposableRecurrences: Convolution, Recurrence
    using Distributions: Normal, logpdf
    using StableRNGs: StableRNG
    using TransformVariables: asℝ₊

    walk = custom(
        θ -> Recurrence([1.0]); inverse = θ -> Convolution([1.0, -1.0]),
        parameter_space = (; σ = asℝ₊), nhistory = 1
    )
    σ = 0.7
    for (block, θ) in (
            (AR(1), (; φ = [0.5], σ)), (MA(1), (; θ = [0.5], σ)),
            (SeasonalAR(1, 4), (; Φ = [0.5], σ)),
            (SeasonalMA(1, 4), (; Θ = [0.5], σ)), (RandomWalk(), (; σ)),
            (WhiteNoise(), (; σ)), (DummySeasonal(4), (; σ)), (walk, (; σ)),
            (chain(MA(1), AR(1; noise = false)), (; θ = [0.3], σ, φ = [0.5])),
            (VMA(2, 1), (θ = fill(0.2, 2, 2, 1), σ = [0.7, 1.5])),
        )
        d = block(θ; length = 12)
        y = rand(StableRNG(1), d)
        e = innovations(block, θ, y)
        s = noise_scale(block, θ)
        @test logpdf(d, y) ≈ sum(logpdf.(Normal.(0, s), e))
        @test (@inferred logpdf(d, y)) isa Float64
    end
end

@testitem "Noise and observations need only DensityInterface" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, observe, link, RandomWalk
    using DensityInterface: DensityInterface, IsDensity, logdensityof
    using Distributions: Distributions, Normal, Poisson, logpdf, quantile
    using Random: Random, AbstractRNG
    using StableRNGs: StableRNG

    # A normal noise model with no Distributions.jl methods.
    struct PlainNormal{T}
        σ::T
    end
    DensityInterface.DensityKind(::PlainNormal) = IsDensity()
    function DensityInterface.logdensityof(d::PlainNormal, x)
        return -(x / d.σ)^2 / 2 - log(d.σ) - log(2π) / 2
    end
    function Random.rand(rng::AbstractRNG, d::PlainNormal, dims::Int...)
        return d.σ .* randn(rng, dims...)
    end

    θ = (φ = [0.5], σ = 2.0)
    plain = AR(1)(θ; length = 30, noise = θ -> PlainNormal(θ.σ))
    normal = AR(1)(θ; length = 30, noise = θ -> Normal(0, θ.σ))
    y = rand(StableRNG(1), plain)
    @test length(y) == 30
    @test logpdf(plain, y) ≈ logpdf(normal, y)

    # An observation model with a density and a quantile only.
    struct PlainPoisson{T}
        λ::T
    end
    DensityInterface.DensityKind(::PlainPoisson) = IsDensity()
    function DensityInterface.logdensityof(d::PlainPoisson, k)
        return logpdf(Poisson(d.λ), k)
    end
    Distributions.quantile(d::PlainPoisson, u) = quantile(Poisson(d.λ), u)
    ε = randn(StableRNG(2), 20)
    obs = (μ, θ) -> PlainPoisson(μ)
    plain_counts = observe(link(RandomWalk(), exp), obs)
    counts = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
    dp = plain_counts((; σ = 0.1); latent = ε, length = 20)
    dc = counts((; σ = 0.1); latent = ε, length = 20)
    k = rand(StableRNG(3), dp)
    @test k == rand(StableRNG(3), dc)
    @test logpdf(dp, k) ≈ logpdf(dc, k)
end

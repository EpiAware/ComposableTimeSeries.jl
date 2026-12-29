@testsnippet BoundModels begin
    using ComposableTimeSeries
    using ComposableTimeSeries: add, AR, chain, Covariates, custom,
        Differencing, DummySeasonal, forecast, innovations, linear_gaussian,
        link, LocalLevelModel, MA, noise_scale, observe, RandomWalk, regress,
        replicate, SeasonalAR, SeasonalMA, simulate, VAR, VMA, WhiteNoise
    using Distributions: Distributions, Distribution, loglikelihood, logpdf,
        Matrixvariate, Multivariate, MultivariateDistribution, Normal, Poisson,
        quantile, TDist
    using StableRNGs: StableRNG
    using GeneralisedFilters: KalmanFilter
    using ForwardDiff: ForwardDiff
end

@testitem "A bound model is a distribution over series" setup = [
    BoundModels,
] begin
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

@testitem "Each series can have a noise scale of its own" setup =
    [BoundModels] begin
    using ComposableTimeSeries: chain, forecast, innovations
    σ, ε = [0.5, 1.0, 2.0], randn(StableRNG(1), 3, 12)
    φ = (; φ = [0.5])
    for (model, θ) in (
            (RandomWalk(), (;)), (AR(1), φ), (ARIMA(1, 1, 0), φ),
            (chain(WhiteNoise(), Differencing(1)), (;)),
        )
        many = replicate(model, 3)
        each = [(; θ..., σ = s) for s in σ]
        Y = @inferred simulate(many, (; θ..., σ), ε)
        @test Y ≈ permutedims(
            reduce(hcat, [simulate(model, each[i], ε[i, :]) for i in 1:3])
        )
        @test innovations(many, (; θ..., σ), Y) ≈ σ .* ε
        @test logpdf(many((; θ..., σ)), Y) ≈
            sum(logpdf(model(each[i]), Y[i, :]) for i in 1:3)
        @test forecast(many((; θ..., σ)), Y, ε[:, 1:4])[3, :] ≈
            forecast(model(each[3]), Y[3, :], ε[3, 1:4])
        @test size(rand(StableRNG(2), many((; θ..., σ); length = 5))) == (3, 5)
    end
    many = replicate(RandomWalk(), 3)
    @test_throws "one for each of 3 series" simulate(many, (; σ = ones(2)), ε)
    @test_throws "is one number" simulate(RandomWalk(), (; σ), ε[1, :])
end

@testitem "A bound model draws several series" setup = [BoundModels] begin
    using Random: rand!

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

@testitem "Every block with noise has normal noise by default" setup = [
    BoundModels,
] begin
    using ComposableRecurrences: Convolution, Recurrence
    using TransformVariables: asℝ₊

    walk = custom(
        θ -> Recurrence([1.0]); inverse = θ -> Convolution([1.0, -1.0]),
        parameter_space = (; σ = asℝ₊), nhistory = 1
    )
    σ = 0.7
    for (block, θ) in (
            (WhiteNoise(), (; σ)), (DummySeasonal(4), (; σ)), (walk, (; σ)),
            (chain(MA(1), AR(1; noise = false)), (; θ = [0.3], σ, φ = [0.5])),
        )
        d = block(θ; length = 12)
        y = rand(StableRNG(1), d)
        e = innovations(block, θ, y)
        s = noise_scale(block, θ)
        @test logpdf(d, y) ≈ sum(logpdf.(Normal.(0, s), e))
        @test (@inferred logpdf(d, y)) isa Float64
    end
end

@testitem "Noise and observations need only DensityInterface" setup = [
    BoundModels,
] begin
    using DensityInterface: DensityInterface, IsDensity, logdensityof
    using Random: Random, AbstractRNG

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

@testitem "Inputs of the wrong size or sign raise errors" setup = [
    BoundModels,
] begin
    θ = (φ = [0.5], σ = 1.0)
    # An input has a value for every step of every series.
    @test_throws DimensionMismatch simulate(
        AR(1), θ, zeros(3); input = [1.0]
    )
    @test_throws DimensionMismatch simulate(
        replicate(AR(1), 2), θ, zeros(2, 3); input = [1.0, 2.0]
    )
    @test_throws DimensionMismatch innovations(
        AR(1), θ, zeros(3); input = [1.0]
    )
    # A scale is one number, not one for each step.
    @test_throws DimensionMismatch simulate(
        AR(1), (φ = [0.5], σ = [1.0, 2.0, 3.0]), ones(3)
    )
    # The bound number of steps is that of the series.
    @test_throws DimensionMismatch logpdf(
        AR(1)(θ; length = 2), [1.0, 2.0, 3.0]
    )
    @test_throws DimensionMismatch logpdf(
        replicate(AR(1), 2)(θ; length = 2), ones(2, 3)
    )

    couplings = fill(0.1, 2, 2, 1)
    kf = KalmanFilter()
    cov = [1.0 0.0; 0.0 1.0]
    for (d, y) in (
            (AR(1)((φ = [0.5], σ = -1.0)), ones(3)),
            (VAR(2, 1)((φ = couplings, σ = [1.0, -1.0])), ones(2, 3)),
            (AR(1)((φ = [0.5], σ = -1.0); filter = kf), ones(3)),
            (
                VAR(2, 1)((φ = couplings, σ = [1.0, -1.0]); filter = kf),
                ones(2, 3),
            ),
            (
                LocalLevelModel()(
                    (level = (; σ = 1.0), irregular = (; σ = -1.0));
                    filter = kf, cov
                ), ones(3),
            ),
        )
        @test_throws DomainError logpdf(d, y)
    end

    counts = observe(RandomWalk(), (μ, θ) -> Poisson(exp(μ)))
    for d in (
            AR(1)(θ), AR(1)(θ; filter = kf),
            counts((; σ = 1.0); latent = Float64[]),
        )
        @test_throws "no observations to score" logpdf(d, Float64[])
    end
end

@testitem "An array without one type of number is read as numbers" begin
    using ComposableTimeSeries: AR, LocalLevelModel, RandomWalk, forecast,
        innovations, link, observe, simulate
    using Distributions: Poisson, logpdf
    using GeneralisedFilters: KalmanFilter
    gappy(x) = convert(Array{Union{Missing, eltype(x)}}, x)
    θ, y, h, u = (φ = [0.5, 0.1], σ = 1.0), [0.3, -0.2, 0.4], [0.1, 0.2],
        [0.5, 0.1, 0.2]
    model = AR(2)
    counts = observe(link(RandomWalk(), exp), (μ, _) -> Poisson(μ))
    level = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    cov, mean = [1.0 0.0; 0.0 0.1], [0.2, 0.0]
    filtered(cov, mean) =
        LocalLevelModel()(level; cov, mean, filter = KalmanFilter())
    calls = (
        "history" => (h -> simulate(model, θ, y; history = h), h),
        "history" => (h -> innovations(model, θ, y; history = h), h),
        "history" => (h -> logpdf(model(θ; history = h), y), h),
        "input" => (u -> simulate(model, θ, y; input = u), u),
        "input" => (u -> logpdf(model(θ; input = u), y), u),
        "draws" => (ε -> simulate(model, θ, ε), y),
        "series" => (y -> innovations(model, θ, y), y),
        "series" => (y -> forecast(model(θ), y, zeros(2)), y),
        "draws" => (ε -> forecast(model(θ), y, ε), zeros(2)),
        "latent draws" => (
            ε -> logpdf(counts((; σ = 0.1); latent = ε), [1, 0, 2]), y,
        ),
        "uniform draws" => (u -> simulate(counts, (; σ = 0.1), y, u), u),
        "initial covariance" => (P -> logpdf(filtered(P, mean), y), cov),
        "initial mean" => (m -> logpdf(filtered(cov, m), y), mean),
    )
    @testset "$name" for (name, (f, x)) in calls
        @test f(gappy(x)) == f(x)
        @test f(convert(Array{Real}, x)) == f(x)
        gap = gappy(x)
        gap[1] = missing
        @test_throws "a missing value in the $name" f(gap)
        none = convert(Array{Union{Nothing, eltype(x)}}, x)
        @test f(none) == f(x)
        none[1] = nothing
        @test_throws "have no common type of number" f(none)
    end
end

@testitem "A value outside the range of a link has no density" setup = [
    BoundModels,
] begin
    using TransformVariables: logistic

    θ = (φ = [0.5], σ = 1.0)
    model = link(AR(1), exp)
    @test (@inferred logpdf(model(θ), [1.0, 0.0, 2.0])) === -Inf
    @test logpdf(model(θ), [1.0, -1.0, 2.0]) === -Inf
    @test isfinite(logpdf(model(θ), [1.0, 0.5, 2.0]))
    ahead(φ) = logpdf(model((φ = [φ], σ = 1.0)), [1.0, 0.0, 2.0])
    @test ForwardDiff.derivative(ahead, 0.5) == 0
    @test logpdf(link(AR(1), logistic)(θ), [0.5, 1.0]) === -Inf
    # Also when the link is not the last block.
    total = chain(link(AR(1), exp), Differencing(1))
    @test logpdf(total(θ), [1.0, 2.0, 1.5]) === -Inf
    @test isfinite(logpdf(total(θ), [1.0, 2.0, 3.5]))
    # There is no noise that gives such a value.
    @test_throws DomainError innovations(model, θ, [1.0, 0.0])
    @test_throws DomainError forecast(model(θ), [1.0, -1.0], zeros(2))
end

@testitem "The density holds at a tiny noise scale" begin
    using ComposableTimeSeries: WhiteNoise, replicate
    using Distributions: Normal, logpdf
    using ForwardDiff: ForwardDiff
    residuals = ([0.5, -1.2, 0.3], zeros(3))
    scales = (1.0e-3, 1.0e-12, 1.0e-100, 1.0f-6, 1.0f-12)
    for σ in scales, e in residuals
        T = typeof(σ)
        y = T.(e)
        loglik(σ) = logpdf(WhiteNoise()((; σ)), y)
        exact(σ) = sum(v -> logpdf(Normal(0, σ), v), y)
        @test loglik(σ) ≈ exact(σ)
        @test ForwardDiff.derivative(loglik, σ) ≈
            ForwardDiff.derivative(exact, σ)
    end
    white(σ, y) = logpdf(WhiteNoise()((; σ)), y)
    @test white(1.0e-200, zeros(3)) ≈ 3 * logpdf(Normal(0, 1.0e-200), 0)
    @test white(1.0e-200, ones(3)) == -Inf
    @test white(0.0, ones(3)) == -Inf
    @test isfinite(white(0.0, zeros(3)))
    # The square of the scale rounds to zero at these log scales.
    two(σ, y) = logpdf(replicate(WhiteNoise(), 2)((; σ = [σ, 1.0])), y)
    for x in (-400.0, -600.0)
        @test ForwardDiff.derivative(x -> white(exp(x), zeros(3)), x) ≈ -3
        @test ForwardDiff.derivative(x -> two(exp(x), zeros(2, 3)), x) ≈ -3
    end
    @test two(0.0, ones(2, 3)) == -Inf
    @test isfinite(two(0.0, zeros(2, 3)))
end

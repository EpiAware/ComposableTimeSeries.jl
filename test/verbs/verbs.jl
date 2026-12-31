@testsnippet VerbLoops begin
    using ComposableTimeSeries: AR, MA, SeasonalAR, SeasonalMA, Differencing,
        RandomWalk, ARIMA, ARIMAX, SARIMA, chain, add, replicate, link, observe,
        simulate, innovations, parameter_space
    using Distributions: Normal, Poisson, logpdf, quantile
    using StableRNGs: StableRNG

    # The product of two lag polynomials, as coefficient vectors from lag 0.
    function polymul(a, b)
        c = zeros(length(a) + length(b) - 1)
        for i in eachindex(a), j in eachindex(b)
            c[i + j - 1] += a[i] * b[j]
        end
        return c
    end
    spread(c, s) = [l % s == 0 ? c[l ÷ s] : 0.0 for l in 1:(length(c) * s)]

    # a(B) y_t = m(B) u_t from zero starting values, by a loop over time.
    function arma_loop(a, m, u)
        y = zero(u)
        for t in eachindex(u)
            ma = sum(m[k + 1] * u[t - k] for k in 0:min(t - 1, length(m) - 1))
            ar = sum(
                a[k + 1] * y[t - k] for k in 1:min(t - 1, length(a) - 1);
                init = 0.0
            )
            y[t] = ma - ar
        end
        return y
    end
    difference_poly(d, s) = foldl(
        (p, _) -> polymul(p, vcat(1.0, spread([-1.0], s))), 1:d; init = [1.0]
    )
end

@testitem "ARIMA matches a hand loop" setup = [VerbLoops] begin
    rng = StableRNG(11)
    θ = (θ = [0.4, -0.1], σ = 0.8, φ = [0.5, -0.2])
    ε = randn(rng, 60)
    m = ARIMA(2, 1, 2)
    y = simulate(m, θ, ε)
    a = polymul(vcat(1.0, -θ.φ), difference_poly(1, 1))
    @test y ≈ arma_loop(a, vcat(1.0, θ.θ), θ.σ .* ε)
    @test innovations(m, θ, y) ≈ θ.σ .* ε
    @test logpdf(m(θ), y) ≈ sum(logpdf.(Normal(0, θ.σ), θ.σ .* ε))
    @test logpdf(m(θ), y) ≈ logpdf(m(θ; noise = θ -> Normal(0, θ.σ)), y)
    hand = chain(MA(2), AR(2; noise = false), Differencing(1))
    @test simulate(hand, θ, ε) == y
    @test parameter_space(hand) == parameter_space(m)
end

@testitem "SARIMA matches a hand loop" setup = [VerbLoops] begin
    rng = StableRNG(12)
    θ = (θ = [0.3], σ = 1.2, Θ = [0.4], φ = [0.5], Φ = [-0.3])
    ε = randn(rng, 80)
    m = SARIMA((1, 1, 1), (1, 1, 1), 4)
    y = simulate(m, θ, ε)
    a = polymul(
        polymul(vcat(1.0, -θ.φ), vcat(1.0, -spread(θ.Φ, 4))),
        polymul(difference_poly(1, 1), difference_poly(1, 4))
    )
    mm = polymul(vcat(1.0, θ.θ), vcat(1.0, spread(θ.Θ, 4)))
    @test y ≈ arma_loop(a, mm, θ.σ .* ε)
    @test innovations(m, θ, y) ≈ θ.σ .* ε
    @test simulate(SeasonalAR(1, 4), (Φ = θ.Φ, σ = 1.0), ε) ≈
        arma_loop(vcat(1.0, -spread(θ.Φ, 4)), [1.0], ε)
    @test simulate(SeasonalMA(1, 4), (Θ = θ.Θ, σ = 1.0), ε) ≈
        arma_loop([1.0], vcat(1.0, spread(θ.Θ, 4)), ε)
end

@testitem "add sums its blocks" setup = [VerbLoops] begin
    rng = StableRNG(13)
    m = add(level = RandomWalk(), cycle = AR(2))
    θ = (level = (; σ = 0.5), cycle = (φ = [0.5, -0.2], σ = 1.0))
    ε = (level = randn(rng, 40), cycle = randn(rng, 40))
    x = randn(rng, 40)
    y = simulate(m, θ, ε; input = x)
    @test y ≈ simulate(RandomWalk(), θ.level, ε.level; input = x) .+
        simulate(AR(2), θ.cycle, ε.cycle; input = x)
    @test y ≈ cumsum(0.5 .* ε.level .+ x) .+
        arma_loop([1.0, -0.5, 0.2], [1.0], ε.cycle .+ x)
    @test keys(parameter_space(m)) == (:level, :cycle)
    @test_throws ArgumentError innovations(m, θ, y)
    @test_throws ArgumentError logpdf(m(θ; noise = θ -> Normal(0, 1)), y)
    @test_throws ArgumentError add()
end

@testitem "replicate runs series as rows" setup = [VerbLoops] begin
    rng = StableRNG(14)
    m = ARIMA(1, 1, 1)
    θ = (θ = [0.3], σ = 0.7, φ = [0.6])
    E = randn(rng, 3, 30)
    Y = simulate(replicate(m, 3), θ, E)
    for i in 1:3
        @test Y[i, :] ≈ simulate(m, θ, E[i, :])
    end
    @test innovations(replicate(m, 3), θ, Y) ≈ θ.σ .* E
    ℓ = sum(logpdf.(Normal(0, θ.σ), θ.σ .* E))
    @test logpdf(replicate(m, 3)(θ), Y) ≈ ℓ
    @test_throws DimensionMismatch simulate(replicate(m, 2), θ, E)
    @test_throws DimensionMismatch simulate(replicate(m, 3), θ, E[1, :])
    @test_throws ArgumentError replicate(m, 0)
end

@testitem "link and observe" setup = [VerbLoops] begin
    rng = StableRNG(15)
    θ = (φ = [0.6], σ = 0.4)
    ε, u = randn(rng, 30), rand(rng, 30)
    m = link(AR(1), exp)
    μ = simulate(m, θ, ε)
    @test μ ≈ exp.(arma_loop([1.0, -0.6], [1.0], 0.4 .* ε))
    @test innovations(m, θ, μ) ≈ 0.4 .* ε
    o = observe(m, (μ, θ) -> Poisson(μ))
    y = simulate(o, θ, ε, u)
    @test y == quantile.(Poisson.(μ), u)
    @test logpdf(o(θ; latent = ε), y) ≈ sum(logpdf.(Poisson.(μ), y))
    @test_throws ArgumentError logpdf(o(θ; latent = ε), Int[])
    @test keys(parameter_space(o)) == (:φ, :σ)
end

@testitem "A linked log likelihood is the density of the series" setup = [
    VerbLoops,
] begin
    rng = StableRNG(18)
    θ = (θ = Float64[], σ = 0.5, φ = [0.6])
    m = link(ARIMA(1, 0, 0), exp)
    y = simulate(m, θ, randn(rng, 30))
    z = log.(y)
    e = z .- vcat(0.0, 0.6 .* z[1:(end - 1)])
    @test logpdf(m(θ), y) ≈ sum(logpdf.(Normal(0, 0.5), e)) - sum(z)
    @test logpdf(m(θ), y) ≈ logpdf(ARIMA(1, 0, 0)(θ), z) - sum(log.(y))
end

@testsnippet NoJacobian begin
    import ComposableTimeSeries
    struct Doubler end
    struct Halver end
    (::Doubler)(x) = 2x
    (::Halver)(x) = x / 2
    ComposableTimeSeries.inverse(::Doubler) = Halver()
    ComposableTimeSeries.inverse(::Halver) = Doubler()
end

@testitem "blocks lists a model in the order it runs" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, MA, Differencing, RandomWalk, WhiteNoise,
        add, blocks, chain, link, nhistory, parameter_space, replicate

    bs = @inferred blocks(ARIMA(2, 1, 1))
    @test bs === (MA(1), AR(2; noise = false), Differencing(1))
    @test (@inferred blocks(AR(2))) === (AR(2),)
    nested = chain(chain(MA(1), AR(1; noise = false)), Differencing(2))
    @test (@inferred blocks(nested)) ===
        (MA(1), AR(1; noise = false), Differencing(2))
    linked = link(ARIMA(1, 1, 0), exp)
    @test Base.front(@inferred blocks(linked)) === blocks(ARIMA(1, 1, 0))
    @test (@inferred blocks(replicate(ARIMA(2, 1, 1), 3))) === bs
    both = add(level = RandomWalk(), noise = WhiteNoise())
    @test (@inferred blocks(both)) === (both,)
    for m in (ARIMA(2, 1, 1), SARIMA((1, 0, 1), (1, 1, 0), 12))
        names = map(b -> keys(parameter_space(b)), blocks(m))
        @test Tuple(Iterators.flatten(names)) ==
            keys(parameter_space(m))
        @test map(nhistory, blocks(m)) == nhistory(m)
    end
end

@testitem "A link needs an inverse only for a density" setup =
    [VerbLoops, NoJacobian] begin
    using ChangesOfVariables: ChangesOfVariables
    using InverseFunctions: setinverse
    θ, z = (φ = [0.6], σ = 0.4), randn(StableRNG(1), 8)
    path = simulate(AR(1), θ, z)
    # A floor on the path that is close to the identity well above it.
    softplus(x) = log1p(exp(4x)) / 4
    m = link(AR(1), softplus)
    @test (@inferred simulate(m, θ, z)) ≈ softplus.(path)
    counts = observe(m, (μ, θ) -> Poisson(μ))
    y = fill(1, 8)
    @test logpdf(counts(θ; latent = z), y) ≈
        sum(logpdf.(Poisson.(softplus.(path)), y))
    for f in (() -> innovations(m, θ, softplus.(path)), () -> logpdf(m(θ), y))
        @test_throws ["softplus", "no inverse", "setinverse"] f()
    end

    # An inverse without its log Jacobian, and then with it.
    unsoftplus(y) = log(expm1(4y)) / 4
    inverted = link(AR(1), setinverse(softplus, unsoftplus))
    series = softplus.(path)
    @test simulate(inverted, θ, z) ≈ series
    @test_throws "no log Jacobian" logpdf(inverted(θ), series)
    @test_throws "no log Jacobian" logpdf(link(AR(1), Doubler())(θ), 2 .* path)
    ChangesOfVariables.with_logabsdet_jacobian(::typeof(unsoftplus), y) =
        (unsoftplus(y), -log(-expm1(-4y)))
    slopes = @. exp(4path) / (1 + exp(4path))
    @test logpdf(inverted(θ), series) ≈
        logpdf(AR(1)(θ), path) - sum(log, slopes)
    @test innovations(inverted, θ, series) ≈ 0.4 .* z
end

@testitem "A chain can start with a sum" setup = [VerbLoops] begin
    using ComposableTimeSeries: Differencing, Spline, forecast
    using Random: Xoshiro
    both = add(level = RandomWalk(), cycle = AR(1))
    θ = (level = (; σ = 0.5), cycle = (φ = [0.6], σ = 0.4))
    z = (level = randn(StableRNG(1), 8), cycle = randn(StableRNG(2), 8))
    softplus(x) = log1p(exp(x))
    m = link(both, softplus)
    path = softplus.(simulate(both, θ, z))
    @test (@inferred simulate(m, θ, z)) ≈ path
    @test keys(parameter_space(m)) == (:level, :cycle)
    history = (level = [1.0], cycle = [-2.0])
    @test simulate(m, θ, z; history) ≈
        softplus.(simulate(both, θ, z; history))
    @test rand(Xoshiro(1), m(θ; length = 8)) ≈
        softplus.(rand(Xoshiro(1), both(θ; length = 8)))
    # A draw for each coefficient of a curve and not for each step.
    curve = chain(both, Spline(20; every = 5))
    @test length(rand(Xoshiro(1), curve(θ; length = 20))) == 20
    @test simulate(chain(both, Differencing(1)), θ, z) ≈
        cumsum(simulate(both, θ, z))

    counts = observe(m, (μ, θ) -> Poisson(μ))
    y = fill(1, 8)
    @test logpdf(counts(θ; latent = z), y) ≈ sum(logpdf.(Poisson.(path), y))
    # Steps ahead carry on from the draws.
    ahead = (level = [0.3, -0.2], cycle = [1.0, 0.5])
    u = [0.4, 0.8]
    longer = simulate(m, θ, map(vcat, z, ahead))
    @test forecast(counts(θ; latent = z), y, ahead, u) ==
        quantile.(Poisson.(longer[9:10]), u)

    # Without its inverse the series has no density, whatever follows the sum.
    for model in (m, link(both, exp)), f in (
                () -> logpdf(model(θ), path), () -> innovations(model, θ, path),
                () -> forecast(model(θ), path, ahead),
            )
        @test_throws ["starts with a sum", "`observe`"] f()
    end
    @test_throws "no value for `cycle`" simulate(m, θ[(:level,)], z)
    @test_throws "cannot hold a sum" replicate(m, 2)
end

@testitem "Verbs throw clear errors" setup = [VerbLoops] begin
    @test_throws "first block of a chain" chain(
        AR(1), add(a = AR(1; noise = false))
    )
    s = add(level = RandomWalk(), cycle = AR(1))
    θs = (level = (; σ = 1.0), cycle = (φ = [0.5], σ = 1.0))
    @test_throws ArgumentError simulate(s, θs, (; level = [1.0]))
    @test_throws ArgumentError simulate(s, (; level = θs.level), θs)
    clash = observe(
        AR(1), (μ, θ) -> Normal(μ, 1.0);
        parameter_space = (; σ = parameter_space(AR(1)).σ)
    )
    @test_throws ArgumentError parameter_space(clash)
    r = replicate(ARIMA(1, 0, 0), 2)
    θr = (θ = Float64[], σ = 1.0, φ = [0.5])
    @test_throws DimensionMismatch simulate(
        r, θr, ones(2, 3); history = (zeros(3, 0), zeros(3, 1), zeros(3, 0))
    )
    @test_throws ArgumentError replicate(r, 2)
    @test_throws ArgumentError replicate(s, 2)
    @test_throws ArgumentError chain(MA(1), AR(1))
    @test_throws ArgumentError parameter_space(
        chain(AR(1), AR(1; noise = false))
    )
    @test_throws ArgumentError logpdf(
        AR(1; noise = false)((; φ = [0.5])), [1.0]
    )
    @test_throws ArgumentError chain()
    counts = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
    @test_throws DimensionMismatch simulate(
        counts, (; σ = 0.1), ones(3), fill(0.5, 9)
    )
    @test_throws ArgumentError SeasonalAR(1, 0)
    @test_throws ArgumentError Differencing(1; period = 0)
    m = ARIMA(1, 1, 0)
    θ = (θ = Float64[], σ = 1.0, φ = [0.5])
    @test_throws DimensionMismatch simulate(m, θ, [1.0]; history = ([0.0],))
    # The AR step gives 0.5 * 2 + 1 = 2, and the sum adds it to 3.
    h = (Float64[], [2.0], [3.0])
    @test simulate(m, θ, [1.0]; history = h) ≈ [5.0]
end

@testitem "Models are type stable from unconstrained values" setup = [
    VerbLoops,
] begin
    using TransformVariables: as, dimension, transform_and_logjac
    rng = StableRNG(16)
    y, input = randn(rng, 40), randn(rng, 2, 40)
    function objective(model, x, y, input)
        θ, lj = transform_and_logjac(as(parameter_space(model)), x)
        return logpdf(model(θ; input), y) + lj
    end
    for (model, y, input) in (
            (AR(2), y, nothing), (MA(2), y, nothing),
            (RandomWalk(), y, nothing), (ARIMA(2, 1, 1), y, nothing),
            (SARIMA((1, 0, 1), (1, 1, 0), 4), y, nothing),
            (link(ARIMA(1, 0, 0), identity), y, nothing),
            (link(ARIMA(1, 0, 0), exp), exp.(y), nothing),
            (ARIMAX(1, 1, 1, 2; max_lag = 1), y, input),
        )
        x = randn(rng, dimension(as(parameter_space(model))))
        @test (@inferred objective(model, x, y, input)) isa Float64
    end
    s = add(level = RandomWalk(), cycle = AR(1))
    θs = (level = (; σ = 1.0), cycle = (φ = [0.5], σ = 1.0))
    εs = (level = y, cycle = y)
    @test (@inferred simulate(s, θs, εs)) isa Vector{Float64}
end

@testitem "An ARIMA takes a mean" setup = [VerbLoops] begin
    using ComposableTimeSeries: Covariates, forecast, regress
    rng = StableRNG(11)
    y = 100 .+ randn(rng, 30)
    θ, μ = (θ = [0.3], σ = 1.2, φ = [0.6]), 98.0
    with_mean, plain = ARIMA(1, 0, 1; mean = true), ARIMA(1, 0, 1)
    d = with_mean((; θ..., μ))
    @test logpdf(d, y) ≈ logpdf(plain(θ), y .- μ)
    ones_as_covariate = regress(plain, Covariates(1))(
        (; θ..., β = [μ;;]);
        input = ones(1, 30)
    )
    @test logpdf(d, y) ≈ logpdf(ones_as_covariate, y)
    @test forecast(d, y, zeros(4)) ≈ μ .+ forecast(plain(θ), y .- μ, zeros(4))

    # With differencing it is the mean change, so a drift.
    ε = randn(rng, 30)
    drift = (; θ..., μ = 0.5)
    walk = ARIMA(1, 1, 1; mean = true)
    path = simulate(walk, drift, ε)
    @test path ≈ cumsum(0.5 .+ simulate(plain, θ, ε))
    @test innovations(walk, drift, path) ≈ 1.2 .* ε
    seasonal = SARIMA((1, 1, 1), (0, 1, 0), 4; mean = true)
    @test simulate(seasonal, drift, ε) ≈ simulate(
        SARIMA((0, 1, 0), (0, 1, 0), 4), (; σ = 1.0),
        0.5 .+ simulate(plain, θ, ε)
    )
    @test keys(parameter_space(ARIMAX(1, 0, 0, 1; mean = true))) ==
        (:θ, :σ, :φ, :μ, :β)
end

@testitem "Parameter values are checked against the model" setup =
    [VerbLoops] begin
    using ComposableTimeSeries: DummySeasonal, TrigSeasonal,
        WhiteNoise, build, VAR
    ε = randn(StableRNG(12), 20)
    short, full = (σ = 1.2, φ = [0.6]), (θ = Float64[], σ = 1.2, φ = [0.6])
    model = ARIMA(1, 0, 0)
    y = simulate(model, full, ε)
    @test simulate(model, short, ε) == y
    @test innovations(model, short, y) ≈ 1.2 .* ε
    @test logpdf(model(short), y) == logpdf(model(full), y)
    @test keys(build(model, short)) == (:forward, :inverse)
    seen = observe(model, (μ, θ) -> Normal(μ, θ.σ))
    @test logpdf(seen(short; latent = ε), y) ==
        logpdf(seen(full; latent = ε), y)
    @test simulate(VAR(2, 0), (; σ = [1.0, 2.0]), ones(2, 3)) ==
        repeat([1.0, 2.0], 1, 3)
    @test eltype(simulate(model, (σ = 1.0f0, φ = [0.6f0]), Float32.(ε))) ==
        Float32
    # The check is on the types alone when nothing is left out.
    @test (@inferred model(full)) isa Any

    @test_throws "`φ` is not in this model, which takes `σ`" RandomWalk()(short)
    @test_throws "`φ` is not in this model" simulate(RandomWalk(), short, ε)
    @test_throws "`a` and `b` are not in" WhiteNoise()((σ = 1.0, a = 1, b = 2))
    @test_throws "there is no value for `θ`" ARIMA(1, 0, 1)(short)
    @test_throws "named tuple" AR(1)([0.5, 1.0])
    # The blocks of a sum have their own.
    both = add(ar = AR(1), noise = WhiteNoise())
    @test_throws "no value for `σ`" both(
        (ar = (; φ = [0.6]), noise = (; σ = 1.0))
    )
    @test_throws "no value for `noise`" both((; ar = short))
    # Without draws nothing reads the noise scale.
    arima = ARIMA(1, 1, 1)
    given = (φ = [0.6], θ = [0.3])
    scaled = (; given..., σ = 2.0)
    @test (@inferred simulate(arima, given, nothing; input = ε)) ==
        simulate(arima, scaled, nothing; input = ε)
    for block in (RandomWalk(), WhiteNoise(), DummySeasonal(4))
        @test simulate(block, (;), nothing; input = ε) ==
            simulate(block, (; σ = 2.0), nothing; input = ε)
    end
    ups = (ar = (; φ = [0.6]), noise = (;))
    @test simulate(both, ups, (ar = nothing, noise = nothing); input = ε) ==
        simulate(AR(1), (; φ = [0.6]), nothing; input = ε) .+ ε
    counts = observe(AR(1), (μ, θ) -> Poisson(exp(μ)))
    u = fill(0.5, length(ε))
    @test simulate(counts, (; φ = [0.6]), nothing, u; input = ε) ==
        simulate(counts, short, nothing, u; input = ε)
    @test_throws "no value for `σ`" simulate(arima, given, ε)
    @test_throws "φ" simulate(AR(1), (;), nothing; input = ε)
    @test_throws "no value for `σ`" simulate(TrigSeasonal(4), (;), nothing)
    # A noise model can read more.
    wide = AR(1)((; short..., ν = 2.0); noise = θ -> Normal(0, θ.σ * θ.ν))
    @test logpdf(wide, y) ≈ logpdf(AR(1)((σ = 2.4, φ = [0.6])), y)
end

@testitem "A history leaves out the blocks without one" setup =
    [VerbLoops] begin
    using ComposableTimeSeries: Covariates, WhiteNoise, forecast, regress
    ε = [0.5, -0.2, 0.1]
    walk, θ = link(RandomWalk(), exp), (; σ = 1.0)
    y = exp.(cumsum(ε) .+ 2)
    for history in (
            [2.0], ([2.0],), ([2.0], ()), ([2.0], nothing), ([2.0], Float64[]),
        )
        @test simulate(walk, θ, ε; history) ≈ y
        @test innovations(walk, θ, y; history) ≈ ε
        @test forecast(walk(θ; history), y, zeros(2)) ≈ [y[end], y[end]]
        counts = observe(walk, (μ, θ) -> Poisson(μ))
        @test simulate(counts, θ, ε, fill(0.5, 3); history) ==
            quantile.(Poisson.(y), 0.5)
    end
    arima, φ = ARIMA(1, 1, 0), (σ = 1.0, φ = [0.5])
    full = simulate(arima, φ, ε; history = (Float64[], [0.2], [3.0]))
    @test simulate(arima, φ, ε; history = ([0.2], [3.0])) == full
    many = replicate(arima, 2)
    @test simulate(many, φ, [ε ε]'; history = ([0.2; 0.2;;], [3.0; 3.0;;])) ≈
        [full full]'
    regression = regress(arima, Covariates(1))
    x, β = ones(1, 3), [2.0;;]
    @test simulate(
        regression, (; φ..., β), ε; input = x,
        history = ((([0.2], [3.0])),)
    ) ≈ full .+ 2
    both = add(walk = RandomWalk(), noise = WhiteNoise())
    θs, εs = (walk = θ, noise = θ), (walk = ε, noise = ε)
    @test simulate(both, θs, εs; history = (; walk = [2.0])) ≈
        cumsum(ε) .+ 2 .+ ε

    # The history of a regression is a tuple, which can look like one for each
    # block.
    lagged = link(regress(AR(1), Covariates(1; max_lag = 1)), exp)
    θl, h = (; φ..., β = [2.0 1.0]), ([0.2], [3.0;;])
    @test_throws "`(h,)`" simulate(lagged, θl, ε; input = x, history = h)
    @test simulate(lagged, θl, ε; input = x, history = (h,)) ≈ exp.(
        simulate(first(lagged.blocks), θl, ε; input = x, history = h)
    )
    @test_throws "2 of the 3 blocks start from past values" simulate(
        arima, φ, ε; history = [3.0]
    )
    @test_throws "no entry `walk`" simulate(both, θs, εs; history = (;))
end

@testitem "A model prints on one line" setup = [VerbLoops] begin
    using ComposableTimeSeries: Covariates, Cycle, GARCH, INGARCH, LocalTrend,
        StochasticVolatility, TrigSeasonal, VAR, WhiteNoise, loadings, regress
    for (model, text) in (
            (
                AR(2; noise = false, stationary = true),
                "AR(2; noise = false, stationary = true)",
            ),
            (SeasonalMA(1, 4), "SeasonalMA(1, 4)"),
            (LocalTrend(; damped = true), "LocalTrend(damped = true)"),
            (TrigSeasonal(12), "TrigSeasonal(12)"),
            (
                TrigSeasonal(365.25; harmonics = 1:3),
                "TrigSeasonal(365.25; harmonics = 1:3)",
            ),
            (VAR(2, 1; noise = false), "VAR(2, 1; noise = false)"),
            (ETS(:A, :Ad, :A; period = 4), "ETS(:A, :Ad, :A; period = 4)"),
            (
                ARIMA(1, 1, 0; mean = true),
                "chain(MA(0), AR(1; noise = false), Mean(), Differencing(1))",
            ),
            (
                chain(link(AR(1), exp), Differencing(1; period = 7)),
                "chain(link(AR(1), exp), Differencing(1; period = 7))",
            ),
            (
                add(a = Cycle(), b = WhiteNoise()),
                "add(a = Cycle(), b = WhiteNoise())",
            ),
            (
                regress(replicate(AR(1), 3), Covariates(2)),
                "regress(replicate(AR(1), 3), Covariates(2))",
            ),
            (
                loadings(replicate(AR(1), 2), 2, 5),
                "loadings(replicate(AR(1), 2), 2, 5)",
            ),
            (
                INGARCH(1, 1; loglinear = true),
                "INGARCH(1, 1; loglinear = true)",
            ),
            (
                observe(GARCH(1, 1), (v, θ) -> Normal(0, sqrt(v))),
                "observe(GARCH(1, 1), …)",
            ),
            (StochasticVolatility(2), "StochasticVolatility(2)"),
        )
        @test repr(model) == text
        @test repr(MIME"text/plain"(), model) == text
    end
    d = AR(1)((φ = [0.5], σ = 2.0); length = 30)
    @test repr(d) == "AR(1) with φ = [0.5], σ = 2.0, 30 steps"
    @test repr(MIME"text/plain"(), d) == repr(d)
    wide = VAR(3, 1)((φ = zeros(3, 3, 1), σ = ones(3)))
    @test repr(wide) ==
        "VAR(3, 1) with φ = 3×3×1 Array{Float64, 3}, σ = [1.0, 1.0, 1.0]"
end

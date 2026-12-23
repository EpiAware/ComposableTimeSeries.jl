@testsnippet VerbLoops begin
    using ComposableTimeSeries: AR, MA, Differencing,
        RandomWalk, ARIMA, SARIMA, chain, add, replicate, link, observe,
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
    @test simulate(AR(1; period = 4), (Φ = θ.Φ, σ = 1.0), ε) ≈
        arma_loop(vcat(1.0, -spread(θ.Φ, 4)), [1.0], ε)
    @test simulate(MA(1; period = 4), (Θ = θ.Θ, σ = 1.0), ε) ≈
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

@testitem "Verbs throw clear errors" setup = [VerbLoops, NoJacobian] begin
    @test_throws ArgumentError link(AR(1), x -> x^2 + 1)
    @test_throws ArgumentError chain(add(a = AR(1)), AR(1; noise = false))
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
    # A function with an inverse but no log Jacobian is rejected by `link`.
    @test_throws ArgumentError link(AR(1), Doubler())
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
    @test_throws ArgumentError AR(1; period = 0)
    @test_throws ArgumentError SARIMA((1, 0, 0), (1, 0, 0), 1)
    @test keys(parameter_space(AR(1; period = 1))) == (:φ, :σ)
    @test keys(parameter_space(AR(1; period = 4))) == (:Φ, :σ)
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
    y = randn(rng, 40)
    function objective(model, x, y)
        θ, lj = transform_and_logjac(as(parameter_space(model)), x)
        return logpdf(model(θ), y) + lj
    end
    for model in (
            ARIMA(2, 1, 1), SARIMA((1, 0, 1), (1, 1, 0), 4),
            link(ARIMA(1, 0, 0), identity),
        )
        x = randn(rng, dimension(as(parameter_space(model))))
        @test (@inferred objective(model, x, y)) isa Float64
    end
    positive = link(ARIMA(1, 0, 0), exp)
    x = randn(rng, dimension(as(parameter_space(positive))))
    @test (@inferred objective(positive, x, exp.(y))) isa Float64
    s = add(level = RandomWalk(), cycle = AR(1))
    θs = (level = (; σ = 1.0), cycle = (φ = [0.5], σ = 1.0))
    εs = (level = y, cycle = y)
    @test (@inferred simulate(s, θs, εs)) isa Vector{Float64}
end

@testitem "Models run on device arrays" setup = [VerbLoops] begin
    using Adapt: adapt
    using ComposableTimeSeries: build
    using JLArrays: JLArray
    rng = StableRNG(17)
    ε = randn(rng, 30)
    for (model, θ) in (
            (ARIMA(2, 1, 1), (θ = [0.3], σ = 0.7, φ = [0.5, -0.2])),
            (
                SARIMA((1, 0, 1), (1, 1, 0), 4),
                (θ = [0.3], σ = 0.7, Θ = Float64[], φ = [0.5], Φ = [0.2]),
            ),
        )
        ops = adapt(JLArray, build(model, θ))
        y = simulate(model, θ, ε)
        yd = simulate(model, θ, JLArray(ε); operators = ops)
        @test yd isa JLArray
        @test Array(yd) ≈ y
        @test Array(innovations(model, θ, yd; operators = ops)) ≈ θ.σ .* ε
    end
end

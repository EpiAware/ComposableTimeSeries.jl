@testsnippet Correlated begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, RandomWalk, VAR, correlate, innovations,
        noise_scale, parameter_space, replicate, simulate, statespace
    using Distributions: LKJ, LKJCholesky, MvNormal, Normal, logpdf
    using LinearAlgebra: Diagonal, I, Symmetric, cholesky
    using StableRNGs: StableRNG
    using TransformVariables: as, asℝ₊, dimension, transform

    Ω = [1.0 0.6; 0.6 1.0]
    U = cholesky(Ω).U
    σ = [0.5, 2.0]
    Σ = Symmetric(Diagonal(σ) * Ω * Diagonal(σ))
    φ = reshape([0.5 0.2; 0.0 0.5], 2, 2, 1)
end

@testitem "Correlated noise has the covariance it is given" setup =
    [Correlated] begin
    rng = StableRNG(1)
    plain, model = VAR(2, 1), correlate(VAR(2, 1))
    θ = (; φ, σ, U)
    @test keys(transform(as(parameter_space(model)), zeros(7))) == keys(θ)
    y, history = randn(rng, 2, 30), randn(rng, 2, 1)
    normal = MvNormal(Σ)
    byhand = sum(
        logpdf(normal, e)
            for e in eachcol(innovations(plain, (; φ, σ), y; history))
    )
    @test logpdf(model(θ; history), y) ≈ byhand
    # As with that law for the noise.
    @test byhand ≈ logpdf(plain((; φ, σ); history, noise = _ -> normal), y)

    ε = randn(rng, 2, 30)
    path = simulate(model, θ, ε; history)
    @test innovations(model, θ, path; history) ≈ σ .* (U' * ε)
    @test noise_scale(model, θ) * noise_scale(model, θ)' ≈ Σ
    @test rand(StableRNG(2), model(θ; length = 30)) ==
        simulate(model, θ, randn(StableRNG(2), 2, 30))

    # Without correlation it is the block.
    alone = (; φ, σ, U = [1.0 0.0; 0.0 1.0])
    @test simulate(model, alone, ε) ≈ simulate(plain, (; φ, σ), ε)
    @test logpdf(model(alone), y) ≈ logpdf(plain((; φ, σ)), y)
    # A sampler can round a scale to zero, where there is no density.
    none = logpdf(model((; φ, σ = [0.0, 1.0], U)), y)
    @test none == logpdf(plain((; φ, σ = [0.0, 1.0])), y)
end

@testitem "A function gives the correlation of the series" setup =
    [Correlated] begin
    distance = [abs(i - j) for i in 1:3, j in 1:3]
    near = correlate(
        θ -> exp.(-distance ./ θ.ℓ), replicate(AR(1), 3);
        parameters = (; ℓ = asℝ₊)
    )
    @test keys(parameter_space(near)) == (:φ, :σ, :ℓ)
    y = randn(StableRNG(3), 3, 20)
    e = y .- 0.5 .* [zeros(3) y[:, 1:19]]
    # One scale for all the series, or one each.
    for scale in (0.7, [0.7, 1.5, 0.2])
        S = Diagonal(scale .* ones(3))
        normal = MvNormal(Symmetric(S * exp.(-distance ./ 2) * S))
        d = near((φ = [0.5], σ = scale, ℓ = 2.0))
        @test logpdf(d, y) ≈ sum(logpdf(normal, x) for x in eachcol(e))
    end
end

@testitem "Correlated noise goes through the verbs" setup = [Correlated] begin
    using ComposableTimeSeries: Covariates, Differencing, LocalTrend,
        TrigSeasonal, add, chain, forecast, link, loadings, observe, regress
    using Distributions: Poisson
    rng = StableRNG(4)
    walks = correlate(replicate(RandomWalk(), 2))
    θ, ε = (; σ = 0.3, U), randn(rng, 2, 12)
    noise = 0.3 .* (U' * ε)
    path = cumsum(noise; dims = 2)
    @test simulate(walks, θ, ε) ≈ path
    @test simulate(chain(walks, Differencing(1)), θ, ε) ≈
        cumsum(path; dims = 2)
    linked = link(walks, exp)
    @test simulate(linked, θ, ε) ≈ exp.(path)
    @test logpdf(linked(θ), exp.(path)) ≈ logpdf(walks(θ), path) - sum(path)

    β, X = fill(2.0, 1, 1), randn(rng, 1, 12)
    @test simulate(
        regress(walks, Covariates(1)), (; θ..., β), ε; input = X
    ) ≈ path .+ 2 .* X
    Λ = [1.0 0.0; 0.5 1.0; 2.0 0.1]
    @test simulate(loadings(walks, 2, 3), (; θ..., Λ), ε) ≈ Λ * path
    counts = fill(1.0, 2, 12)
    seen = observe(linked, (μ, θ) -> Poisson(μ))
    @test logpdf(seen(θ; latent = ε), counts) ≈
        sum(logpdf.(Poisson.(exp.(path)), counts))
    both = add(near = walks, own = replicate(AR(1), 2))
    parts = (near = θ, own = (φ = [0.4], σ = 1.0))
    @test simulate(both, parts, (near = ε, own = ε)) ≈
        path .+ simulate(replicate(AR(1), 2), parts.own, ε)

    next = randn(rng, 2, 3)
    @test forecast(walks(θ), path, next) ≈
        path[:, end] .+ cumsum(0.3 .* (U' * next); dims = 2)
    trend = correlate(LocalTrend())
    @test statespace(trend, (; σ_level = 0.5, σ_slope = 2.0, U)).Q ≈ Σ
    # The one harmonic of period 3 has two states, which share its scale.
    season = correlate(TrigSeasonal(3))
    @test statespace(season, (; σ = [0.5], U)).Q ≈ 0.25 .* Ω
end

@testitem "A filter scores correlated noise" setup = [Correlated] begin
    using GeneralisedFilters: KalmanFilter
    y = randn(StableRNG(5), 2, 6)
    A = φ[:, :, 1]
    P = reduce((P, _) -> A * P * A' + Σ, 1:500; init = zeros(2, 2))
    joint = zeros(12, 12)
    for i in 1:6, j in 1:i
        rows, columns = (2i - 1):2i, (2j - 1):2j
        joint[rows, columns] = A^(i - j) * P
        joint[columns, rows] = joint[rows, columns]'
    end
    d = correlate(VAR(2, 1))((; φ, σ, U); filter = KalmanFilter())
    @test logpdf(d, y) ≈ logpdf(MvNormal(Symmetric(joint)), vec(y))
end

@testitem "Correlations have priors" setup = [Correlated] begin
    using Distributions: Exponential, Uniform
    using ForwardDiff: ForwardDiff
    using InferenceAdapters: extra_logprior, parameter_rows,
        reconstruct_rows, to_wren
    using TransformVariables: corr_cholesky_factor
    using Wren: Wren
    factor(r) = transform(corr_cholesky_factor(3), atanh.(r))
    model = correlate(replicate(AR(1), 3))
    r = [0.3, -0.5, 0.2]
    θ = (φ = [0.5], σ = [0.5, 1.0, 2.0], U = factor(r))
    d = model(θ; priors = (; U = LKJCholesky(3, 1.5)))
    rows = filter(row -> row.prior !== nothing, parameter_rows(d))
    @test [row.name for row in rows] == [Symbol("U.partial[$i]") for i in 1:3]
    @test [row.value for row in rows] ≈ r
    @test (@inferred reconstruct_rows(d, r)).θ.U ≈ θ.U
    # The density of the matrix, through its elements as a function of `r`.
    function elements(r)
        M = factor(r)' * factor(r)
        return [M[1, 2], M[1, 3], M[2, 3]]
    end
    J = ForwardDiff.jacobian(elements, r)
    @test sum(logpdf(row.prior, row.value) for row in rows) ≈
        logpdf(LKJ(3, 1.5), θ.U' * θ.U) + sum(log, [J[i, i] for i in 1:3])
    # Two series have the one correlation.
    two = correlate(VAR(2, 1))((; φ, σ, U); priors = (; U = Uniform(-1, 1)))
    row = last(parameter_rows(two))
    @test row.name == Symbol("U[1,2]")
    @test row.value ≈ 0.6
    @test row.prior == Uniform(-1, 1)
    @test_throws "rows" parameter_rows(
        model(θ; priors = (; U = LKJCholesky(2, 1.0)))
    )
    @test_throws "partial correlations" parameter_rows(
        model(θ; priors = (; U = Normal()))
    )

    # As a part of a larger model, with standard draws or steps.
    priors = (
        σ = [Exponential(1), Exponential(2), Exponential(3)],
        U = LKJCholesky(3, 1.0),
    )
    z, S = randn(StableRNG(6), 3, 4), θ.σ .* θ.U'
    walks = correlate(replicate(RandomWalk(), 3))
    path = cumsum([zeros(3) S * z]; dims = 2)
    for (centred, steps) in ((false, z), (true, S * z))
        p = to_wren(walks; length = 5, priors, centred).obj
        x = [θ.σ; r; vec(steps)]
        @test reconstruct_rows(p, x) ≈ path
        # The change from the standard normal draws to the steps.
        centred && @test extra_logprior(p, path, x, nothing) +
            sum(logpdf.(Normal(), steps)) ≈
            sum(logpdf(MvNormal(Symmetric(S * S')), e) for e in eachcol(steps))
    end
end

@testitem "The factor of a correlation matrix from partial correlations" begin
    using ComposableTimeSeries: AR, correlate, parameter_space, replicate
    using LinearAlgebra: cholesky, diag
    using TransformVariables: corr_cholesky_factor, dimension, inverse,
        transform, transform_and_logjac
    for n in 2:5
        t = parameter_space(correlate(replicate(AR(1), n))).U
        # The transformation of TransformVariables is the same map.
        same = corr_cholesky_factor(n)
        @test dimension(t) == dimension(same)
        for scale in (0.5, 3.0)
            x = scale .* sin.(1:dimension(t))
            U, ℓ = @inferred transform_and_logjac(t, x)
            byhand, ℓ_byhand = transform_and_logjac(same, x)
            @test U ≈ byhand
            @test ℓ ≈ ℓ_byhand
            @test inverse(t, U) ≈ x
            @test inverse(t, cholesky(U' * U).U) ≈ x
        end
        far = transform(t, fill(800.0, dimension(t)))
        @test diag(far' * far) ≈ ones(n)
    end
    t = parameter_space(correlate(replicate(AR(1), 2))).U
    @test_throws "upper factor" inverse(t, [1.0 0.5; 0.0 1.0])
    @test_throws "upper factor" inverse(t, [1.0 0.0; 0.5 sqrt(0.75)])
end

@testitem "What cannot be correlated is refused" setup = [Correlated] begin
    using ComposableTimeSeries: Differencing, GARCH, StateSpaceGP, add, chain
    using KernelFunctions: Matern32Kernel
    using TemporalGPs: TemporalGPs
    model, θ = correlate(VAR(2, 1)), (; φ, σ, U)
    @test_throws "more than one row" correlate(AR(1))
    @test_throws "more than one row" correlate(replicate(AR(1), 1))
    sum_of = add(a = VAR(2, 1), b = VAR(2, 1))
    @test_throws "correlate the blocks inside" correlate(sum_of)
    @test_throws "a block with noise" correlate(VAR(2, 1; noise = false))
    @test_throws "a block with noise" correlate(replicate(GARCH(1, 1), 2))
    @test_throws "a covariance of its own" correlate(
        StateSpaceGP(Matern32Kernel())
    )
    @test_throws "correlated already" correlate(model)
    @test_throws "correlated already" correlate(chain(model, Differencing(1)))
    @test_throws "takes no `noise`" model(θ; noise = _ -> MvNormal(Σ))
    @test_throws "no value for `U`" logpdf(model((; φ, σ)), zeros(2, 3))
    @test_throws DimensionMismatch logpdf(
        model((; φ, σ, U = [1.0;;])), zeros(2, 3)
    )
    for wrong in (Ω, cholesky(Ω).L, 2 .* U)
        @test_throws "upper factor" logpdf(
            model((; φ, σ, U = wrong)), zeros(2, 3)
        )
    end
    scaled = correlate(θ -> 2 .* Ω, replicate(AR(1), 2))
    @test_throws "ones on its diagonal" logpdf(
        scaled((φ = [0.5], σ = 1.0)), zeros(2, 3)
    )
    @test_throws DimensionMismatch simulate(model, θ, zeros(3, 4))
    uneven = correlate(θ -> Ω, replicate(AR(1), 2))
    @test_throws DimensionMismatch logpdf(
        uneven((φ = [0.5], σ = ones(3))), zeros(2, 3)
    )
    @test sprint(show, model) == "correlate(VAR(2, 1))"
end

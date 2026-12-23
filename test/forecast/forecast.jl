@testsnippet SplitRuns begin
    using ComposableTimeSeries: simulate
    using ComposableRecurrences: Resume

    _part(x::NamedTuple, r) = map(v -> _part(v, r), x)
    _part(::Nothing, r) = nothing
    _part(x, r) = selectdim(x, ndims(x), r)

    # A run split at step `k` and resumed from the recorded state.
    function split_run(block, θ, ε, k; input = nothing)
        full = simulate(block, θ, ε; input)
        T = size(full, ndims(full))
        a = simulate(
            block, θ, _part(ε, 1:k); input = _part(input, 1:k),
            record = Resume()
        )
        b = simulate(
            block, θ, _part(ε, (k + 1):T); input = _part(input, (k + 1):T),
            history = a.state
        )
        return cat(a.y, b; dims = ndims(full)), full
    end
end

@testitem "A recorded state resumes a run" setup = [SplitRuns] begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, MA, RandomWalk, LocalTrend, Covariates,
        VAR, link, replicate, add, regress, custom, loadings
    using ComposableRecurrences: Recurrence
    using TransformVariables: as, asℝ, asℝ₊
    using StableRNGs: StableRNG

    rng = StableRNG(1)
    ε = randn(rng, 20)
    X = randn(rng, 2, 20)
    walk = custom(
        θ -> Recurrence([1.0]); parameter_space = (; σ = asℝ₊), nhistory = 1
    )
    for (block, θ, draws, input) in (
            (AR(2), (φ = [0.5, -0.2], σ = 1.0), ε, nothing),
            (MA(2), (θ = [0.5, -0.2], σ = 1.0), ε, nothing),
            (
                SARIMA((1, 1, 1), (1, 1, 1), 4),
                (φ = [0.5], θ = [0.3], Φ = [0.2], Θ = [0.1], σ = 1.0), ε,
                nothing,
            ),
            (link(RandomWalk(), exp), (; σ = 0.1), ε, nothing),
            (
                ETS(:A, :A, :A; period = 4),
                (α = 0.3, β = 0.1, γ = 0.2, σ = 1.0), ε, nothing,
            ),
            (
                replicate(AR(1), 3), (φ = [0.5], σ = 1.0), randn(rng, 3, 20),
                nothing,
            ),
            (
                add(trend = LocalTrend(), ar = AR(1)),
                (
                    trend = (σ_level = 1.0, σ_slope = 0.1),
                    ar = (φ = [0.5], σ = 1.0),
                ),
                (trend = randn(rng, 2, 20), ar = ε), nothing,
            ),
            (
                regress(AR(1), Covariates(2; max_lag = 1)),
                (φ = [0.5], σ = 1.0, β = randn(rng, 2, 2)), ε, X,
            ),
            (
                VAR(2, 2), (φ = 0.1 .* randn(rng, 2, 2, 2), σ = [1.0, 0.5]),
                randn(rng, 2, 20), nothing,
            ),
            (
                loadings(AR(1), 1, 3),
                (φ = [0.5], σ = 1.0, Λ = randn(rng, 3, 1)), ε, nothing,
            ),
            (walk, (; σ = 1.0), ε, nothing),
        )
        resumed, full = split_run(block, θ, draws, 8; input)
        @test resumed ≈ full
    end
end

@testitem "A forecast continues the series" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, Covariates, regress, simulate, forecast,
        observe, link, RandomWalk, INGARCH
    using Distributions: Poisson
    using GeneralisedFilters: KalmanFilter
    using StableRNGs: StableRNG

    rng = StableRNG(2)
    ε = randn(rng, 20)
    for (model, θ) in (
            (ARIMA(1, 1, 1), (φ = [0.5], θ = [0.3], σ = 1.0)),
            (
                ETS(:A, :A, :A; period = 4),
                (α = 0.3, β = 0.1, γ = 0.2, σ = 2.0),
            ),
        )
        y = simulate(model, θ, ε)
        @test forecast(model(θ), y[1:14], ε[15:20]) ≈ y[15:20]
    end

    # Future covariates are the input for the steps ahead.
    X = randn(rng, 2, 20)
    r = regress(AR(1), Covariates(2; max_lag = 1))
    θr = (φ = [0.5], σ = 2.0, β = randn(rng, 2, 2))
    y = simulate(r, θr, ε; input = X)
    d = r(θr; input = X[:, 1:14])
    @test forecast(d, y[1:14], ε[15:20]; input = X[:, 15:20]) ≈ y[15:20]

    # Without further noise an AR(1) forecast decays from the last value.
    @test forecast(AR(1)((φ = [0.5], σ = 1.0)), [1.0, 2.0], zeros(2)) ≈
        [1.0, 0.5]

    # Counts continue from the latent state through the observation
    # quantile at the uniform draws.
    counts = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
    θc = (; σ = 0.1)
    u = rand(rng, 20)
    k = simulate(counts, θc, ε, u)
    dc = counts(θc; latent = ε[1:12])
    @test forecast(dc, k[1:12], ε[13:20], u[13:20]) == k[13:20]
    @test_throws ArgumentError forecast(dc, k[1:12], ε[13:20])

    # A feedback block takes its state from the observations themselves.
    feedback = observe(INGARCH(2, 1), (λ, θ) -> Poisson(λ))
    θf = (ω = 1.5, α = [0.3, 0.1], β = [0.4])
    n = simulate(feedback, θf, nothing, u)
    @test forecast(feedback(θf), n[1:12], nothing, u[13:20]) == n[13:20]
    @test_throws ArgumentError forecast(
        counts(θc), k[1:12], ε[13:20], u[13:20]
    )
    # The state is the one at the last observation.
    @test_throws DimensionMismatch forecast(dc, k[1:5], ε[13:20], u[13:20])
    # Draws for the filtered state belong to a model with a filter.
    @test_throws ArgumentError forecast(
        AR(1)((φ = [0.5], σ = 1.0)), [1.0, 2.0], zeros(2); ε0 = [0.0]
    )
end

@testitem "A forecast starts from the end of every series" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, Covariates, MA, SeasonalAR, SeasonalMA,
        VAR, VARIMA, VMA, chain, forecast, link, nhistory, regress,
        replicate, simulate
    using StableRNGs: StableRNG

    # A path split in two, from a history that is not zero.
    rng = StableRNG(3)
    φ = [0.4 0.1; 0.2 0.3;;;]
    for (model, θ, k) in (
            (AR(2), (φ = [0.5, 0.2], σ = 0.5), nothing),
            (MA(2), (θ = [0.5, 0.2], σ = 0.5), nothing),
            (SeasonalAR(1, 4), (Φ = [0.5], σ = 0.5), nothing),
            (SeasonalMA(1, 4), (Θ = [0.5], σ = 0.5), nothing),
            (ARIMA(1, 1, 1), (φ = [0.5], θ = [0.3], σ = 0.5), nothing),
            (link(AR(1), exp), (φ = [0.5], σ = 0.5), nothing),
            (VAR(2, 1), (φ = φ, σ = [0.5, 1.0]), 2),
            (VMA(2, 1), (θ = φ, σ = [0.5, 1.0]), 2),
            (VARIMA(2, 1, 1, 1), (φ = φ, θ = φ, σ = [0.5, 1.0]), 2),
            (
                replicate(ARIMA(1, 1, 1), 3),
                (φ = [0.5], θ = [0.3], σ = 0.5), 3,
            ),
        )
        draws(n) = k === nothing ? randn(rng, n) : randn(rng, k, n)
        history = map(draws, nhistory(model))
        ε = draws(20)
        y = simulate(model, θ, ε; history)
        first_steps, last_steps = map((1:14, 15:20)) do t
            return x -> collect(selectdim(x, ndims(x), t))
        end
        @test forecast(
            model(θ; history), first_steps(y), last_steps(ε)
        ) ≈ last_steps(y)
    end
end

@testitem "The forecast of an explosive series is exact" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, Covariates, VAR, forecast, link, regress,
        replicate
    using StableRNGs: StableRNG

    y = randn(StableRNG(1), 400)
    ahead(model, θ) = only(forecast(model(θ), y, zeros(1)))
    for φ in (1.05, 1.1, 2.0)
        @test ahead(AR(1), (φ = [φ], σ = 1.0)) ≈ φ * y[end]
        linked = link(AR(1), exp)((φ = [φ], σ = 1.0))
        @test only(forecast(linked, exp.(y), zeros(1))) ≈ exp(φ * y[end])
    end
    # The differences follow w = 1.2 w₋₁ + e + 0.3 e₋₁.
    w = diff([0.0; y])
    e = foldl(2:400; init = w[1]) do e, t
        w[t] - 1.2 * w[t - 1] - 0.3 * e
    end
    @test ahead(ARIMA(1, 1, 1), (φ = [1.2], θ = [0.3], σ = 1.0)) ≈
        y[end] + 1.2 * w[end] + 0.3 * e
    # (1 - 1.1 B) (1 - 1.05 B⁴) y = e
    none = Float64[]
    @test ahead(
        SARIMA((1, 0, 0), (1, 0, 0), 4),
        (φ = [1.1], Φ = [1.05], θ = none, Θ = none, σ = 1.0)
    ) ≈ 1.1 * y[400] + 1.05 * y[397] - 1.1 * 1.05 * y[396]
    X = randn(StableRNG(2), 1, 401)
    model = regress(AR(1), Covariates(1))
    d = model((φ = [1.2], σ = 1.0, β = [0.5;;]); input = X[:, 1:400])
    @test only(forecast(d, y, zeros(1); input = X[:, 401:401])) ≈
        1.2 * (y[end] - 0.5 * X[400]) + 0.5 * X[401]
    Y = [y'; reverse(y)']
    @test forecast(
        replicate(AR(1), 2)((φ = [1.2], σ = 1.0)), Y, zeros(2, 1)
    ) ≈ 1.2 * Y[:, end:end]
    Φ = [1.2 0.3; 0.1 1.1]
    θ = (φ = reshape(Φ, 2, 2, 1), σ = [1.0, 1.0])
    @test forecast(VAR(2, 1)(θ), Y, zeros(2, 1)) ≈ Φ * Y[:, end:end]
end

@testitem "A forecast draws its own noise for a number of steps" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, Covariates, INGARCH, RandomWalk, VAR,
        add, forecast, link, observe, regress, replicate
    using Distributions: Poisson, TDist
    using GeneralisedFilters: KalmanFilter
    using Random: Random
    using StableRNGs: StableRNG

    draw(d, y, h; kw...) = forecast(StableRNG(5), d, y, h; kw...)
    ε, y = randn(StableRNG(5), 6), randn(StableRNG(6), 20)
    θ = (φ = [0.5], σ = 2.0)
    d = AR(1)(θ)
    @test draw(d, y, 6) ≈ forecast(d, y, ε)
    @test length(forecast(d, y, 6)) == 6
    Random.seed!(1)
    a = forecast(d, y, 3)
    Random.seed!(1)
    @test forecast(d, y, 3) == a

    # The noise is that of the bound model.
    heavy = AR(1)(θ; noise = θ -> θ.σ * TDist(3))
    e = rand(StableRNG(5), 2.0 * TDist(3), 6)
    @test draw(heavy, y, 6) ≈ forecast(d, y, e ./ 2.0)

    X = randn(StableRNG(7), 2, 26)
    r = regress(AR(1), Covariates(2))(
        (; θ..., β = ones(2, 1)); input = X[:, 1:20]
    )
    @test draw(r, y, 6; input = X[:, 21:26]) ≈
        forecast(r, y, ε; input = X[:, 21:26])
    many = replicate(AR(1), 3)(θ)
    @test size(draw(many, randn(StableRNG(8), 3, 20), 6)) == (3, 6)
    v = VAR(2, 1)((φ = fill(0.2, 2, 2, 1), σ = [1.0, 2.0]))
    @test size(draw(v, randn(StableRNG(8), 2, 20), 6)) == (2, 6)

    # A filtered model also draws the state it starts from.
    level = LocalLevelModel()(
        (level = (; σ = 0.3), irregular = (; σ = 0.5));
        filter = KalmanFilter(), cov = [1.0 0.0; 0.0 0.0]
    )
    rng = StableRNG(5)
    E, ε0 = randn(rng, 2, 6), randn(rng, 2)
    @test draw(level, y, 6) ≈ forecast(level, y, E; ε0)

    # Observed models draw their observations, fed back or not.
    counts = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
    c = counts((; σ = 0.1); latent = zeros(4))
    rng = StableRNG(5)
    noise, u = randn(rng, 6), rand(rng, 6)
    @test draw(c, [1, 0, 2, 1], 6) == forecast(c, [1, 0, 2, 1], noise, u)
    f = observe(INGARCH(1, 1), (λ, θ) -> Poisson(λ))(
        (ω = 1.5, α = [0.3], β = [0.4])
    )
    @test draw(f, [1, 0, 2, 1], 6) ==
        forecast(f, [1, 0, 2, 1], nothing, rand(StableRNG(5), 6))
    # A sum has no inverse, so it needs a filter.
    s = add(level = RandomWalk(), cycle = AR(1))
    @test_throws ArgumentError draw(
        s((level = (; σ = 1.0), cycle = θ)), y, 6
    )
end

@testitem "A filtered forecast has the Kalman forecast moments" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: forecast, simulate, statespace,
        linear_gaussian
    using GeneralisedFilters: GeneralisedFilters, KalmanFilter
    using LinearAlgebra: I, dot
    using Statistics: mean, var
    using StableRNGs: StableRNG

    rng = StableRNG(3)
    m = LocalLinearTrendModel()
    θ = (trend = (σ_level = 0.5, σ_slope = 0.1), irregular = (; σ = 0.8))
    ss = statespace(m, θ)
    k, n, h = size(ss.T, 1), size(ss.Q, 1), 5
    ε = (trend = randn(rng, 2, 30), irregular = randn(rng, 30))
    y = simulate(m, θ, ε)
    cov = Matrix(10.0I, k, k)
    d = m(θ; filter = KalmanFilter(), cov)

    # The Kalman forecast moments from the filtered state; the irregular
    # term is observed exactly, so that state's covariance is singular.
    ssm = linear_gaussian(m, θ; cov)
    state, _ = GeneralisedFilters.filter(ssm, KalmanFilter(), [[v] for v in y])
    function moments(x, P)
        μs, vs = Float64[], Float64[]
        for _ in 1:h
            x = ss.T * x
            P = ss.T * P * permutedims(ss.T) + ss.R * ss.Q * permutedims(ss.R)
            push!(μs, dot(ss.Z, x))
            push!(vs, dot(ss.Z, P * ss.Z))
        end
        return μs, vs
    end
    μs, vs = moments(state.μ, state.Σ)

    @test forecast(d, y, zeros(n, h)) ≈ μs
    N = 20_000
    path() = forecast(d, y, randn(rng, n, h); ε0 = randn(rng, k))
    draws = reduce(hcat, [path() for _ in 1:N])
    @test all(abs.(vec(mean(draws; dims = 2)) .- μs) .< 4 .* sqrt.(vs ./ N))
    @test all(abs.(vec(var(draws; dims = 2)) ./ vs .- 1) .< 0.05)
    @test_throws ArgumentError forecast(d, y, zeros(n, h); input = ones(1, h))
end

@testitem "A filtered forecast is smooth in the parameters" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: forecast
    using ForwardDiff: ForwardDiff
    using GeneralisedFilters: KalmanFilter

    # The level and the irregular term have equal filtered variances, so an
    # order of the states by variance would follow rounding.
    function ahead(σ)
        d = LocalLevelModel()(
            (level = (; σ = 0.3), irregular = (; σ));
            filter = KalmanFilter(), cov = [1.0 0.0; 0.0 0.0]
        )
        y = [0.1, 0.4, 0.2, 0.5]
        return forecast(d, y, zeros(2, 1); ε0 = [1.0, 0.5])[1]
    end
    for step in (6.0e-12, -6.0e-12, 1.0e-10)
        @test ahead(0.5 * (1 + step)) ≈ ahead(0.5) rtol = 1.0e-6
    end
    h = 1.0e-5
    @test ForwardDiff.derivative(ahead, 0.5) ≈
        (ahead(0.5 + h) - ahead(0.5 - h)) / 2h rtol = 1.0e-5
end

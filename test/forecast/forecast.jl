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
        θ -> Recurrence([1.0]); parameters = (; σ = asℝ₊), nstate = 1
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
                regress(AR(1), Covariates(2; lags = 1)),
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
    r = regress(AR(1), Covariates(2; lags = 1))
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
    bsm = BasicStructuralModel(4)
    θs = (
        trend = (σ_level = 0.3, σ_slope = 0.1), season = (; σ = 0.2),
        irregular = (; σ = 0.5),
    )
    cov = [i == j ? 1.0 : 0.0 for i in 1:6, j in 1:6]
    filtered = bsm(θs; filter = KalmanFilter(), cov)
    @test_throws ArgumentError forecast(filtered, ε, zeros(2))
end

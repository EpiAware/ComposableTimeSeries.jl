@testsnippet KalmanLoops begin
    using ComposableTimeSeries: AR, ETS, WhiteNoise, LocalTrend, Cycle,
        LocalLevelModel, BasicStructuralModel, add, statespace, simulate,
        linear_gaussian
    using GeneralisedFilters: GeneralisedFilters, KalmanFilter,
        KalmanSmoother, marginal_loglikelihood
    using Distributions: Normal, logpdf
    using LinearAlgebra: I
    using StableRNGs: StableRNG

    # The covariance Kalman filter by hand, from α₀ ~ N(μ, P).
    function kalman_loop(ss, μ, P, y)
        Q = ss.R * ss.Q * ss.R'
        ll = 0.0
        for yt in y
            μ = ss.T * μ
            P = ss.T * P * ss.T' + Q
            v = yt - ss.Z' * μ
            S = ss.Z' * P * ss.Z
            K = P * ss.Z / S
            μ = μ + K * v
            P = P - K * (ss.Z' * P)
            ll += -0.5 * (log(2π) + log(S) + v^2 / S)
        end
        return ll
    end
end

@testitem "Kalman logpdf matches a hand Kalman filter" setup = [
    KalmanLoops,
] begin
    y = randn(StableRNG(61), 40)
    cases = (
        (
            LocalLevelModel(),
            (level = (; σ = 0.3), irregular = (; σ = 0.5)),
        ),
        (
            BasicStructuralModel(4),
            (
                trend = (σ_level = 0.3, σ_slope = 0.1),
                season = (; σ = 0.2), irregular = (; σ = 0.5),
            ),
        ),
        (
            add(ar = AR(2), irregular = WhiteNoise()),
            (ar = (φ = [0.5, -0.2], σ = 0.4), irregular = (; σ = 0.3)),
        ),
        (
            LocalTrend(; damped = true),
            (σ_level = 0.3, σ_slope = 0.1, φ = 0.8),
        ),
        (Cycle(), (ρ = 0.9, λ = 0.5, σ = 0.3)),
    )
    for (block, θ) in cases
        ss = statespace(block, θ)
        m = size(ss.T, 1)
        μ = randn(StableRNG(62), m)
        P = Matrix(2.0I, m, m)
        kf = KalmanFilter()
        ℓ = logpdf(block(θ; cov = P, mean = μ, filter = kf), y)
        @test ℓ ≈ kalman_loop(ss, μ, P, y)
        @test logpdf(block(θ; cov = P, filter = kf), y) ≈
            kalman_loop(ss, zeros(m), P, y)
        model = linear_gaussian(block, θ; cov = P, mean = μ)
        observations = [[yt] for yt in y]
        @test marginal_loglikelihood(model, KalmanFilter(), observations) ≈ ℓ
        d = block(θ; cov = P, filter = kf)
        @test (@inferred logpdf(d, y)) isa Float64
        smoothed, ℓs = GeneralisedFilters.smooth(
            model, KalmanSmoother(), observations
        )
        @test ℓs ≈ ℓ
        @test length(smoothed.μ) == m
    end
end

@testitem "Kalman logpdf matches the innovations logpdf" setup = [
    KalmanLoops,
] begin
    # With the initial state known, the Kalman filter's one-step errors are
    # the innovations, so both paths give the same likelihood.
    y = randn(StableRNG(63), 30)
    θ = (φ = [0.5, -0.2], σ = 0.4)
    @test logpdf(AR(2)(θ; cov = zeros(2, 2), filter = KalmanFilter()), y) ≈
        logpdf(AR(2)(θ; noise = θ -> Normal(0, θ.σ)), y)
    block = ETS(:A, :Ad, :A; period = 4)
    θ = (α = 0.3, β = 0.1, φ = 0.9, γ = 0.2, σ = 0.5)
    h = randn(StableRNG(64), 3, 4)
    # The state holds the seasonal terms from newest to oldest.
    known = block(
        θ; cov = zeros(7, 7), mean = vcat(0.0, h[1:2, 4], reverse(h[3, :])),
        filter = KalmanFilter()
    )
    @test logpdf(known, y) ≈ logpdf(block(θ; history = h), y)
end

@testitem "A model with a filter draws from its initial state" setup = [
    KalmanLoops,
] begin
    using Distributions: MvNormal
    using LinearAlgebra: Symmetric
    using Statistics: mean, cov
    block = LocalLevelModel()
    θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    T, P, μ = 4, [2.0 0.0; 0.0 0.0], [10.0, 0.0]
    d = block(θ; filter = KalmanFilter(), cov = P, mean = μ, length = T)
    # A random walk from N(10, 2) with noise added at each step.
    Σ = [2 + 0.3^2 * min(s, t) + (s == t) * 0.5^2 for s in 1:T, t in 1:T]
    y = [9.0, 10.5, 11.0, 10.2]
    @test logpdf(d, y) ≈ logpdf(MvNormal(fill(10.0, T), Symmetric(Σ)), y)
    rng, n = StableRNG(65), 40_000
    draws = reduce(hcat, [rand(rng, d) for _ in 1:n])
    @test vec(mean(draws; dims = 2)) ≈ fill(10.0, T) atol = 0.05
    @test cov(draws; dims = 2) ≈ Σ rtol = 0.05
end

@testitem "logpdf with a filter throws clear errors" setup = [KalmanLoops] begin
    θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    m = LocalLevelModel()
    kf = KalmanFilter()
    y = ones(3)
    @test_throws DimensionMismatch logpdf(
        m(θ; cov = zeros(3, 3), filter = kf), y
    )
    @test_throws DimensionMismatch logpdf(
        m(θ; cov = zeros(2, 2), mean = zeros(3), filter = kf), y
    )
    @test_throws ArgumentError logpdf(m(θ; filter = kf), y)
    # The filter reads none of these, so binding them is an error.
    cov = [1.0 0.0; 0.0 0.0]
    @test_throws ArgumentError m(θ; cov, filter = kf, noise = θ -> Normal())
    @test_throws ArgumentError m(θ; cov, filter = kf, input = y)
    @test_throws ArgumentError m(θ; cov, filter = kf, history = (;))
    @test_throws ArgumentError m(θ; cov, filter = kf, operators = (;))
    @test_throws ArgumentError m(θ; cov)
    @test_throws ArgumentError m(θ; mean = zeros(2))
    @test_throws "KalmanFilter()" logpdf(m(θ), ones(3))
end

@testitem "A filter starts from the stationary state by default" setup = [
    KalmanLoops,
] begin
    using ComposableTimeSeries: DynamicFactorModel, RandomWalk, VAR
    using Distributions: MvNormal
    using LinearAlgebra: Symmetric

    kf = KalmanFilter()
    # An AR(1) from its stationary state is a multivariate normal.
    θ = (φ = [0.7], σ = 0.6)
    V = [0.36 / (1 - 0.49) * 0.7^abs(i - j) for i in 1:20, j in 1:20]
    y = randn(StableRNG(1), 20)
    @test logpdf(AR(1)(θ; filter = kf), y) ≈ logpdf(MvNormal(V), y)
    @test (@inferred logpdf(AR(1)(θ; filter = kf), y)) isa Float64
    @test length(rand(StableRNG(2), AR(1)(θ; filter = kf, length = 9))) == 9

    φ = reshape([0.5 0.2; -0.1 0.6 ;;; 0.1 0.0; 0.2 0.1], 2, 2, 2)
    for (block, θ) in (
            (AR(3), (φ = [0.3, 0.2, -0.4], σ = 1.2)),
            (Cycle(), (ρ = 0.95, λ = 0.4, σ = 0.3)),
            (VAR(2, 2), (; φ, σ = [1.0, 0.4])),
            (
                add(ar = AR(1), cycle = Cycle(), noise = WhiteNoise()),
                (
                    ar = (φ = [0.99], σ = 0.1),
                    cycle = (ρ = 0.9, λ = 1.0, σ = 0.2), noise = (; σ = 0.5),
                ),
            ),
            (
                DynamicFactorModel(3, 1),
                (
                    factors = (
                        φ = fill(0.8, 1, 1, 1), σ = [1.0], Λ = ones(3, 1),
                    ),
                    irregular = (φ = zeros(3, 3, 0), σ = fill(0.5, 3)),
                ),
            ),
        )
        ss = statespace(block, θ)
        P = linear_gaussian(block, θ).prior.Σ0
        @test ss.T * P * ss.T' + ss.R * ss.Q * ss.R' ≈ P
    end

    # A state without a stationary distribution needs its covariance.
    level = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    @test_throws "RandomWalk has no stationary distribution" logpdf(
        LocalLevelModel()(level; filter = kf), y
    )
end

@testitem "No stationary start has zero density" setup = [KalmanLoops] begin
    using ComposableTimeSeries: VAR, forecast
    using ADTypes: AutoForwardDiff
    using Distributions: Exponential
    using DistributionsInference: from_inference, to_wren
    using ForwardDiff: ForwardDiff
    using Wren: Wren

    kf = KalmanFilter()
    y = randn(StableRNG(1), 20)
    at(φ; σ = 1.0, length = nothing) =
        AR(1)((; φ = [φ], σ); filter = kf, length)
    for φ in (1.0, 1.1, -3.0, 1.0e10)
        @test (@inferred logpdf(at(φ), y)) === -Inf
    end
    @test isfinite(logpdf(at(0.999999), y))
    slope(φ) = ForwardDiff.derivative(φ -> logpdf(at(φ), y), φ)
    @test isfinite(slope(0.999999))
    @test slope(1.1) == 0
    θ = (φ = reshape([0.5 0.9; 0.9 0.5], 2, 2, 1), σ = [1.0, 1.0])
    @test logpdf(VAR(2, 1)(θ; filter = kf), ones(2, 6)) == -Inf
    noisy = add(ar = AR(1), noise = WhiteNoise())
    θ = (ar = (φ = [1.2], σ = 1.0), noise = (; σ = 1.0))
    @test logpdf(noisy(θ; filter = kf), y) == -Inf

    # It hides no other problem, and a direct call says what is wrong.
    @test isnan(logpdf(at(NaN), y))
    @test isnan(logpdf(at(0.5; σ = NaN), y))
    @test_throws DimensionMismatch logpdf(
        AR(1)((φ = [2.0, 2.0], σ = 1.0); filter = kf), y
    )
    message = "give the covariance `cov`"
    @test_throws message rand(at(1.1; length = 5))
    @test_throws message forecast(at(1.1), y, 3)
    @test_throws message linear_gaussian(AR(1), (φ = [1.1], σ = 1.0))
    @test_throws message GeneralisedFilters.filter(at(1.1), y)

    # A sampler whose steps leave the region rejects them.
    d = AR(1)(
        (φ = [0.95], σ = 1.0); filter = kf,
        priors = (φ = Normal(0, 5), σ = Exponential(1))
    )
    walk = rand(StableRNG(2), AR(1)((φ = [0.99], σ = 1.0); length = 60))
    chain = Wren.nuts(
        StableRNG(3), to_wren(d, [walk]), 100, 1;
        adtype = AutoForwardDiff(), progress = false,
        init = Wren.FindFiniteDensity(Wren.FromPrior()), initial_stepsize = 1
    )
    draws = from_inference(d, chain; each = true)
    @test all(d -> abs(only(d.θ.φ)) < 1, draws)
end

@testitem "The filter holds small models in static arrays" setup = [
    KalmanLoops,
] begin
    using ComposableTimeSeries: DynamicFactorModel, parameter_space
    using ForwardDiff: ForwardDiff
    using TransformVariables: as, dimension, transform

    kf = KalmanFilter()
    # `linear_gaussian` keeps ordinary arrays, so it checks the values.
    function plain(block, θ, cov, y)
        model = linear_gaussian(block, θ; cov)
        return marginal_loglikelihood(model, kf, collect.(eachcol(y)))
    end
    # Ten states and eleven, for one series and for many.
    for (block, k) in (
            (BasicStructuralModel(8), 1), (BasicStructuralModel(9), 1),
            (DynamicFactorModel(9, 1), 9), (DynamicFactorModel(11, 1), 11),
        )
        space = as(parameter_space(block))
        θ = transform(space, fill(0.1, dimension(space)))
        m = size(statespace(block, θ).T, 1)
        cov = Matrix(2.0I, m, m)
        y = randn(StableRNG(4), k, 20)
        d = block(θ; filter = kf, cov)
        @test (@inferred logpdf(d, k == 1 ? vec(y) : y)) ≈
            plain(block, θ, cov, y)
    end
    # The number type comes from every parameter and the series.
    y = randn(StableRNG(4), 20)
    at(φ) = AR(1)((; φ = [φ], σ = 1.0); filter = kf, cov = [2.0;;])
    ahead(φ) = logpdf(at(φ), y)
    h = 1.0e-5
    @test ForwardDiff.derivative(ahead, 0.5) ≈
        (ahead(0.5 + h) - ahead(0.5 - h)) / 2h rtol = 1.0e-6
    @test logpdf(at(0.5), Float32.(y)) ≈ ahead(0.5) rtol = 1.0e-5
    # Each step of a small model takes no memory but its observation.
    θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    d = LocalLevelModel()(θ; filter = kf, cov = Matrix(2.0I, 2, 2))
    memory(y) = (logpdf(d, y); @allocated logpdf(d, y))
    @test memory(zeros(1100)) - memory(zeros(100)) < 16 * 1000
end

@testitem "The filtered and smoothed state at every step" setup = [
    KalmanLoops,
] begin
    θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    y = cumsum(0.3 .* randn(StableRNG(3), 25))
    start = (cov = [2.0 0.0; 0.0 0.0], mean = [0.5, 0.0])
    d = LocalLevelModel()(θ; filter = KalmanFilter(), start...)
    filtered = GeneralisedFilters.filter(d, y)
    smoothed = GeneralisedFilters.smooth(d, y)
    @test length(filtered) == length(smoothed) == 25
    # One at a time from GeneralisedFilters.
    ssm = linear_gaussian(LocalLevelModel(), θ; start...)
    ys = [[v] for v in y]
    for t in (1, 2, 13, 25)
        one, _ = GeneralisedFilters.filter(ssm, KalmanFilter(), ys[1:t])
        @test filtered[t].μ ≈ one.μ
        @test filtered[t].Σ ≈ one.Σ
        two, _ = GeneralisedFilters.smooth(
            ssm, KalmanSmoother(), ys; t_smooth = t
        )
        @test smoothed[t].μ ≈ two.μ
        @test smoothed[t].Σ ≈ two.Σ
    end
    # The parts of a sum add up to the series.
    @test [sum(s.μ) for s in smoothed] ≈ y
    unfiltered = AR(1)((φ = [0.5], σ = 1.0))
    @test_throws ArgumentError GeneralisedFilters.smooth(unfiltered, y)
end

@testitem "A filter with missing steps and noise that changes" setup = [
    KalmanLoops,
] begin
    using ComposableTimeSeries: VAR, forecast
    using Distributions: MvNormal
    using LinearAlgebra: Diagonal, Symmetric, diag

    σ, V0, T = 0.1, 0.25, 12
    y = [4.0, 4.1, 3.9, missing, 4.2, 4.3, 4.1, 4.2, 3.9, missing, 3.8, 3.7]
    sds = [ismissing(yt) ? NaN : 0.1 + 0.02t for (t, yt) in enumerate(y)]
    model = LocalLevelModel()
    start = (cov = [V0 0.0; 0.0 0.0], mean = [4.0, 0.0])
    at(s; kws...) = model(
        (level = (; σ), irregular = (; σ = s));
        filter = KalmanFilter(), start..., kws...
    )
    # The level is a random walk, and the observed steps are jointly normal.
    walk = [V0 + σ^2 * min(s, t) for s in 1:T, t in 1:T]
    function exact(y, sds)
        o = findall(!ismissing, y)
        Σ = Symmetric(walk[o, o] + Diagonal(sds[o] .^ 2))
        return o, MvNormal(fill(4.0, length(o)), Σ)
    end
    full = [ismissing(yt) ? 4.0 : yt for yt in y]
    per_step = 0.1 .+ 0.02 .* (1:T)
    for (series, scales) in ((y, sds), (y, fill(0.2, T)), (full, per_step))
        o, joint = exact(series, scales)
        ℓ = @inferred logpdf(at(scales), series)
        @test ℓ ≈ logpdf(joint, Float64.(series[o]))
    end
    @test logpdf(at(0.2), y) ≈ logpdf(at(fill(0.2, T)), y)
    @test logpdf(at(0.2), full) ≈ logpdf(at(fill(0.2, T)), full)
    @test logpdf(at(0.2), Union{Missing, Float64}[full...]) ≈
        logpdf(at(0.2), full)

    # The level given the observed steps.
    o, joint = exact(y, sds)
    gain = walk[:, o] / joint.Σ
    smoothed = GeneralisedFilters.smooth(at(sds), y)
    @test [s.μ[1] for s in smoothed] ≈ 4.0 .+ gain * (y[o] .- 4.0)
    @test [s.Σ[1, 1] for s in smoothed] ≈ diag(walk - gain * walk[o, :])
    filtered = GeneralisedFilters.filter(at(sds), y)
    @test filtered[4].μ[1] ≈ filtered[3].μ[1]
    @test filtered[4].Σ[1, 1] ≈ filtered[3].Σ[1, 1] + σ^2
    @test filtered[end].μ[1] ≈ smoothed[end].μ[1]

    # A forecast reads the scales after those of the series.
    ahead = at(vcat(sds, [0.0, 0.5]))
    @test forecast(ahead, y, zeros(2, 2)) ≈ fill(filtered[end].μ[1], 2)
    # The variance that the noise of the last step adds to it.
    noise = [
        last(forecast(ahead, y, [zeros(2) e])) - filtered[end].μ[1]
            for e in ([1.0, 0.0], [0.0, 1.0])
    ]
    @test sum(abs2, noise) ≈ σ^2 + 0.5^2
    @test length(rand(StableRNG(1), at(per_step; length = T))) == T

    @test_throws DimensionMismatch logpdf(at(ones(5)), y)
    @test_throws DimensionMismatch forecast(ahead, y, 3)
    @test_throws DimensionMismatch rand(at(per_step; length = 5))
    @test_throws DomainError logpdf(at(-per_step), full)
    @test isnan(logpdf(at(sds), full))
    unseen = Union{Missing, Float64}[1.0, missing]
    @test_throws "needs a filter" logpdf(AR(1)((φ = [0.5], σ = 1.0)), unseen)
    @test logpdf(at(0.2), fill(missing, 3)) == 0
    # Some of the series missing at a step, and all of them.
    θ = (φ = reshape([0.5 0.2; -0.1 0.6], 2, 2, 1), σ = [1.0, 0.4])
    var = VAR(2, 1)
    F, P = statespace(var, θ).T, linear_gaussian(var, θ).prior.Σ0
    lag(k) = k >= 0 ? F^k * P : (F^(-k) * P)'
    Σ = reduce(vcat, [reduce(hcat, [lag(s - t) for t in 1:5]) for s in 1:5])
    Y = Matrix{Union{Missing, Float64}}(randn(StableRNG(2), 2, 5))
    Y[1, 2] = missing
    Y[:, 4] .= missing
    o = findall(!ismissing, vec(Y))
    @test (@inferred logpdf(var(θ; filter = KalmanFilter()), Y)) ≈
        logpdf(MvNormal(Symmetric(Σ[o, o])), Float64.(vec(Y)[o]))
end

@testitem "White noise with a scale for each step" setup = [KalmanLoops] begin
    using ComposableTimeSeries: replicate
    θ = (; σ = [1.0, 2.0])
    @test simulate(WhiteNoise(), θ, [3.0, -1.0]) == [3.0, -2.0]
    @test_throws DimensionMismatch simulate(WhiteNoise(), θ, ones(3))
    # For several series the scales are those of the series.
    @test simulate(replicate(WhiteNoise(), 2), θ, ones(2, 3)) ==
        [1.0 1.0 1.0; 2.0 2.0 2.0]
    @test_throws DimensionMismatch simulate(
        replicate(WhiteNoise(), 3), θ, ones(3, 2)
    )
    y = [0.5, -1.0]
    @test logpdf(WhiteNoise()(θ; filter = KalmanFilter()), y) ≈
        sum(logpdf.(Normal.(0, θ.σ), y))
    two = add(a = WhiteNoise(), b = WhiteNoise())
    uneven = two((a = θ, b = (; σ = ones(3))); filter = KalmanFilter())
    @test_throws DimensionMismatch logpdf(uneven, y)
end

@testsnippet FeedbackLoops begin
    using ComposableTimeSeries: INGARCH, GARCH, StochasticVolatility, AR,
        observe, simulate, innovations, parameter_space, link, chain
    using ComposableRecurrences: Resume
    using Distributions: Normal, Poisson, NegativeBinomial, logpdf, quantile
    using StableRNGs: StableRNG
    using TransformVariables: asℝ₊

    # Observations y_t = next(t, m_t) and their means
    # m_t = ω + Σ α_i f(y_{t-i}) + Σ β_j m_{t-j} after a history, by a loop.
    function feedback_loop(θ, f, next, T, hy, hm)
        p, q = length(θ.α), length(θ.β)
        ys, ms = [hy; zeros(T)], [hm; zeros(T)]
        for t in 1:T
            m = θ.ω + sum(θ.α[l] * f(ys[p + t - l]) for l in 1:p) +
                sum(θ.β[l] * ms[q + t - l] for l in 1:q; init = 0.0)
            ms[q + t], ys[p + t] = m, next(t, m)
        end
        return ys[(p + 1):end], ms[(q + 1):end]
    end
end

@testitem "Feedback blocks match a hand loop" setup = [FeedbackLoops] begin
    rng = StableRNG(41)
    T = 50
    poisson(λ, θ) = Poisson(λ)
    residual(v, θ) = Normal(0, sqrt(v))
    negative(λ, θ) = NegativeBinomial(θ.r, θ.r / (θ.r + λ))
    counts, ε = Float64.(rand(rng, 0:8, T)), randn(rng, T)
    # `f` acts on the observations, and `g` gives the output from the mean.
    for (block, θ, f, g, obs, y) in (
            (
                INGARCH(2, 1), (ω = 1.5, α = [0.3, 0.1], β = [0.4]), identity,
                identity, poisson, counts,
            ),
            (
                INGARCH(1, 2; loglinear = true),
                (ω = 0.5, α = [0.4], β = [0.3, -0.2]), log1p, exp, poisson,
                counts,
            ),
            (
                INGARCH(1, 1; loglinear = true),
                (ω = 0.3, α = [0.5], β = [0.2], r = 4.0), log1p, exp, negative,
                counts,
            ),
            (
                GARCH(1, 2), (ω = 0.2, α = [0.2], β = [0.5, 0.1]), abs2,
                identity, residual, ε,
            ),
        )
        own = (; θ.ω, θ.α, θ.β)
        extra = haskey(θ, :r) ? (; r = asℝ₊) : (;)
        @test keys(parameter_space(block)) == (:ω, :α, :β)
        o = observe(block, obs; parameter_space = extra)
        @test keys(parameter_space(o)) == keys(θ)
        p, q = length(θ.α), length(θ.β)
        zero_start = (input = zeros(p), output = zeros(q))
        start = (input = Float64.(rand(rng, 1:4, p)), output = rand(rng, q))
        for h in (nothing, start)
            hy, hm = something(h, zero_start)
            _, ms = feedback_loop(θ, f, (t, m) -> y[t], T, hy, hm)
            @test simulate(block, own, nothing; input = y, history = h) ≈ g.(ms)
            @test logpdf(o(θ; history = h), y) ≈
                sum(logpdf.(obs.(g.(ms), Ref(θ)), y))
        end
        # Each draw is the quantile at its mean, and feeds the next one.
        u = rand(StableRNG(44), T)
        next(t, m) = quantile(obs(g(m), θ), u[t])
        drawn, ms = feedback_loop(θ, f, next, T, zero_start...)
        @test simulate(o, θ, nothing, u) ≈ drawn
        @test simulate(block, own, nothing; input = drawn) ≈ g.(ms)
        @test rand(StableRNG(44), o(θ; length = T)) ≈ drawn
    end
end

@testitem "A feedback block resumes where it stopped" setup = [
    FeedbackLoops,
] begin
    rng = StableRNG(45)
    θ = (ω = 0.2, α = [0.2, 0.1], β = [0.5])
    ε = randn(rng, 30)
    m = GARCH(2, 1)
    (; y, state) = simulate(m, θ, nothing; input = ε[1:20], record = Resume())
    @test state.input == ε[19:20]
    rest = simulate(m, θ, nothing; input = ε[21:end], history = state)
    @test vcat(y, rest) ≈ simulate(m, θ, nothing; input = ε)
    o = observe(m, (v, θ) -> Normal(0, sqrt(v)))
    u = rand(rng, 30)
    e = simulate(o, θ, nothing, u)
    (; state) = simulate(m, θ, nothing; input = e[1:20], record = Resume())
    @test simulate(o, θ, nothing, u[21:end]; history = state) ≈ e[21:end]
end

@testitem "Stochastic volatility given its log variance" setup = [
    FeedbackLoops,
] begin
    rng = StableRNG(46)
    θ = (φ = [0.9], σ = 0.3, τ = 0.5)
    η = randn(rng, 40)
    m = StochasticVolatility()
    hv = simulate(AR(1), (φ = θ.φ, σ = θ.σ), η)
    y = simulate(m, θ, η, rand(rng, 40))
    @test logpdf(m(θ; latent = η), y) ≈
        sum(logpdf.(Normal.(0, θ.τ .* exp.(hv ./ 2)), y))
    @test keys(parameter_space(StochasticVolatility(2))) == (:φ, :σ, :τ)
end

@testitem "Feedback blocks throw clear errors" setup = [FeedbackLoops] begin
    θ = (ω = 1.0, α = [0.5], β = [0.2])
    m = INGARCH(1, 1)
    y = [1.0, 2.0, 0.0]
    @test_throws ArgumentError INGARCH(0, 1)
    @test_throws ArgumentError GARCH(1, -1)
    @test_throws ArgumentError simulate(m, θ, nothing)
    @test_throws ArgumentError simulate(m, θ, [0.1, 0.2, 0.3]; input = y)
    @test_throws ArgumentError simulate(m, θ, nothing; input = [y y])
    @test_throws ArgumentError innovations(m, θ, y)
    @test_throws ArgumentError simulate(
        m, θ, nothing; input = y, history = ([1.0], [1.0])
    )
    @test_throws DimensionMismatch simulate(
        m, θ, nothing; input = y, history = (input = [1.0, 2.0], output = [1.0])
    )
    @test_throws DimensionMismatch simulate(
        m, (ω = 1.0, α = [0.5], β = Float64[]),
        nothing; input = y
    )
    o = observe(m, (λ, θ) -> Poisson(λ))
    @test_throws ArgumentError logpdf(o(θ; latent = y), y)
    @test_throws ArgumentError logpdf(o(θ; input = y), y)
    @test_throws ArgumentError simulate(o, θ, y, [0.5, 0.5, 0.5])
    @test_throws ArgumentError observe(link(m, log), (l, θ) -> Poisson(exp(l)))
    @test_throws ArgumentError chain(AR(1), m)
end

@testitem "Feedback draws keep the type of the intercept" setup = [
    FeedbackLoops,
] begin
    using ForwardDiff: ForwardDiff
    o = observe(GARCH(1, 1), (v, θ) -> Normal(0, sqrt(v)))
    u = [0.2, 0.7, 0.9]
    f(ω) = sum(abs2, simulate(o, (; ω, α = [0.3], β = [0.2]), nothing, u))
    h = 1.0e-6
    slope = (f(1 + h) - f(1 - h)) / 2h
    @test ForwardDiff.derivative(f, 1.0) ≈ slope rtol = 1.0e-6
    θ32 = (ω = 0.1, α = [0.3f0], β = [0.2f0])
    @test eltype(simulate(o, θ32, nothing, u)) == Float64
end

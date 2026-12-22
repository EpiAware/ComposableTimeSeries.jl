@testsnippet FeedbackLoops begin
    using ComposableTimeSeries: INGARCH, GARCH, StochasticVolatility, AR,
        observe, simulate, innovations, parameter_space, link, chain
    using ComposableRecurrences: Resume
    using Distributions: Normal, Poisson, NegativeBinomial, logpdf, quantile
    using StableRNGs: StableRNG
    using TransformVariables: asℝ₊

    # The mean m_t = ω + Σ α_i f(y_{t-i}) + Σ β_j m_{t-j} from the given
    # history, by a loop over time.
    function feedback_loop(θ, f, y, hy, hm)
        p, q = length(θ.α), length(θ.β)
        ys, ms = vcat(hy, y), vcat(hm, zeros(length(y)))
        for t in eachindex(y)
            i, j = t + p, t + q
            ms[j] = θ.ω + sum(θ.α[l] * f(ys[i - l]) for l in 1:p) +
                sum(θ.β[l] * ms[j - l] for l in 1:q; init = 0.0)
        end
        return ms[(q + 1):end]
    end

    # Observations drawn in turn, each through the quantile at its mean.
    function draw_loop(θ, f, g, obs, u)
        p, q = length(θ.α), length(θ.β)
        ys, ms = zeros(p + length(u)), zeros(q + length(u))
        for t in eachindex(u)
            i, j = t + p, t + q
            ms[j] = θ.ω + sum(θ.α[l] * f(ys[i - l]) for l in 1:p) +
                sum(θ.β[l] * ms[j - l] for l in 1:q; init = 0.0)
            ys[i] = quantile(obs(g(ms[j]), θ), u[t])
        end
        return ys[(p + 1):end], g.(ms[(q + 1):end])
    end
end

@testitem "INGARCH matches a hand loop" setup = [FeedbackLoops] begin
    rng = StableRNG(41)
    θ = (ω = 1.5, α = [0.3, 0.1], β = [0.4])
    y = Float64.(rand(rng, 0:8, 40))
    m = INGARCH(2, 1)
    λ = simulate(m, θ, nothing; input = y)
    @test λ ≈ feedback_loop(θ, identity, y, zeros(2), zeros(1))
    h = (input = [3.0, 1.0], output = [2.0])
    @test simulate(m, θ, nothing; input = y, history = h) ≈
        feedback_loop(θ, identity, y, h.input, h.output)
    o = observe(m, (λ, θ) -> Poisson(λ))
    @test logpdf(o(θ), y) ≈ sum(logpdf.(Poisson.(λ), y))
    @test logpdf(o(θ; history = h), y) ≈ sum(
        logpdf.(Poisson.(feedback_loop(θ, identity, y, h.input, h.output)), y)
    )
    @test keys(parameter_space(m)) == (:ω, :α, :β)
end

@testitem "Log-linear INGARCH matches a hand loop" setup = [FeedbackLoops] begin
    rng = StableRNG(42)
    θ = (ω = 0.5, α = [0.4], β = [0.3, -0.2])
    y = Float64.(rand(rng, 0:8, 40))
    m = INGARCH(1, 2; loglinear = true)
    ν = feedback_loop(θ, log1p, y, zeros(1), zeros(2))
    @test simulate(m, θ, nothing; input = y) ≈ exp.(ν)
    o = observe(m, (λ, θ) -> Poisson(λ))
    @test logpdf(o(θ), y) ≈ sum(logpdf.(Poisson.(exp.(ν)), y))
end

@testitem "GARCH matches a hand loop" setup = [FeedbackLoops] begin
    rng = StableRNG(43)
    θ = (ω = 0.2, α = [0.2], β = [0.5, 0.1])
    ε = randn(rng, 50)
    m = GARCH(1, 2)
    v = simulate(m, θ, nothing; input = ε)
    @test v ≈ feedback_loop(θ, abs2, ε, zeros(1), zeros(2))
    o = observe(m, (v, θ) -> Normal(0, sqrt(v)))
    @test logpdf(o(θ), ε) ≈ sum(logpdf.(Normal.(0, sqrt.(v)), ε))
end

@testitem "Feedback draws follow the observations they feed" setup = [
    FeedbackLoops,
] begin
    rng = StableRNG(44)
    u = rand(rng, 60)
    θ = (ω = 2.0, α = [0.3], β = [0.4])
    o = observe(INGARCH(1, 1), (λ, θ) -> Poisson(λ))
    y = simulate(o, θ, nothing, u)
    yl, λ = draw_loop(θ, identity, identity, (λ, θ) -> Poisson(λ), u)
    @test y == yl
    @test simulate(INGARCH(1, 1), θ, nothing; input = Float64.(y)) ≈ λ
    θn = (ω = 0.3, α = [0.5], β = [0.2], r = 4.0)
    nb(λ, θ) = NegativeBinomial(θ.r, θ.r / (θ.r + λ))
    on = observe(
        INGARCH(1, 1; loglinear = true), nb; parameter_space = (; r = asℝ₊)
    )
    @test simulate(on, θn, nothing, u) ==
        first(draw_loop(θn, log1p, exp, nb, u))
    θg = (ω = 0.2, α = [0.3], β = [0.5])
    gauss(v, θ) = Normal(0, sqrt(v))
    og = observe(GARCH(1, 1), gauss)
    @test simulate(og, θg, nothing, u) ≈
        first(draw_loop(θg, abs2, identity, gauss, u))
    d = o(θ; length = 60)
    @test rand(StableRNG(44), d) == y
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

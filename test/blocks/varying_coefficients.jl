@testsnippet VaryingLoops begin
    using ComposableTimeSeries: AR, MA, ARIMA, replicate, link, observe,
        simulate, innovations, forecast, custom, statespace
    using Distributions: Normal, Poisson, logpdf
    using StableRNGs: StableRNG

    # Hand loops with coefficient `l` at step `t` in `c[l, t]`.
    function ar_loop(φ, u, h)
        p = size(φ, 1)
        y = vcat(h, zero(u))
        for t in eachindex(u)
            y[p + t] = u[t] + sum(φ[l, t] * y[p + t - l] for l in 1:p)
        end
        return y[(p + 1):end]
    end
    function ma_loop(θ, u, h)
        q = size(θ, 1)
        x = vcat(h, u)
        return map(eachindex(u)) do t
            x[q + t] + sum(θ[l, t] * x[q + t - l] for l in 1:q)
        end
    end
end

@testitem "Coefficients can change over time" setup = [VaryingLoops] begin
    rng = StableRNG(931)
    T, σ = 30, 0.7
    c, ε, x = 0.4 .* randn(rng, 2, T), randn(rng, T), randn(rng, T)
    h = randn(rng, 2)
    for (block, θ, loop) in (
            (AR(2), (; φ = c, σ), ar_loop),
            (MA(2), (; θ = c, σ), ma_loop),
        )
        y = simulate(block, θ, ε; input = x, history = h)
        @test y ≈ loop(c, σ .* ε .+ x, h)
        @test innovations(block, θ, y; input = x, history = h) ≈ σ .* ε
        d = block(θ; input = x, history = h)
        @test logpdf(d, y) ≈ sum(logpdf.(Normal(0, σ), σ .* ε))
        @test (@inferred logpdf(d, y)) isa Float64
        E = randn(rng, 3, T)
        Y = simulate(replicate(block, 3), θ, E)
        @test Y[2, :] ≈ simulate(block, θ, E[2, :])
    end
end

@testitem "Constant columns give the fixed coefficients" setup = [
    VaryingLoops,
] begin
    ε = randn(StableRNG(932), 25)
    φ, θ = [0.5, -0.2], [0.4]
    fixed = ARIMA(2, 1, 1)
    θf = (; θ, σ = 1.2, φ)
    θv = (θ = repeat(θ, 1, 25), σ = 1.2, φ = repeat(φ, 1, 25))
    y = simulate(fixed, θf, ε)
    @test simulate(fixed, θv, ε) ≈ y
    @test logpdf(fixed(θv), y) ≈ logpdf(fixed(θf), y)
end

@testitem "A series continues with the coefficients of its next steps" setup = [
    VaryingLoops,
] begin
    using ComposableRecurrences: Resume
    rng = StableRNG(933)
    c, ε = 0.4 .* randn(rng, 2, 20), randn(rng, 20)
    for (T, name) in ((AR, :φ), (MA, :θ))
        at(r) = NamedTuple{(name, :σ)}((c[:, r], 1.0))
        y = simulate(T(2), at(1:20), ε)
        (; state) = simulate(T(2), at(1:12), ε[1:12]; record = Resume())
        rest = simulate(T(2), at(13:20), ε[13:20]; history = state)
        @test rest ≈ y[13:20]
    end
end

@testitem "Varying coefficients throw clear errors" setup = [
    VaryingLoops,
] begin
    using ComposableRecurrences: Recurrence, TimeVarying
    using TransformVariables: as, asℝ, asℝ₊
    θ, y = (φ = fill(0.5, 1, 5), σ = 1.0), ones(5)
    @test_throws DimensionMismatch simulate(AR(2), θ, y)
    @test_throws DimensionMismatch statespace(AR(1), θ)
    # A longer series than there are coefficients.
    @test_throws DimensionMismatch simulate(AR(1), θ, ones(6))
    @test_throws DimensionMismatch innovations(AR(1), θ, ones(6))
    # The coefficients end with the observed steps.
    @test_throws ArgumentError forecast(AR(1)(θ), y, zeros(2))
    @test_throws ArgumentError forecast(link(AR(1), exp)(θ), y, zeros(2))
    @test_throws ArgumentError forecast(
        replicate(AR(1), 2)(θ), ones(2, 5), zeros(2, 2)
    )
    counts = observe(link(AR(1), exp), (μ, θ) -> Poisson(μ))
    @test_throws ArgumentError forecast(
        counts(θ; latent = y), [1, 0, 2, 1, 1], zeros(2), [0.5, 0.5]
    )
    user = custom(
        θ -> Recurrence(TimeVarying(θ.φ));
        parameter_space = (φ = as(Array, asℝ, 1, 5), σ = asℝ₊), nhistory = 1
    )
    @test simulate(user, θ, y) ≈ simulate(AR(1), θ, y)
    @test_throws ArgumentError forecast(user(θ), y, zeros(2))
end

@testsnippet Devices begin
    using ComposableTimeSeries: ARIMA, GARCH, INGARCH, StochasticVolatility,
        build, forecast, observe, parameter_space, replicate, simulate
    using ComposableRecurrences: EXECUTOR, Threaded
    using Adapt: adapt
    using Base.ScopedValues: with
    using Distributions: Normal, Poisson, logpdf
    using ForwardDiff: ForwardDiff
    using JLArrays: JLArray, JLArrays
    using StableRNGs: StableRNG
    using TransformVariables: as, transform
    JLArrays.allowscalar(false)

    model = replicate(ARIMA(1, 1, 1), 20)
    θ = (θ = [0.3], σ = 0.7, φ = [0.5])
    Y = simulate(model, θ, randn(StableRNG(1), 20, 30))
end

@testitem "Many series run and score on device arrays" setup = [Devices] begin
    ops = adapt(JLArray, build(model, θ))
    E = randn(StableRNG(2), 20, 30)
    Yd = simulate(model, θ, JLArray(E); operators = ops)
    @test Yd isa JLArray
    @test Array(Yd) ≈ simulate(model, θ, E)
    @test logpdf(model(θ; operators = ops), JLArray(Y)) ≈ logpdf(model(θ), Y)
    # Forward-mode gradients run with dual numbers on the device.
    t = as(parameter_space(model))
    function loglik(x, Y, device)
        θx = transform(t, x)
        device || return logpdf(model(θx), Y)
        ops = adapt(JLArray, build(model, θx))
        return logpdf(model(θx; operators = ops), Y)
    end
    x = [0.2, 0.0, 0.4]
    @test ForwardDiff.gradient(x -> loglik(x, JLArray(Y), true), x) ≈
        ForwardDiff.gradient(x -> loglik(x, Y, false), x)
    one = ARIMA(1, 1, 1)
    y = Y[1, :]
    d = one(θ; operators = adapt(JLArray, build(one, θ)))
    @test Array(forecast(d, JLArray(y), JLArray(zeros(5)))) ≈
        forecast(one(θ), y, zeros(5))
end

@testitem "Observations score on device arrays" setup = [Devices] begin
    rng = StableRNG(3)
    ε = 0.5 .* randn(rng, 40)
    θg = (ω = 0.2, α = [0.3], β = [0.5])
    garch = observe(GARCH(1, 1), (v, θ) -> Normal(0, sqrt(v)))
    dg = garch(θg; operators = adapt(JLArray, build(GARCH(1, 1), θg)))
    @test logpdf(dg, JLArray(ε)) ≈ logpdf(garch(θg), ε)
    θc = (ω = 2.0, α = [0.3], β = [0.4])
    counts = observe(INGARCH(1, 1), (λ, θ) -> Poisson(λ))
    c = Float64.(simulate(counts, θc, nothing, rand(rng, 40)))
    dc = counts(θc; operators = adapt(JLArray, build(INGARCH(1, 1), θc)))
    @test logpdf(dc, JLArray(c)) ≈ logpdf(counts(θc), c)
    θs = (φ = [0.9], σ = 0.3, τ = 0.5)
    sv = StochasticVolatility()
    η = randn(rng, 40)
    ys = simulate(sv, θs, η, rand(rng, 40))
    dsv = sv(
        θs; latent = JLArray(η),
        operators = adapt(JLArray, build(sv.block, θs))
    )
    @test logpdf(dsv, JLArray(ys)) ≈ logpdf(sv(θs; latent = η), ys)
end

@testitem "Many series run across threads" setup = [Devices] begin
    E = randn(StableRNG(4), 20, 30)
    threaded = Threaded(; min_work = 0)
    @test with(() -> simulate(model, θ, E), EXECUTOR => threaded) ≈
        simulate(model, θ, E)
    @test with(() -> logpdf(model(θ), Y), EXECUTOR => threaded) ≈
        logpdf(model(θ), Y)
end

@testitem "Every operator moves to a device" setup = [Devices] begin
    using ComposableTimeSeries: AR, Differencing, MA, SeasonalAR,
        SeasonalMA, VAR, VMA, innovations
    y, Y₂ = randn(StableRNG(5), 30), randn(StableRNG(6), 2, 30)
    varying = 0.3 .* randn(StableRNG(7), 2, 30)
    coupling = fill(0.2, 2, 2, 1)
    for (block, θ, x) in (
            (AR(2; noise = false), (; φ = varying), y),
            (MA(2; noise = false), (; θ = varying), y),
            (SeasonalAR(2, 4; noise = false), (; Φ = [0.3, 0.1]), y),
            (SeasonalMA(1, 4; noise = false), (; Θ = [0.3]), y),
            (Differencing(1; period = 4), (;), y),
            (VAR(2, 1; noise = false), (; φ = coupling), Y₂),
            (VMA(2, 1; noise = false), (; θ = coupling), Y₂),
        )
        operators = adapt(JLArray, build(block, θ))
        ahead = simulate(block, θ, nothing; input = JLArray(x), operators)
        @test ahead isa JLArray
        @test Array(ahead) ≈ simulate(block, θ, nothing; input = x)
        back = innovations(block, θ, JLArray(x); operators)
        @test back isa JLArray
        @test Array(back) ≈ innovations(block, θ, x)
    end
end

@testitem "An HSGP runs on device arrays" setup = [Devices] begin
    using ComposableTimeSeries: HSGP
    using KernelFunctions: Matern32Kernel
    one = HSGP(Matern32Kernel(); m = 6, n = 30, ahead = 5)
    rng = StableRNG(8)
    for (gp, ℓ, β) in (
            (one, 5.0, randn(rng, 6)),
            (replicate(one, 4), 5.0, randn(rng, 4, 6)),
            (replicate(one, 4), [4.0, 5.0, 6.0, 7.0], randn(rng, 4, 6)),
        )
        host, moved = (; ℓ, σ = 0.5, β), (; ℓ, σ = 0.5, β = JLArray(β))
        operators = adapt(JLArray, build(gp, host))
        f = simulate(gp, host, nothing)
        fd = simulate(gp, moved, nothing; operators)
        @test fd isa JLArray
        @test Array(fd) ≈ f
        counts = observe(gp, (f, θ) -> Poisson(exp(f)))
        y = Float64.(rand(rng, 0:3, size(f)...))
        @test logpdf(counts(moved; operators), JLArray(y)) ≈
            logpdf(counts(host), y)
    end
end

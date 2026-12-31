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
    @test logpdf(dc, JLArray(Int.(c))) ≈ logpdf(counts(θc), c)
    θs = (φ = [0.9], σ = 0.3, τ = 0.5)
    sv = StochasticVolatility()
    η = randn(rng, 40)
    ys = simulate(sv, θs, η, rand(rng, 40))
    dsv = sv(
        θs; latent = JLArray(η),
        operators = adapt(JLArray, build(sv.block, θs))
    )
    @test logpdf(dsv, JLArray(ys)) ≈ logpdf(sv(θs; latent = η), ys)
    u = rand(rng, 40)
    @test Array(
        simulate(sv, θs, JLArray(η), JLArray(u); operators = dsv.operators)
    ) ≈ simulate(sv, θs, η, u)
end

@testitem "Observations read their own vectors on a device" setup =
    [Devices] begin
    using ComposableTimeSeries: AR
    using TransformVariables: asℝ

    obs(μ, θ) = Normal(μ + θ.shift[2], θ.σ + θ.shift[1])
    θ = (φ = [0.5], σ = 0.3, shift = [0.4, -0.2])
    η, y = randn(StableRNG(5), 40), randn(StableRNG(6), 40)
    function bound(model, device, θ = θ)
        operators = adapt(device, build(model.block, θ))
        return model(θ; latent = device(η), operators)
    end
    own = observe(AR(1), obs; parameter_space = (; shift = as(Vector, asℝ, 2)))
    @test logpdf(bound(own, JLArray), JLArray(y)) ≈ logpdf(bound(own, Array), y)
    # `φ` belongs to the block.
    other = observe(AR(1), (μ, θ) -> Normal(μ, θ.φ[1]))
    @test_throws "vectors named in the `parameter_space`" logpdf(
        bound(other, JLArray, (; θ.φ, θ.σ)), JLArray(y)
    )
end

# JLArrays runs a kernel that a GPU refuses, or that Mooncake cannot follow, so
# these look at what the kernel is given.
@testitem "A kernel takes parameters as numbers" setup = [Devices] begin
    using ComposableTimeSeries: ComposableTimeSeries
    using Distributions: Gamma, TDist, truncated
    ext = Base.get_extension(
        ComposableTimeSeries, :ComposableTimeSeriesGPUArraysCoreExt
    )
    inner = (σ = 0.5, n = 2, β = [0.1])
    θ = (; ω = 0.2, α = [0.3], inner, τ = [1.0, 2.0])
    readable = ext._readable(θ, Val((:τ,)))
    @test readable.ω == 0.2
    @test (readable.inner.σ, readable.inner.n) == (0.5, 2)
    @test readable.τ == (1.0, 2.0)
    @test readable.α isa ext._NotNamed
    @test_throws "numbers and vectors" ext._readable(
        (; τ = ones(2, 2)), Val((:τ,))
    )
    half = truncated(Normal(0.5, 2.0); lower = 0.0)
    for x in (
            readable, Normal(0.1, 0.5), 0.5 * TDist(4.0), Gamma(2.0, 3.0), half,
        )
        numbers, shape = ext._split(x)
        @test all(n -> n isa Real, numbers)
        # Nothing is left for a kernel to hold.
        @test Base.issingletontype(typeof(shape))
        @test (@inferred ext._join(shape, (numbers..., :rest))) == (x, (:rest,))
    end
    x = JLArray(abs.(randn(StableRNG(7), 20)))
    for d in (0.5 * TDist(4.0), Gamma(2.0, 3.0), half)
        @test ext._density_sum(d, x) ≈ sum(v -> logpdf(d, v), Array(x))
    end
end

@testitem "Many series run across threads" setup = [Devices] begin
    E = randn(StableRNG(4), 20, 30)
    threaded = Threaded(; min_work = 0)
    @test with(() -> simulate(model, θ, E), EXECUTOR => threaded) ≈
        simulate(model, θ, E)
    @test with(() -> logpdf(model(θ), Y), EXECUTOR => threaded) ≈
        logpdf(model(θ), Y)
end

@testitem "A spline runs on device arrays" setup = [Devices] begin
    using ComposableTimeSeries: RandomWalk, Spline, chain
    curve = chain(RandomWalk(), Spline(30; every = 6))
    ε = randn(StableRNG(3), 4, 8)
    θ = (; σ = 0.4)
    for (model, draws) in ((curve, ε[1, :]), (replicate(curve, 4), ε))
        operators = adapt(JLArray, build(model, θ))
        y = simulate(model, θ, JLArray(draws); operators)
        @test y isa JLArray
        @test Array(y) ≈ simulate(model, θ, draws)
    end
end

@testitem "Changepoints run on device arrays" setup = [Devices] begin
    using ComposableTimeSeries: Changepoints, RandomWalk, chain
    steps = chain(RandomWalk(), Changepoints(30; every = 9))
    ε = randn(StableRNG(3), 4, 4)
    θ = (; σ = 0.4, delay = exp.(randn(StableRNG(4), 9, 3)))
    for (model, draws) in ((steps, ε[1, :]), (replicate(steps, 4), ε))
        operators = adapt(JLArray, build(model, θ))
        y = simulate(model, θ, JLArray(draws); operators)
        @test y isa JLArray
        @test Array(y) ≈ simulate(model, θ, draws)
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
        # Weights in `Float32`, with the basis copied on the call or before it.
        single = (; ℓ = Float32.(ℓ), σ = 0.5f0, β = JLArray(Float32.(β)))
        for block in (gp, adapt(JLArray{Float32}, gp))
            operators = adapt(JLArray, build(block, single))
            fs = simulate(block, single, nothing; operators)
            @test fs isa JLArray{Float32}
            @test Array(fs) ≈ f
        end
        counts = observe(gp, (f, θ) -> Poisson(exp(f)))
        y = Float64.(rand(rng, 0:3, size(f)...))
        @test logpdf(counts(moved; operators), JLArray(y)) ≈
            logpdf(counts(host), y)
    end
end

@testitem "Blocks and models run on device arrays" setup = [Devices] begin
    using ComposableTimeSeries: AR, ARIMAX, Differencing, MA, RandomWalk,
        SARIMA, SeasonalAR, SeasonalMA, VAR, VMA, innovations, nhistory
    rng = StableRNG(5)
    y, Y₂ = randn(rng, 30), randn(rng, 2, 30)
    varying, coupling = 0.3 .* randn(rng, 2, 30), fill(0.2, 2, 2, 1)
    device(x) = JLArray(x)
    device(::Nothing) = nothing
    θ₁ = (θ = [0.3], σ = 0.7, φ = [0.5, -0.2])
    # Blocks run on `y` as their input from a history, and models on draws.
    for (block, θ, ε, input) in (
            (AR(2), (φ = [0.5, -0.2], σ = 0.7), nothing, y),
            (MA(2), (θ = [0.4, 0.2], σ = 0.7), nothing, y),
            (RandomWalk(), (; σ = 0.7), nothing, y),
            (Differencing(2), (;), nothing, y),
            (Differencing(1; period = 4), (;), nothing, y),
            (AR(2; noise = false), (; φ = varying), nothing, y),
            (MA(2; noise = false), (; θ = varying), nothing, y),
            (SeasonalAR(2, 4; noise = false), (; Φ = [0.3, 0.1]), nothing, y),
            (SeasonalMA(1, 4; noise = false), (; Θ = [0.3]), nothing, y),
            (VAR(2, 1; noise = false), (; φ = coupling), nothing, Y₂),
            (VMA(2, 1; noise = false), (; θ = coupling), nothing, Y₂),
            (ARIMA(2, 1, 1), θ₁, y, nothing),
            (
                SARIMA((1, 0, 1), (1, 1, 0), 4),
                (θ = [0.3], σ = 0.7, Θ = Float64[], φ = [0.5], Φ = [0.2]), y,
                nothing,
            ),
            (
                ARIMAX(2, 1, 1, 2; max_lag = 1),
                merge(θ₁, (; β = [1.0 0.5; -0.7 0.2])), y, Y₂,
            ),
        )
        operators = adapt(JLArray, build(block, θ))
        # With a history for the plain blocks, which are the first four.
        history = haskey(θ, :σ) && ε === nothing || θ == (;) ?
            randn(rng, nhistory(block)) : nothing
        x = simulate(block, θ, ε; input, history)
        xd = simulate(
            block, θ, device(ε); input = device(input),
            history = device(history), operators
        )
        @test xd isa JLArray
        @test Array(xd) ≈ x
        # A block's own input is what it recovers; covariates are given again.
        given = ε === nothing ? nothing : input
        ed = innovations(
            block, θ, xd; input = device(given), history = device(history),
            operators
        )
        @test ed isa JLArray
        @test Array(ed) ≈ (ε === nothing ? input : θ.σ .* ε)
    end
end

@testitem "Correlated series run and score on device arrays" setup =
    [Devices] begin
    using ComposableTimeSeries: correlate
    several = correlate(model)
    space = as(parameter_space(several))
    x = 0.2 .* sin.(1:(3 + 190))
    E = randn(StableRNG(10), 20, 30)
    function run(x, E)
        θ = transform(space, x)
        operators = build(several, θ)
        E isa JLArray && (operators = adapt(JLArray, operators))
        path = simulate(several, θ, E; operators)
        return path, logpdf(several(θ; operators), E)
    end
    path, density = run(x, JLArray(E))
    @test path isa JLArray
    @test Array(path) ≈ run(x, E)[1]
    @test density ≈ run(x, E)[2]
    @test ForwardDiff.gradient(x -> run(x, JLArray(E))[2], x) ≈
        ForwardDiff.gradient(x -> run(x, E)[2], x)
end

@testitem "Vector models score on device arrays" setup = [Devices] begin
    using ComposableTimeSeries: VAR
    y = randn(StableRNG(9), 2, 30)
    θ = (φ = fill(0.2, 2, 2, 1), σ = [0.5, 0.8])
    operators = adapt(JLArray, build(VAR(2, 1), θ))
    @test logpdf(VAR(2, 1)(θ; operators), JLArray(y)) ≈
        logpdf(VAR(2, 1)(θ), y)
end

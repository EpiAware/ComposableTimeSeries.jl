@testsnippet CovariateLoops begin
    using ComposableTimeSeries: AR, ARIMA, ARIMAX, Covariates, RandomWalk,
        regress, add, chain, link, replicate, simulate, innovations,
        parameter_space, build
    using Distributions: Normal, logpdf
    using StableRNGs: StableRNG

    # The sum over covariates and lags, from the defining equation.
    function effect_loop(β, x, h)
        k, T = size(x)
        L = size(β, 2) - 1
        z = hcat(h, x)
        return [
            sum(β[j, l + 1] * z[j, L + t - l] for j in 1:k, l in 0:L)
                for t in 1:T
        ]
    end
end

@testitem "Covariates match a hand loop" setup = [CovariateLoops] begin
    rng = StableRNG(31)
    x, h = randn(rng, 3, 25), randn(rng, 3, 2)
    β = randn(rng, 3, 3)
    c = Covariates(3; max_lag = 2)
    y = simulate(c, (; β), nothing; input = x, history = h)
    @test y ≈ effect_loop(β, x, h)
    @test simulate(c, (; β), nothing; input = x) ≈
        effect_loop(β, x, zeros(3, 2))
    @test keys(parameter_space(c)) == (:β,)
    @test_throws ArgumentError innovations(c, (; β), y; input = x)
end

@testitem "regress and ARIMAX match a hand loop" setup = [CovariateLoops] begin
    rng = StableRNG(32)
    x, ε = randn(rng, 2, 40), randn(rng, 40)
    θ = (θ = [0.3], σ = 0.8, φ = [0.5], β = [1.0 0.5; -0.7 0.2])
    m = ARIMAX(1, 1, 1, 2; max_lag = 1)
    y = simulate(m, θ, ε; input = x)
    η = simulate(ARIMA(1, 1, 1), θ, ε)
    @test y ≈ η .+ effect_loop(θ.β, x, zeros(2, 1))
    @test innovations(m, θ, y; input = x) ≈ θ.σ .* ε
    @test logpdf(m(θ; input = x), y) ≈ logpdf(ARIMA(1, 1, 1)(θ), η)
    h = (nothing, randn(rng, 2, 1))
    yh = simulate(m, θ, ε; input = x, history = h)
    @test yh ≈ η .+ effect_loop(θ.β, x, h[2])
    @test innovations(m, θ, yh; input = x, history = h) ≈ θ.σ .* ε
    r = regress(AR(1), Covariates(1))
    θr = (φ = [0.5], σ = 1.0, β = fill(2.0, 1, 1))
    @test simulate(r, θr, [1.0, 0.0]; input = [1.0 1.0]) ≈ [3.0, 2.5]
end

@testitem "regress composes with the other verbs" setup = [CovariateLoops] begin
    rng = StableRNG(35)
    x, ε = randn(rng, 2, 30), randn(rng, 30)
    θ = (θ = [0.3], σ = 0.8, φ = [0.5], β = [1.0 0.5; -0.7 0.2])
    m = ARIMAX(1, 0, 1, 2; max_lag = 1)
    y = simulate(m, θ, ε; input = x)
    positive = link(m, exp)
    @test simulate(positive, θ, ε; input = x) ≈ exp.(y)
    @test logpdf(positive(θ; input = x), exp.(y)) ≈
        logpdf(m(θ; input = x), y) - sum(y)
    E = randn(rng, 2, 30)
    r = replicate(m, 2)
    Y = simulate(r, θ, E; input = x)
    for i in 1:2
        @test Y[i, :] ≈ simulate(m, θ, E[i, :]; input = x)
    end
    @test innovations(r, θ, Y; input = x) ≈ θ.σ .* E
    s = regress(add(level = RandomWalk(), cycle = AR(1)), Covariates(2))
    θs = (level = (; σ = 1.0), cycle = (φ = [0.5], σ = 1.0), β = θ.β[:, 1:1])
    εs = (level = ε, cycle = randn(rng, 30))
    @test simulate(s, θs, εs; input = x) ≈
        simulate(add(level = RandomWalk(), cycle = AR(1)), θs, εs) .+
        effect_loop(θs.β, x, zeros(2, 0))
    @test_throws ArgumentError add(reg = m, level = RandomWalk())
    @test_throws ArgumentError add(reg = link(m, exp), level = RandomWalk())
    @test_throws ArgumentError add(reg = replicate(m, 2), level = RandomWalk())
    @test_throws ArgumentError chain(
        AR(1), regress(AR(1; noise = false), Covariates(1))
    )
    @test_throws ArgumentError chain(AR(1), link(m, exp))
    @test_throws ArgumentError chain(AR(1), Covariates(1))
    @test_throws ArgumentError add(x = Covariates(1), level = RandomWalk())
end

@testitem "Covariates throw clear errors" setup = [CovariateLoops] begin
    θ = (θ = Float64[], σ = 1.0, φ = [0.5], β = ones(2, 1))
    m = ARIMAX(1, 0, 0, 2)
    @test_throws ArgumentError simulate(m, θ, [1.0])
    @test_throws DimensionMismatch simulate(
        m, merge(θ, (; β = ones(1, 1))), [1.0]; input = ones(2, 1)
    )
    @test_throws DimensionMismatch simulate(
        Covariates(2; max_lag = 1), (; β = ones(2, 2)), nothing;
        input = ones(2, 3), history = zeros(1, 1)
    )
    @test_throws DimensionMismatch simulate(
        m, θ, [1.0, 2.0]; input = ones(3, 2)
    )
    @test_throws DimensionMismatch simulate(
        m, θ, [1.0, 2.0]; input = ones(2, 3)
    )
    @test_throws ArgumentError simulate(
        m, θ, [1.0]; input = ones(2, 1), history = zeros(1)
    )
    @test_throws ArgumentError simulate(
        Covariates(1), (; β = ones(1, 1)), [1.0]; input = ones(1, 1)
    )
    @test_throws ArgumentError Covariates(0)
    @test_throws ArgumentError regress(Covariates(1), Covariates(1))
    @test_throws ArgumentError regress(m, Covariates(1))
    @test_throws ArgumentError regress(link(m, exp), Covariates(1))
    @test_throws ArgumentError regress(replicate(m, 2), Covariates(1))
end

@testitem "ARIMAX is type stable" setup = [CovariateLoops] begin
    using TransformVariables: as, dimension, transform_and_logjac
    rng = StableRNG(33)
    x, y = randn(rng, 2, 30), randn(rng, 30)
    m = ARIMAX(1, 1, 1, 2; max_lag = 1)
    function objective(m, z, y, x)
        θ, lj = transform_and_logjac(as(parameter_space(m)), z)
        return logpdf(m(θ; input = x), y) + lj
    end
    z = randn(rng, dimension(as(parameter_space(m))))
    @test (@inferred objective(m, z, y, x)) isa Float64
end

@testitem "ARIMAX runs on device arrays" setup = [CovariateLoops] begin
    using Adapt: adapt
    using JLArrays: JLArray
    rng = StableRNG(34)
    x, ε = randn(rng, 2, 20), randn(rng, 20)
    θ = (θ = [0.3], σ = 0.8, φ = [0.5], β = [1.0 0.5; -0.7 0.2])
    m = ARIMAX(1, 1, 1, 2; max_lag = 1)
    ops = adapt(JLArray, build(m, θ))
    y = simulate(m, θ, ε; input = x)
    yd = simulate(m, θ, JLArray(ε); input = JLArray(x), operators = ops)
    @test yd isa JLArray
    @test Array(yd) ≈ y
    ed = innovations(m, θ, yd; input = JLArray(x), operators = ops)
    @test Array(ed) ≈ θ.σ .* ε
end

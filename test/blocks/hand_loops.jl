@testsnippet HandLoops begin
    using ComposableTimeSeries: AR, MA, Differencing, RandomWalk, simulate,
        innovations, parameter_space, nhistory, nnoise
    using Distributions: Normal, logpdf
    using StableRNGs: StableRNG

    # Hand loops over time, one per block, from the defining equations.
    function ar_loop(φ, u, h)
        y = vcat(h, zero(u))
        p = length(φ)
        for t in eachindex(u)
            y[p + t] = u[t] + sum(φ[l] * y[p + t - l] for l in 1:p; init = 0)
        end
        return y[(p + 1):end]
    end
    function ma_loop(θ, u, h)
        x = vcat(h, u)
        q = length(θ)
        return [
            x[q + t] + sum(θ[l] * x[q + t - l] for l in 1:q; init = 0)
                for t in eachindex(u)
        ]
    end
    # (1 - B)^d y_t = u_t, solved for y_t.
    function difference_loop(u, h, d)
        y = vcat(h, zero(u))
        c = [(-1)^k * binomial(d, k) for k in 1:d]
        for t in eachindex(u)
            y[d + t] = u[t] - sum(c[k] * y[d + t - k] for k in 1:d)
        end
        return y[(d + 1):end]
    end
end

@testitem "AR matches a hand loop" setup = [HandLoops] begin
    rng = StableRNG(1)
    θ = (φ = [0.5, -0.3, 0.1], σ = 0.7)
    ε, x, h = randn(rng, 40), randn(rng, 40), randn(rng, 3)
    y = simulate(AR(3), θ, ε; input = x, history = h)
    @test y ≈ ar_loop(θ.φ, θ.σ .* ε .+ x, h)
    @test innovations(AR(3), θ, y; input = x, history = h) ≈ θ.σ .* ε
    ℓ = logpdf(AR(3)(θ; input = x, history = h, noise = θ -> Normal(0, θ.σ)), y)
    @test ℓ ≈ sum(logpdf.(Normal(0, θ.σ), θ.σ .* ε))
    @test simulate(AR(3; noise = false), (; φ = θ.φ), nothing; input = x) ≈
        ar_loop(θ.φ, x, zeros(3))
    @test keys(parameter_space(AR(3; noise = false))) == (:φ,)
    @test (nhistory(AR(3)), nnoise(AR(3)), nnoise(AR(3; noise = false))) ==
        (3, 1, 0)
end

@testitem "MA matches a hand loop" setup = [HandLoops] begin
    rng = StableRNG(2)
    θ = (θ = [0.4, 0.2], σ = 1.3)
    ε, x, h = randn(rng, 40), randn(rng, 40), randn(rng, 2)
    y = simulate(MA(2), θ, ε; input = x, history = h)
    @test y ≈ ma_loop(θ.θ, θ.σ .* ε .+ x, h)
    @test innovations(MA(2), θ, y; input = x, history = h) ≈ θ.σ .* ε
    @test simulate(MA(2; noise = false), (; θ = θ.θ), nothing; input = x) ≈
        ma_loop(θ.θ, x, zeros(2))
    @test (nhistory(MA(2)), nnoise(MA(2))) == (2, 1)
end

@testitem "Differencing matches a hand loop" setup = [HandLoops] begin
    rng = StableRNG(3)
    x = randn(rng, 30)
    for d in 1:3
        h = randn(rng, d)
        y = simulate(Differencing(d), (;), nothing; input = x, history = h)
        @test y ≈ difference_loop(x, h, d)
        @test innovations(Differencing(d), (;), y; history = h) ≈ x
        @test (nhistory(Differencing(d)), nnoise(Differencing(d))) == (d, 0)
    end
    @test parameter_space(Differencing(2)) == (;)
    @test_throws ArgumentError simulate(Differencing(1), (;), nothing)
end

@testitem "RandomWalk matches a hand loop" setup = [HandLoops] begin
    rng = StableRNG(4)
    θ = (; σ = 0.5)
    ε, x = randn(rng, 30), randn(rng, 30)
    y = simulate(RandomWalk(), θ, ε; input = x, history = [2.0])
    @test y ≈ 2.0 .+ cumsum(θ.σ .* ε .+ x)
    @test innovations(RandomWalk(), θ, y; input = x, history = [2.0]) ≈
        θ.σ .* ε
    @test (nhistory(RandomWalk()), nnoise(RandomWalk())) == (1, 1)
end

@testitem "Log likelihoods are type stable from unconstrained values" setup = [
    HandLoops,
] begin
    using TransformVariables: as, dimension, transform_and_logjac
    rng = StableRNG(5)
    y = randn(rng, 30)
    function objective(block, x, y)
        θ, lj = transform_and_logjac(as(parameter_space(block)), x)
        return logpdf(block(θ; noise = θ -> Normal(0, θ.σ)), y) + lj
    end
    for block in (AR(2), MA(2), RandomWalk())
        x = randn(rng, dimension(as(parameter_space(block))))
        @test (@inferred objective(block, x, y)) isa Float64
    end
end

@testitem "Blocks run on device arrays" setup = [HandLoops] begin
    using Adapt: adapt
    using ComposableTimeSeries: build
    using JLArrays: JLArray
    rng = StableRNG(6)
    x, h = randn(rng, 20), randn(rng, 2)
    for (block, θ) in (
            (AR(2), (φ = [0.5, -0.2], σ = 0.7)),
            (MA(2), (θ = [0.4, 0.2], σ = 0.7)),
            (Differencing(2), (;)),
            (RandomWalk(), (; σ = 0.7)),
        )
        hb = h[1:nhistory(block)]
        ops = adapt(JLArray, build(block, θ))
        y = simulate(block, θ, nothing; input = x, history = hb)
        yd = simulate(
            block, θ, nothing; input = JLArray(x), history = JLArray(hb),
            operators = ops
        )
        @test yd isa JLArray
        @test Array(yd) ≈ y
        ed = innovations(
            block, θ, yd; history = JLArray(hb), operators = ops
        )
        @test Array(ed) ≈ x
    end
end

@testitem "Blocks check their inputs" setup = [HandLoops] begin
    using ComposableTimeSeries: noise_scale
    @test_throws ArgumentError AR(-1)
    @test_throws ArgumentError MA(-1)
    @test_throws ArgumentError Differencing(-1)
    @test simulate(AR(0), (φ = Float64[], σ = 2.0), [1.0, 2.0]) == [2.0, 4.0]
    @test_throws DimensionMismatch simulate(AR(2), (φ = [0.5], σ = 1.0), [1.0])
    @test_throws DimensionMismatch simulate(MA(2), (θ = [0.5], σ = 1.0), [1.0])
    @test_throws DimensionMismatch simulate(
        AR(2), (φ = [0.5, 0.1], σ = 1.0), [1.0]; history = [1.0]
    )
    @test_throws ArgumentError simulate(
        AR(1; noise = false), (; φ = [0.5]), [1.0]
    )
    @test_throws ArgumentError simulate(Differencing(1), (;), [1.0])
    @test noise_scale(MA(1), (θ = [0.1], σ = 3.0)) == 3.0
end

@testitem "Blocks keep the element type" setup = [HandLoops] begin
    x = randn(StableRNG(7), Float32, 10)
    for (block, θ) in (
            (AR(1), (φ = Float32[0.5], σ = 1.0f0)),
            (MA(1), (θ = Float32[0.5], σ = 1.0f0)),
            (RandomWalk(), (; σ = 1.0f0)),
        )
        y = simulate(block, θ, x)
        @test eltype(y) == Float32
        @test eltype(innovations(block, θ, y)) == Float32
    end
    y = simulate(Differencing(2), (;), nothing; input = x)
    @test eltype(y) == Float32
    @test eltype(innovations(Differencing(2), (;), y)) == Float32
end

@testitem "Series in rows start from zeros by default" setup = [HandLoops] begin
    x = randn(StableRNG(8), 2, 5)
    for (block, θ) in (
            (AR(1), (φ = [0.5], σ = 1.0)),
            (MA(2), (θ = [0.5, -0.2], σ = 1.0)),
            (RandomWalk(), (; σ = 1.0)),
        )
        h = zeros(2, nhistory(block))
        y = simulate(block, θ, x)
        @test y == simulate(block, θ, x; history = h)
        @test innovations(block, θ, y) ≈ x
    end
end

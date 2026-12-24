@testitem "Blocks match a loop over time" setup = [Loops] begin
    using ComposableTimeSeries: AR, Differencing, MA, RandomWalk, SeasonalAR,
        SeasonalMA, SeasonalVAR, SeasonalVMA, VAR, VMA, noise_scale

    rng, T = StableRNG(1), 40
    φ, θ, σ = [0.5, -0.3, 0.1], [0.4, 0.2], 0.7
    varying = 0.4 .* randn(rng, 2, T)
    C = 0.3 .* randn(rng, 2, 2, 2)
    s₂ = [1.0, 0.5]
    # The coefficient at a lag and step, for each layout of the parameters.
    fixed(c) = (l, t) -> c[l]
    moving(c) = (l, t) -> c[l, t]
    coupled(c) = (l, t) -> c[:, :, l]
    seasonal(c, s) = (l, t) -> l % s == 0 ? c(l ÷ s, t) : zero(c(1, t))
    difference(d) = (l, t) -> -(-1)^l * binomial(d, l)
    for (block, θb, loop, c) in (
            (n -> AR(3; noise = n), (; φ, σ), ar_loop, fixed(φ)),
            (n -> MA(2; noise = n), (; θ, σ), ma_loop, fixed(θ)),
            (
                n -> AR(2; noise = n), (; φ = varying, σ), ar_loop,
                moving(varying),
            ),
            (
                n -> MA(2; noise = n), (; θ = varying, σ), ma_loop,
                moving(varying),
            ),
            (
                n -> SeasonalAR(2, 4; noise = n), (; Φ = θ, σ), ar_loop,
                seasonal(fixed(θ), 4),
            ),
            (
                n -> SeasonalMA(2, 4; noise = n), (; Θ = θ, σ), ma_loop,
                seasonal(fixed(θ), 4),
            ),
            (n -> VAR(2, 2; noise = n), (φ = C, σ = s₂), ar_loop, coupled(C)),
            (n -> VMA(2, 2; noise = n), (θ = C, σ = s₂), ma_loop, coupled(C)),
            (
                n -> SeasonalVAR(2, 2, 3; noise = n), (Φ = C, σ = s₂), ar_loop,
                seasonal(coupled(C), 3),
            ),
            (
                n -> SeasonalVMA(2, 2, 3; noise = n), (Θ = C, σ = s₂), ma_loop,
                seasonal(coupled(C), 3),
            ),
            (
                n -> n ? RandomWalk() : Differencing(1), (; σ), ar_loop,
                difference(1),
            ),
            (n -> Differencing(2), (; σ), ar_loop, difference(2)),
            (n -> Differencing(3), (; σ), ar_loop, difference(3)),
            (
                n -> Differencing(2; period = 4), (; σ), ar_loop,
                seasonal(difference(2), 4),
            ),
        )
        rows(n) = θb.σ isa Real ? (n,) : (2, n)
        noisy, quiet = block(true), block(false)
        p = nhistory(noisy)
        ε, input = randn(rng, rows(T)...), randn(rng, rows(T)...)
        history = randn(rng, rows(p)...)
        # Without noise, the parameters have no scale.
        θq = Base.structdiff(θb, NamedTuple{(:σ,)})
        @test nnoise(quiet) == 0
        @test keys(parameter_space(quiet)) == keys(θq)
        y = simulate(quiet, θq, nothing; input, history)
        @test steps(y) ≈ loop(c, steps(input), steps(history))
        @test innovations(quiet, θq, y; history) ≈ input
        @test innovations(quiet, θq, y; input, history) ≈ zero(input) atol =
            1.0e-10
        @test_throws ArgumentError simulate(quiet, θq, ε)
        @test_throws ArgumentError simulate(quiet, θq, nothing)
        nnoise(noisy) == 0 && continue

        @test nnoise(noisy) == length(θb.σ)
        @test keys(parameter_space(noisy)) == keys(θb)
        @test noise_scale(noisy, θb) == θb.σ
        u = θb.σ .* ε
        y = simulate(noisy, θb, ε; input, history)
        @test steps(y) ≈ loop(c, steps(u .+ input), steps(history))
        @test innovations(noisy, θb, y; input, history) ≈ u
        d = noisy(θb; input, history)
        @test (@inferred logpdf(d, y)) ≈ sum(logpdf.(Normal.(0, θb.σ), u))
        # The history is zeros by default.
        @test simulate(noisy, θb, ε) ==
            simulate(noisy, θb, ε; history = zero(history))
        noisy isa Union{AR, MA, RandomWalk} || continue
        # Several series run as rows, from zeros by default.
        E = randn(rng, 2, T)
        Y = simulate(noisy, θb, E)
        @test Y[2, :] ≈ simulate(noisy, θb, E[2, :])
        @test Y == simulate(noisy, θb, E; history = zeros(2, p))
        @test innovations(noisy, θb, Y) ≈ θb.σ .* E
    end
end

@testitem "Blocks check their inputs" setup = [Loops] begin
    using ComposableTimeSeries: AR, Differencing, MA
    @test_throws ArgumentError AR(-1)
    @test_throws ArgumentError MA(-1)
    @test_throws ArgumentError Differencing(-1)
    @test simulate(AR(0), (φ = Float64[], σ = 2.0), [1.0, 2.0]) == [2.0, 4.0]
    @test_throws DimensionMismatch simulate(AR(2), (φ = [0.5], σ = 1.0), [1.0])
    @test_throws DimensionMismatch simulate(MA(2), (θ = [0.5], σ = 1.0), [1.0])
    @test_throws DimensionMismatch simulate(
        AR(2), (φ = [0.5, 0.1], σ = 1.0), [1.0]; history = [1.0]
    )
end

@testitem "Blocks keep the element type" setup = [Loops] begin
    using ComposableTimeSeries: AR, Differencing, MA, RandomWalk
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

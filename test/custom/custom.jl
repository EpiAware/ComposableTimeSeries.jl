@testsnippet SmoothCapBlock begin
    using ComposableTimeSeries: AR, Differencing, custom, chain, add, simulate,
        innovations, parameter_space, nnoise
    using ComposableRecurrences: ComposableRecurrences, Recurrence,
        Convolution
    using Distributions: Normal, logpdf
    using StableRNGs: StableRNG
    using TransformVariables: as, asℝ, asℝ₊, as𝕀

    # A user's modifier: exponential smoothing then a soft cap,
    #     s' = a s + (1 - a) v,    v' = c tanh(s' / c).
    struct SmoothCap{A, C}
        a::A
        c::C
    end
    ComposableRecurrences.init(::SmoothCap, θ, history) = last(history)
    function ComposableRecurrences.step(::SmoothCap, θ, v, s)
        s′ = θ.a * s + (1 - θ.a) * v
        return θ.c * tanh(s′ / θ.c), s′
    end

    capped = custom(
        θ -> Recurrence(θ.φ; modifiers = (SmoothCap(θ.a, θ.c),));
        parameter_space = (
            φ = as(Vector, asℝ, 1), σ = asℝ₊, a = as𝕀, c = asℝ₊,
        ),
        nhistory = 1
    )

    function capped_loop(θ, u)
        y = zero(u)
        yprev, s = 0.0, 0.0
        for t in eachindex(u)
            v = θ.φ[1] * yprev + u[t]
            s = θ.a * s + (1 - θ.a) * v
            y[t] = θ.c * tanh(s / θ.c)
            yprev = y[t]
        end
        return y
    end
end

@testitem "A custom block matches a hand loop" setup = [SmoothCapBlock] begin
    rng = StableRNG(21)
    θ = (φ = [0.7], σ = 0.6, a = 0.4, c = 1.5)
    ε, x = randn(rng, 50), randn(rng, 50)
    y = simulate(capped, θ, ε; input = x)
    @test y ≈ capped_loop(θ, θ.σ .* ε .+ x)
    @test nnoise(capped) == 1
    @test keys(parameter_space(capped)) == (:φ, :σ, :a, :c)
    @test_throws ArgumentError innovations(capped, θ, y)
end

@testitem "A custom block composes" setup = [SmoothCapBlock] begin
    rng = StableRNG(22)
    θ = (φ = [0.7], σ = 0.6, a = 0.4, c = 1.5)
    ε = randn(rng, 40)
    y = simulate(chain(capped, Differencing(1)), θ, ε)
    @test y ≈ cumsum(capped_loop(θ, θ.σ .* ε))
    m = add(capped = capped, cycle = AR(1))
    θs = (capped = θ, cycle = (φ = [0.5], σ = 1.0))
    εs = (capped = ε, cycle = randn(rng, 40))
    @test simulate(m, θs, εs) ≈ simulate(capped, θ, ε) .+
        simulate(AR(1), θs.cycle, εs.cycle)
end

@testitem "A custom block with an inverse has a likelihood" setup = [
    SmoothCapBlock,
] begin
    rng = StableRNG(23)
    ar = custom(
        θ -> Recurrence(θ.φ);
        inverse = θ -> Convolution(vcat(1.0, -θ.φ)),
        parameter_space = (φ = as(Vector, asℝ, 2), σ = asℝ₊), nhistory = 2
    )
    θ = (φ = [0.5, -0.2], σ = 0.8)
    ε = randn(rng, 40)
    y = simulate(ar, θ, ε)
    @test y ≈ simulate(AR(2), θ, ε)
    @test innovations(ar, θ, y) ≈ θ.σ .* ε
    @test logpdf(ar(θ; noise = θ -> Normal(0, θ.σ)), y) ≈
        logpdf(AR(2)(θ; noise = θ -> Normal(0, θ.σ)), y)
end

@testitem "custom checks its arguments" setup = [SmoothCapBlock] begin
    @test_throws ArgumentError custom(
        θ -> Recurrence(θ.φ); parameter_space = (; φ = as(Vector, asℝ, 1)),
        nhistory = 1
    )
    quiet = custom(
        θ -> Recurrence(θ.φ); parameter_space = (; φ = as(Vector, asℝ, 1)),
        nhistory = 1, noise = false
    )
    @test nnoise(quiet) == 0
    @test simulate(quiet, (; φ = [0.5]), nothing; input = [1.0, 0.0]) ≈
        [1.0, 0.5]
    @test_throws ArgumentError custom(
        θ -> Recurrence(θ.φ); parameter_space = (; φ = as(Vector, asℝ, 1)),
        nhistory = -1, noise = false
    )
end

@testitem "custom checks its operators" setup = [SmoothCapBlock] begin
    bad_type = custom(
        θ -> θ.φ; parameter_space = (; φ = as(Vector, asℝ, 1)), nhistory = 1,
        noise = false
    )
    @test_throws ArgumentError simulate(
        bad_type, (; φ = [0.5]), nothing; input = [1.0]
    )
    short = custom(
        θ -> Recurrence(θ.φ); parameter_space = (; φ = as(Vector, asℝ, 2)),
        nhistory = 1, noise = false
    )
    @test_throws ArgumentError simulate(
        short, (; φ = [0.5, 0.1]), nothing; input = [1.0]
    )
    bad_inverse = custom(
        θ -> Recurrence(θ.φ); inverse = θ -> Convolution([1.0]),
        parameter_space = (; φ = as(Vector, asℝ, 1)), nhistory = 1,
        noise = false
    )
    @test_throws ArgumentError innovations(bad_inverse, (; φ = [0.5]), [1.0])
    @test sprint(show, capped) ==
        "custom block with noise, parameters φ, σ, a, c, nhistory 1"
end

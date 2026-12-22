@testsnippet VARLoop begin
    using ComposableTimeSeries: VAR, AR, chain, Differencing, replicate,
        simulate, innovations, parameter_space, nhistory, nnoise
    using Distributions: MvNormal, Normal, logpdf
    using LinearAlgebra: Diagonal
    using StableRNGs: StableRNG
    using TransformVariables: as, dimension

    # y_t = Σ_l φ_l y_{t-l} + u_t from the history, by a loop over time.
    function var_loop(φ, u, h)
        p = size(φ, 3)
        y = hcat(h, zero(u))
        for t in axes(u, 2)
            τ = t + p
            y[:, τ] = u[:, t] + sum(φ[:, :, l] * y[:, τ - l] for l in 1:p)
        end
        return y[:, (p + 1):end]
    end
end

@testitem "VAR matches a hand loop" setup = [VARLoop] begin
    rng = StableRNG(81)
    b = VAR(3, 2)
    θ = (φ = 0.3 .* randn(rng, 3, 3, 2), σ = [1.0, 0.5, 2.0])
    ε, h = randn(rng, 3, 40), randn(rng, 3, 2)
    y = simulate(b, θ, ε; history = h)
    @test y ≈ var_loop(θ.φ, θ.σ .* ε, h)
    @test innovations(b, θ, y; history = h) ≈ θ.σ .* ε
    ℓ = sum(logpdf.(Normal.(0, θ.σ), θ.σ .* ε))
    @test logpdf(b(θ; history = h), y) ≈ ℓ
    Σ = [1.0 0.3 0.0; 0.3 1.0 0.0; 0.0 0.0 1.0]
    d = b(θ; history = h, noise = θ -> MvNormal(Σ))
    @test logpdf(d, y) ≈ sum(logpdf(MvNormal(Σ), e) for e in eachcol(θ.σ .* ε))
    @test keys(parameter_space(b)) == (:φ, :σ)
    @test dimension(as(parameter_space(b))) == 3 * 3 * 2 + 3
    @test nhistory(b) == 2
    @test nnoise(b) == 3
end

@testitem "VAR over one series is an AR" setup = [VARLoop] begin
    rng = StableRNG(82)
    φ = [0.5, -0.2]
    ε = randn(rng, 30)
    θ = (φ = reshape(φ, 1, 1, 2), σ = [0.7])
    y = simulate(VAR(1, 2), θ, permutedims(ε))
    @test vec(y) ≈ simulate(AR(2), (; φ, σ = 0.7), ε)
end

@testitem "VAR without noise and with an input" setup = [VARLoop] begin
    rng = StableRNG(83)
    φ = 0.3 .* randn(rng, 2, 2, 1)
    u = randn(rng, 2, 20)
    quiet = VAR(2, 1; noise = false)
    @test keys(parameter_space(quiet)) == (:φ,)
    @test nnoise(quiet) == 0
    y = simulate(quiet, (; φ), nothing; input = u)
    @test y ≈ var_loop(φ, u, zeros(2, 1))
    @test innovations(quiet, (; φ), y; input = u) ≈ zero(u) atol = 1.0e-12
    θ = (; φ, σ = [1.0, 2.0])
    ε = randn(rng, 2, 20)
    @test simulate(VAR(2, 1), θ, ε; input = u) ≈
        var_loop(φ, u .+ θ.σ .* ε, zeros(2, 1))
end

@testitem "VAR draws, chains and errors" setup = [VARLoop] begin
    rng = StableRNG(84)
    θ = (φ = 0.3 .* randn(rng, 2, 2, 1), σ = [1.0, 2.0])
    d = VAR(2, 1)(θ; length = 25)
    @test size(d) == (2, 25)
    y = rand(StableRNG(1), d)
    @test size(y) == (2, 25)
    @test isfinite(logpdf(d, y))
    m = chain(VAR(2, 1), Differencing(1))
    z = rand(StableRNG(2), m(θ; length = 25))
    Δz = diff(hcat(zeros(2), z); dims = 2)
    @test innovations(m, θ, z) ≈ innovations(VAR(2, 1), θ, Δz)
    @test logpdf(m(θ), z) ≈ logpdf(d, Δz)
    @test_throws ArgumentError VAR(0, 1)
    @test_throws ArgumentError VAR(2, -1)
    @test_throws DimensionMismatch simulate(VAR(2, 1), θ, randn(3, 5))
    @test_throws DimensionMismatch simulate(VAR(2, 1), θ, randn(5))
    @test_throws DimensionMismatch simulate(
        VAR(2, 1), θ, randn(2, 5); history = zeros(3, 1)
    )
    @test_throws DimensionMismatch simulate(
        VAR(2, 1), (φ = zeros(2, 2, 2), σ = θ.σ), randn(2, 5)
    )
    @test_throws DimensionMismatch simulate(
        VAR(2, 1), (φ = θ.φ, σ = [1.0]), randn(2, 5)
    )
    @test_throws ArgumentError replicate(VAR(2, 1), 2)
end

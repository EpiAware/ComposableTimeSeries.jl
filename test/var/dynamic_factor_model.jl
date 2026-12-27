@testsnippet FactorModels begin
    using ComposableTimeSeries: DynamicFactorModel, VAR, AR, loadings, add,
        simulate, innovations, statespace, parameter_space
    using Distributions: MvNormal, logpdf
    using GeneralisedFilters: KalmanFilter
    using LinearAlgebra: I, Symmetric
    using StableRNGs: StableRNG
    using Test: @inferred
    using TransformVariables: as, dimension

    # The covariance of `vec(y)` from the linear map of all the draws, `k`
    # rows for the factors and `m` for the irregular terms, to it.
    function implied_cov(model, θ, k, m, T)
        n = (k + m) * T
        cols = map(1:n) do j
            e = zeros(n)
            e[j] = 1
            ε = (
                factors = reshape(e[1:(k * T)], k, T),
                irregular = reshape(e[(k * T + 1):end], m, T),
            )
            return vec(simulate(model, θ, ε))
        end
        L = reduce(hcat, cols)
        return Matrix(Symmetric(L * permutedims(L)))
    end
end

@testitem "VAR state space gives its likelihood" setup = [FactorModels] begin
    rng = StableRNG(101)
    θ = (φ = 0.3 .* randn(rng, 3, 3, 2), σ = [1.0, 0.5, 2.0])
    y = simulate(VAR(3, 2), θ, randn(rng, 3, 40))
    d = VAR(3, 2)(θ; filter = KalmanFilter(), cov = zeros(6, 6))
    @test logpdf(d, y) ≈ logpdf(VAR(3, 2)(θ), y)
    ss = statespace(VAR(3, 2), θ)
    @test ss.T[1:3, :] == hcat(θ.φ[:, :, 1], θ.φ[:, :, 2])
    @test ss.T[4:6, :] == hcat(Matrix(1.0I, 3, 3), zeros(3, 3))
    θ0 = (φ = zeros(3, 3, 0), σ = θ.σ)
    y0 = simulate(VAR(3, 0), θ0, randn(rng, 3, 10))
    d0 = VAR(3, 0)(θ0; filter = KalmanFilter(), cov = zeros(3, 3))
    @test logpdf(d0, y0) ≈ logpdf(VAR(3, 0)(θ0), y0)
end

@testitem "Dynamic factor model likelihood" setup = [FactorModels] begin
    rng = StableRNG(102)
    m, k, T = 4, 2, 6
    model = DynamicFactorModel(m, k)
    θ = (
        factors = (
            φ = 0.3 .* randn(rng, k, k, 1), σ = ones(k),
            Λ = randn(rng, m, k),
        ),
        irregular = (φ = zeros(m, m, 0), σ = [0.5, 1.0, 0.7, 0.3]),
    )
    ε = (factors = randn(rng, k, T), irregular = randn(rng, m, T))
    y = simulate(model, θ, ε)
    (; φ, σ) = θ.factors
    factors = simulate(VAR(k, 1), (; φ, σ), ε.factors)
    @test y ≈ θ.factors.Λ * factors .+ θ.irregular.σ .* ε.irregular
    Σ = implied_cov(model, θ, k, m, T)
    d = model(θ; filter = KalmanFilter(), cov = zeros(k + m, k + m))
    @test logpdf(d, y) ≈ logpdf(MvNormal(Σ), vec(y))
    @test size(rand(StableRNG(1), model(θ; length = 10))) == (m, 10)
    @test keys(parameter_space(model)) == (:factors, :irregular)
    @inferred parameter_space(model)
    @test dimension(as(parameter_space(model))) == k * k + k + m * k + m
    @test_throws ArgumentError logpdf(model(θ), y)
end

@testitem "loadings of a block over one series" setup = [FactorModels] begin
    l = loadings(AR(1), 1, 3)
    @inferred parameter_space(loadings(VAR(2, 1), 2, 4))
    θ = (φ = [0.5], σ = 1.0, Λ = reshape([1.0, 2.0, 3.0], 3, 1))
    @test simulate(l, θ, [1.0, 0.0]) == [1.0 0.5; 2.0 1.0; 3.0 1.5]
    ss = statespace(l, θ)
    @test ss.Z == reshape([1.0, 2.0, 3.0], 1, 3)
    @test_throws ArgumentError innovations(l, θ, ones(3, 2))
    @test_throws DimensionMismatch simulate(
        l, merge(θ, (; Λ = ones(2, 1))), [1.0, 0.0]
    )
    @test_throws DimensionMismatch loadings(AR(1), 0, 3)
    @test_throws DimensionMismatch loadings(VAR(2, 1), 3, 4)
end

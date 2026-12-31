@testsnippet StructuralLoops begin
    using ComposableTimeSeries: LocalTrend, DummySeasonal, TrigSeasonal, Cycle,
        WhiteNoise, RandomWalk, AR, LocalLevelModel, LocalLinearTrendModel,
        BasicStructuralModel, statespace, simulate, innovations,
        parameter_space, replicate, chain
    using Distributions: Normal, logpdf
    using StableRNGs: StableRNG
end

@testitem "LocalTrend matches a hand loop" setup = [
    Loops, StructuralLoops,
] begin
    rng = StableRNG(41)
    ε = randn(rng, 2, 40)
    for (block, θ) in (
            (LocalTrend(), (σ_level = 0.3, σ_slope = 0.1)),
            (
                LocalTrend(; damped = true),
                (σ_level = 0.3, σ_slope = 0.1, φ = 0.8),
            ),
        )
        φ = haskey(θ, :φ) ? θ.φ : 1.0
        μ, β = 0.0, 0.0
        hand = map(axes(ε, 2)) do t
            μ, β = μ + β + θ.σ_level * ε[1, t], φ * β + θ.σ_slope * ε[2, t]
            μ
        end
        y = simulate(block, θ, ε)
        @test y ≈ hand
        ss = statespace(block, θ)
        @test y ≈ statespace_loop(ss, sqrt.(ss.Q) * ε)
        @test_throws ArgumentError innovations(block, θ, y)
        @test_throws ArgumentError simulate(block, θ, ε; input = y)
        @test_throws ArgumentError replicate(block, 2)
        @test_throws ArgumentError replicate(chain(block), 2)
    end
end

@testitem "Seasonal and cycle blocks match their state-space forms" setup = [
    Loops, StructuralLoops,
] begin
    rng = StableRNG(42)
    ε = randn(rng, 40)
    θ = (; σ = 0.4)
    y = simulate(DummySeasonal(4), θ, ε)
    @test all(t -> isapprox(sum(y[(t - 3):t]), θ.σ * ε[t]), 4:40)
    @test y ≈ statespace_loop(statespace(DummySeasonal(4), θ), θ.σ .* ε')
    @test innovations(DummySeasonal(4), θ, y) ≈ θ.σ .* ε
    @test logpdf(DummySeasonal(4)(θ; noise = θ -> Normal(0, θ.σ)), y) ≈
        sum(logpdf.(Normal(0, θ.σ), θ.σ .* ε))
    for (block, θb, n) in (
            (TrigSeasonal(12), (; σ = 0.2), 11),
            (TrigSeasonal(5), (; σ = 0.2), 4),
            (Cycle(), (ρ = 0.9, λ = 0.6, σ = 0.3), 2),
        )
        e = randn(rng, n, 40)
        ss = statespace(block, θb)
        @test simulate(block, θb, e) ≈ statespace_loop(ss, sqrt.(ss.Q) * e)
    end
    trig = statespace(TrigSeasonal(4), (; σ = 1.0))
    @test round.(trig.T; digits = 12) .+ 0.0 ==
        [0.0 1.0 0.0; -1.0 0.0 0.0; 0.0 0.0 -1.0]
    @test simulate(WhiteNoise(), θ, ε) ≈ θ.σ .* ε
end

@testitem "A seasonal takes chosen harmonics and a scale for each" setup = [
    Loops, StructuralLoops,
] begin
    rng = StableRNG(45)
    whole, two = TrigSeasonal(12), TrigSeasonal(12; harmonics = 1:2)
    ε = randn(rng, 11, 40)
    @test simulate(whole, (; σ = fill(0.3, 6)), ε) ≈
        simulate(whole, (; σ = 0.3), ε)
    # Without noise the harmonics left out stay at zero.
    @test simulate(whole, (; σ = [0.3, 0.2, 0, 0, 0, 0]), ε) ≈
        simulate(two, (; σ = [0.3, 0.2]), ε[1:4, :])

    # The harmonic at half the period has one state.
    mixed, σ = TrigSeasonal(4; harmonics = [2, 1]), [0.1, 0.4]
    ss = statespace(mixed, (; σ))
    @test sqrt.(ss.Q) ≈ [0.1 0 0; 0 0.4 0; 0 0 0.4]
    e = randn(rng, 3, 40)
    @test simulate(mixed, (; σ), e) ≈ statespace_loop(ss, sqrt.(ss.Q) * e)
    @test (@inferred simulate(mixed, (; σ), e)) isa Vector{Float64}

    # A period that is not whole.
    @test simulate(
        TrigSeasonal(7.5; harmonics = [2]), (; σ = 0.0), zeros(2, 30);
        history = [1.0; 0.0;;]
    ) ≈ cos.(2 * 2π .* (1:30) ./ 7.5)

    @test_throws "`TrigSeasonal(365.25; harmonics = 1:3)`" TrigSeasonal(365.25)
    @test_throws "whole numbers from 1 to 6" TrigSeasonal(12; harmonics = 6:7)
    @test_throws "given twice" TrigSeasonal(12; harmonics = [1, 1])
    @test_throws "at least one harmonic" TrigSeasonal(12; harmonics = Int[])
    @test_throws DimensionMismatch simulate(two, (; σ = [0.1]), ε[1:4, :])
end

@testitem "Structural models match their state-space forms" setup = [
    Loops, StructuralLoops,
] begin
    rng = StableRNG(43)
    T = 60
    m = BasicStructuralModel(4)
    θ = (
        trend = (σ_level = 0.2, σ_slope = 0.1), season = (; σ = 0.3),
        irregular = (; σ = 0.5),
    )
    ε = (
        trend = randn(rng, 2, T), season = randn(rng, T),
        irregular = randn(rng, T),
    )
    y = simulate(m, θ, ε)
    ss = statespace(m, θ)
    η = vcat(ε.trend, ε.season', ε.irregular')
    @test y ≈ statespace_loop(ss, sqrt.(ss.Q) * η)
    @test size(ss.T) == (6, 6)
    @test keys(parameter_space(LocalTrend(; damped = true))) ==
        (:σ_level, :σ_slope, :φ)
    @test keys(parameter_space(LocalLinearTrendModel(; damped = true))) ==
        (:trend, :irregular)
    @test_throws ArgumentError innovations(m, θ, y)
    @test (@inferred simulate(m, θ, ε)) isa Vector{Float64}
    trig = BasicStructuralModel(4; seasonal = TrigSeasonal(4))
    εt = merge(ε, (; season = randn(rng, 3, T)))
    @test length(simulate(trig, θ, εt)) == T
end

@testitem "State-space forms match StateSpaceModels.jl" setup = [
    Loops, StructuralLoops,
] begin
    import StateSpaceModels as SSM
    y = randn(StableRNG(44), 30)
    function system(model, values)
        model.hyperparameters.constrained_values .= values
        SSM.fill_model_system!(model)
        return model.system
    end
    σl, σs, σω, σε = 0.2, 0.1, 0.3, 0.5
    ll = system(SSM.LocalLevel(y), [σε^2, σl^2])
    ours = statespace(RandomWalk(), (; σ = σl))
    @test (ours.T, ours.R, ours.Q, ours.Z) == (ll.T, ll.R, ll.Q, ll.Z)
    @test statespace(WhiteNoise(), (; σ = σε)).Q == fill(ll.H, 1, 1)
    lt = system(SSM.LocalLinearTrend(y), [σε^2, σl^2, σs^2])
    ours = statespace(LocalTrend(), (σ_level = σl, σ_slope = σs))
    @test (ours.T, ours.R, ours.Q, ours.Z) == (lt.T, lt.R, lt.Q, lt.Z)
    bs = system(SSM.BasicStructural(y, 4), [σε^2, σl^2, σs^2, σω^2])
    m = BasicStructuralModel(4)
    θ = (
        trend = (σ_level = σl, σ_slope = σs), season = (; σ = σω),
        irregular = (; σ = σε),
    )
    ours = statespace(m, θ)
    latent = 1:5
    @test ours.T[latent, latent] == bs.T
    @test ours.R[latent, 1:3] == bs.R
    @test ours.Q[1:3, 1:3] == bs.Q
    @test ours.Z[latent] == bs.Z
    @test ours.Q[4, 4] == bs.H
end

@testitem "Local level moments match their theory" setup = [
    Loops, StructuralLoops,
] begin
    rng = StableRNG(45)
    T = 40_000
    θ = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    ε = (level = randn(rng, T), irregular = randn(rng, T))
    Δy = diff(simulate(LocalLevelModel(), θ, ε))
    n = length(Δy)
    v = sum(abs2, Δy) / n
    c = sum(Δy[2:end] .* Δy[1:(end - 1)]) / n
    @test v ≈ 0.3^2 + 2 * 0.5^2 rtol = 0.05
    @test c ≈ -0.5^2 rtol = 0.1
end

@testitem "State-space blocks throw clear errors" setup = [
    Loops, StructuralLoops,
] begin
    using ComposableTimeSeries: MA, ARIMA, Differencing, add, chain
    θ = (σ_level = 0.3, σ_slope = 0.1)
    b = LocalTrend()
    for (block, θb) in (
            (MA(1), (θ = [0.3], σ = 1.0)),
            (ARIMA(1, 1, 0), (φ = [0.3], θ = Float64[], σ = 1.0)),
            (chain(AR(1), Differencing(1)), (φ = [0.3], σ = 1.0)),
            (Differencing(1), (;)),
            (AR(1; noise = false), (; φ = [0.3])),
            (AR(0), (φ = Float64[], σ = 1.0)),
            (
                add(trend = b, noise = MA(1)),
                (trend = θ, noise = (θ = [0.3], σ = 1.0)),
            ),
        )
        @test_throws ArgumentError statespace(block, θb)
    end
    @test_throws "MA has no state-space form" statespace(
        add(trend = b, noise = MA(1)),
        (trend = θ, noise = (θ = [0.3], σ = 1.0))
    )
    @test_throws "AR without noise" statespace(
        AR(1; noise = false), (; φ = [0.3])
    )
    @test_throws "rows, one per state, for the draws" simulate(
        b, θ, zeros(3, 4)
    )
    level = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    for (model, θm) in ((b, θ), (LocalLevelModel(), level))
        @test_throws ArgumentError logpdf(model(θm), randn(5))
        @test_throws "KalmanFilter" logpdf(model(θm), randn(5))
    end
    @test_throws DimensionMismatch simulate(b, θ, [1.0, 0.0])
    @test_throws DimensionMismatch simulate(b, θ, zeros(3, 4))
    @test_throws DimensionMismatch simulate(
        b, θ, zeros(2, 4); history = zeros(5, 1)
    )
end

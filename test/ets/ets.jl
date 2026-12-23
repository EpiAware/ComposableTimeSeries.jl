@testsnippet ETSLoops begin
    using ComposableTimeSeries: ETS, statespace, simulate, innovations,
        parameter_space, replicate, chain, Differencing
    using Distributions: Normal, logpdf
    using StableRNGs: StableRNG

    # The error-correction form from zero starting states.
    function ets_loop(θ, e, m)
        α, σ = θ.α, θ.σ
        β = get(θ, :β, 0.0)
        φ = get(θ, :φ, 1.0)
        γ = get(θ, :γ, 0.0)
        ℓ, b, s = 0.0, 0.0, zeros(max(m, 1))
        return map(e) do et
            season = m > 0 ? s[m] : 0.0
            y = ℓ + φ * b + season + et
            ℓ, b = ℓ + φ * b + α * et, φ * b + β * et
            m > 0 && (s = vcat(season + γ * et, s[1:(m - 1)]))
            y
        end
    end

    # The state-space recursion from zero starting states.
    function statespace_loop(ss, η)
        α = zeros(size(ss.T, 1))
        return map(η) do ηt
            α = ss.T * α + ss.R[:, 1] * ηt
            ss.Z' * α
        end
    end

    const ETS_CASES = (
        (ETS(:A, :N, :N), (α = 0.3, σ = 0.5), 0),
        (ETS(:A, :A, :N), (α = 0.3, β = 0.1, σ = 0.5), 0),
        (ETS(:A, :Ad, :N), (α = 0.3, β = 0.1, φ = 0.9, σ = 0.5), 0),
        (ETS(:A, :N, :A; period = 4), (α = 0.3, γ = 0.2, σ = 0.5), 4),
        (
            ETS(:A, :A, :A; period = 4),
            (α = 0.3, β = 0.1, γ = 0.2, σ = 0.5), 4,
        ),
        (
            ETS(:A, :Ad, :A; period = 4),
            (α = 0.3, β = 0.1, φ = 0.9, γ = 0.2, σ = 0.5), 4,
        ),
    )
end

@testitem "ETS matches the error-correction form" setup = [ETSLoops] begin
    ε = randn(StableRNG(51), 30)
    for (block, θ, m) in ETS_CASES
        @test keys(parameter_space(block)) == keys(θ)
        y = simulate(block, θ, ε)
        @test y ≈ ets_loop(θ, θ.σ .* ε, m)
        @test statespace_loop(statespace(block, θ), θ.σ .* ε) ≈ y
        @test innovations(block, θ, y) ≈ θ.σ .* ε
        @test logpdf(block(θ), y) ≈ sum(logpdf.(Normal(0, θ.σ), θ.σ .* ε))
        @test (@inferred logpdf(block(θ), y)) isa Float64
        k = 1 + haskey(θ, :β) + (m > 0)
        h = randn(StableRNG(52), k, max(m, 1))
        y = simulate(block, θ, ε; history = h)
        @test innovations(block, θ, y; history = h) ≈ θ.σ .* ε
    end
end

@testitem "ETS costs the same at any period" setup = [ETSLoops] begin
    θ = (α = 0.3, β = 0.1, γ = 0.2, σ = 0.5)
    y = randn(StableRNG(55), 200)
    function memory(period)
        d = ETS(:A, :A, :A; period)(θ)
        logpdf(d, y)
        return @allocated logpdf(d, y)
    end
    # The history has a column for each step of a season, held a few times.
    @test memory(100) < 1.5 * memory(4)
    e = randn(StableRNG(56), 200)
    @test simulate(ETS(:A, :A, :A; period = 52), θ, e) ≈
        ets_loop(θ, θ.σ .* e, 52)
end

@testitem "ETS composes with chain" setup = [ETSLoops] begin
    ε = randn(StableRNG(53), 20)
    θ = (α = 0.3, β = 0.1, σ = 0.5)
    m = chain(ETS(:A, :A, :N), Differencing(1))
    y = simulate(m, θ, ε)
    @test diff(vcat(0.0, y)) ≈ simulate(ETS(:A, :A, :N), θ, ε)
    @test logpdf(m(θ), y) ≈ sum(logpdf.(Normal(0, θ.σ), θ.σ .* ε))
end

@testitem "ETS state-space forms match StateSpaceModels.jl" setup = [
    ETSLoops,
] begin
    import StateSpaceModels as SSM
    y = randn(StableRNG(54), 30)
    names = Dict(
        :α => "smoothing_level", :β => "smoothing_trend",
        :φ => "damping_trend", :γ => "smoothing_seasonal",
    )
    for (block, θ, m) in ETS_CASES
        model = SSM.ExponentialSmoothing(
            y; trend = haskey(θ, :β), damped_trend = haskey(θ, :φ),
            seasonal = m
        )
        hp = model.hyperparameters
        hp.constrained_values .= 0
        hp.constrained_values[hp.names .== "sigma2"] .= θ.σ^2
        for (k, v) in pairs(θ)
            k === :σ && continue
            hp.constrained_values[hp.names .== names[k]] .= v
        end
        SSM.fill_model_system!(model)
        theirs = model.system
        ours = statespace(block, θ)
        @test ours.T ≈ theirs.T
        @test ours.R ≈ theirs.R
        @test ours.Q ≈ theirs.Q
        @test ours.Z ≈ theirs.Z
    end
end

@testitem "ETS rejects unsupported forms" setup = [ETSLoops] begin
    @test_throws ArgumentError ETS(:M, :N, :N)
    @test_throws ArgumentError ETS(:A, :M, :N)
    @test_throws ArgumentError ETS(:A, :N, :M; period = 4)
    @test_throws ArgumentError ETS(:A, :N, :A)
    @test_throws ArgumentError ETS(:A, :N, :A; period = 1)
    @test_throws ArgumentError ETS(:A, :N, :N; period = 4)
    θ = (α = 0.3, σ = 0.5)
    b = ETS(:A, :N, :N)
    @test_throws ArgumentError replicate(b, 2)
    @test_throws ArgumentError simulate(b, θ, [1.0]; input = [1.0])
    @test_throws ArgumentError innovations(b, θ, [1.0]; input = [1.0])
    @test_throws ArgumentError simulate(b, θ, nothing)
    @test_throws ArgumentError simulate(b, θ, ones(1, 3))
    @test_throws ArgumentError innovations(b, θ, ones(1, 3))
    @test_throws DimensionMismatch simulate(
        b, θ, ones(3); history = zeros(2, 1)
    )
    @test_throws DimensionMismatch innovations(
        b, θ, ones(3); history = zeros(1)
    )
    err = try
        simulate(b, θ, ones(3); history = zeros(2, 1))
    catch e
        e
    end
    @test occursin(
        "a matrix with 1 row, one per component", sprint(showerror, err)
    )
end

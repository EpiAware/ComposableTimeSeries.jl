@testitem "Bound models follow the DistributionsInference fit protocol" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, Cycle, add, WhiteNoise
    using DistributionsInference: DistributionsInference as DI,
        parameter_rows, reconstruct_rows, distribution_to_logdensity
    using Distributions: Normal, Exponential, Beta, logpdf
    using GeneralisedFilters: KalmanFilter
    using LogDensityProblems: LogDensityProblems
    using StableRNGs: StableRNG

    θ = (θ = [0.3], σ = 1.0, φ = [0.5])
    priors = (σ = Exponential(1), φ = Normal(0, 0.5))
    m = ARIMA(1, 1, 1)
    d = m(θ; length = 40, priors)
    rows = parameter_rows(d)
    @test [r.name for r in rows] == [Symbol("θ[1]"), :σ, Symbol("φ[1]")]
    @test [r.value for r in rows] == [0.3, 1.0, 0.5]
    @test [r.support for r in rows] ==
        [(-Inf, Inf), (0.0, Inf), (-Inf, Inf)]
    @test rows[1].prior === nothing
    @test rows[2].prior == Exponential(1)

    # The estimated rows are replaced in row order; the rest stay fixed.
    d2 = reconstruct_rows(d, [1.2, 0.4])
    @test d2.θ == (θ = [0.3], σ = 1.2, φ = [0.4])
    y = rand(StableRNG(1), d)
    prob = distribution_to_logdensity(d, [y])
    @test LogDensityProblems.dimension(prob) == 2
    @test LogDensityProblems.logdensity(prob, [1.2, 0.4]) ≈
        logpdf(Exponential(1), 1.2) + logpdf(Normal(0, 0.5), 0.4) +
        logpdf(m((θ = [0.3], σ = 1.2, φ = [0.4])), y)

    # Array parameters take one prior each, or one for all elements.
    priors = (; φ = [Normal(), Beta()])
    a = AR(2)((φ = [0.5, -0.2], σ = 1.0); priors)
    @test [r.prior for r in parameter_rows(a)] == [Normal(), Beta(), nothing]
    @test reconstruct_rows(a, [0.1, 0.2]).θ.φ == [0.1, 0.2]
    b = AR(2)((φ = [0.5, -0.2], σ = 1.0); priors = (; φ = Normal()))
    @test count(r -> r.prior == Normal(), parameter_rows(b)) == 2

    # Nested blocks have dotted names, and supports follow the transforms.
    s = add(cycle = Cycle(), noise = WhiteNoise())
    θs = (cycle = (ρ = 0.9, λ = 0.5, σ = 0.3), noise = (; σ = 0.2))
    ds = s(θs; priors = (; cycle = (; ρ = Beta(2, 2))))
    rs = parameter_rows(ds)
    @test first(rs).name == Symbol("cycle.ρ")
    @test [r.support for r in rs] ==
        [(0.0, 1.0), (0.0, Float64(π)), (0.0, Inf), (0.0, Inf)]
    @test count(r -> r.prior !== nothing, rs) == 1
    @test reconstruct_rows(ds, [0.7]).θ ==
        merge(θs, (; cycle = merge(θs.cycle, (; ρ = 0.7))))
    @test_throws ArgumentError parameter_rows(
        AR(2)((φ = [0.5, -0.2], σ = 1.0); priors = (; φ = [Normal()]))
    )

    # The rebuilt model owns copies of the template's arrays.
    θa = (φ = [0.5, -0.2], σ = 1.0)
    priors = (; σ = Exponential(1))
    h = [0.1, 0.2]
    rh = reconstruct_rows(AR(2)(θa; history = h, priors), [0.8])
    @test rh.history == h
    @test rh.history !== h
    cov = [2.0 0.0; 0.0 2.0]
    filtered = AR(2)(θa; filter = KalmanFilter(), cov, priors)
    rc = reconstruct_rows(filtered, [0.8])
    @test rc.cov == cov
    @test rc.cov !== cov
end

@testitem "Priors that would be ignored are errors" begin
    using ComposableTimeSeries: AR, MA, RandomWalk, add, observe
    using DistributionsInference: parameter_rows, reconstruct_rows
    using Distributions: Exponential, Normal, Uniform, truncated

    θ = (φ = [0.5, 0.1], σ = 1.0)
    @test_throws ArgumentError AR(2)(θ; priors = (; phi = Normal()))
    counts = observe(AR(2), (μ, θ) -> Normal(μ, 1))
    @test_throws ArgumentError counts(θ; priors = (; phi = Normal()))
    s = add(level = RandomWalk(), cycle = AR(2))
    θs = (level = (; σ = 1.0), cycle = θ)
    @test_throws ArgumentError s(θs; priors = (; level = (; s = Normal())))
    @test_throws ArgumentError s(θs; priors = (; level = Exponential(1)))
    @test_throws ArgumentError AR(2)(θ; priors = (; σ = (; σ = Normal())))

    # Coefficients kept in the stationary region take no prior, and their
    # support is the range each can take there.
    ar = AR(2; stationary = true)
    @test_throws ArgumentError parameter_rows(ar(θ; priors = (; φ = Normal())))
    rows = parameter_rows(ar(θ; priors = (; σ = Exponential(1))))
    @test [r.support for r in rows] == [(-2.0, 2.0), (-1.0, 1.0), (0.0, Inf)]
    # One coefficient takes a prior that stays inside its region.
    for (block, key) in (
            (AR(1; stationary = true), :φ), (MA(1; invertible = true), :θ),
        )
        θ1 = NamedTuple{(key, :σ)}(([0.5], 1.0))
        for prior in (Uniform(-1, 1), truncated(Normal(0, 0.5), -1, 1))
            for p in (prior, [prior])
                d = block(θ1; priors = NamedTuple{(key,)}((p,)))
                row = first(parameter_rows(d))
                @test row.prior == prior
                @test row.support == (-1.0, 1.0)
                @test reconstruct_rows(d, [0.3]).θ[key] == [0.3]
            end
        end
        wide = block(θ1; priors = NamedTuple{(key,)}((Normal(),)))
        @test_throws ArgumentError parameter_rows(wide)
    end
    ma = MA(3; invertible = true)
    rows = parameter_rows(ma((θ = [0.1, 0.1, 0.1], σ = 1.0)))
    @test [r.support for r in rows[1:3]] ==
        [(-3.0, 3.0), (-3.0, 3.0), (-1.0, 1.0)]
end

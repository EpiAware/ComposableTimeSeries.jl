@testitem "Bound models follow the InferenceAdapters fit protocol" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, Cycle, add, WhiteNoise
    using InferenceAdapters: InferenceAdapters as DI,
        parameter_rows, reconstruct_rows, to_logdensity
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
    prob = to_logdensity(d, [y])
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
    using InferenceAdapters: parameter_rows, reconstruct_rows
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

    # Coefficients held fixed in the stationary region have the range that
    # each can take there as their support.
    ar = AR(2; stationary = true)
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

@testitem "Priors on stationary and invertible coefficients" begin
    using ComposableTimeSeries: AR, ARIMA, ARIMAX, MA, SARIMA, parameter_space,
        simulate
    using InferenceAdapters: from_inference, parameter_rows,
        reconstruct_rows, to_logdensity, to_wren
    using Distributions: Beta, Exponential, Normal, Uniform, logpdf, truncated
    using ForwardDiff: ForwardDiff
    using ADTypes: AutoForwardDiff
    using LinearAlgebra: eigvals
    using LogDensityProblems: LogDensityProblems
    using StableRNGs: StableRNG
    using Statistics: mean
    using TransformVariables: as, dimension, transform
    using Wren: Wren

    rng = StableRNG(1001)
    prior = truncated(Normal(0, 0.5), -1, 1)
    blocks = (
        (p -> AR(p; stationary = true), :φ, 1),
        (p -> MA(p; invertible = true), :θ, -1),
    )
    for (build, key, sign) in blocks, p in (1, 2, 4)
        block = build(p)
        at(c) = NamedTuple{(key, :σ)}((c, 1.0))
        d = block(at(zeros(p)); priors = NamedTuple{(key,)}((prior,)))
        rows = parameter_rows(d)
        @test all(r -> r.support == (-1.0, 1.0) && r.prior == prior, rows[1:p])
        for _ in 1:5
            # Values near the edge of the region, where most mistakes show.
            r = 2 .* rand(rng, Beta(0.3, 0.3), p) .- 1
            c = reconstruct_rows(d, r).θ[key]
            # The same map as the transformation, which takes atanh values.
            t = as(parameter_space(block))
            @test c ≈ first(transform(t, vcat(sign .* atanh.(r), 0.0)))
            @test c[end] ≈ r[end]
            C = [
                i == 1 ? sign * c[j] : Float64(i == j + 1)
                    for i in 1:p, j in 1:p
            ]
            @test maximum(abs, eigvals(C)) < 1
            # The rows give the partial autocorrelations back.
            again = block(at(c); priors = NamedTuple{(key,)}((prior,)))
            @test [row.value for row in parameter_rows(again)[1:p]] ≈ r
        end
    end

    # The named models pass the choice on to each of their blocks.
    named = (
        ARIMA(2, 1, 1; stationary = true, invertible = true),
        SARIMA((1, 0, 1), (1, 1, 1), 4; stationary = true, invertible = true),
        ARIMAX(2, 0, 1, 1; stationary = true, invertible = true),
    )
    for m in named
        constrained = filter(!in((:σ, :β)), keys(parameter_space(m)))
        x = 3 .* randn(rng, dimension(as(parameter_space(m))))
        values = transform(as(parameter_space(m)), x)
        d = m(values; priors = map(_ -> prior, values[constrained]))
        rows = filter(r -> r.prior !== nothing, parameter_rows(d))
        @test length(rows) == sum(length, values[constrained])
        @test all(r -> r.support == (-1.0, 1.0), rows)
        θ = reconstruct_rows(d, [r.value for r in rows]).θ
        @test all(k -> θ[k] ≈ values[k], constrained)
    end

    ar, θ = AR(2; stationary = true), (φ = [0.6, 0.3], σ = 0.5)
    names = [r.name for r in parameter_rows(ar(θ; priors = (; φ = prior)))]
    @test names == [Symbol("φ.partial[1]"), Symbol("φ.partial[2]"), :σ]
    @test_throws ArgumentError parameter_rows(ar(θ; priors = (; φ = Normal())))
    @test_throws ArgumentError parameter_rows(
        ar((φ = [1.5, 0.3], σ = 1.0); priors = (; φ = prior))
    )

    y = simulate(ar, θ, randn(rng, 300))
    priors = (φ = [Uniform(-1, 1), prior], σ = Exponential(1))
    d = ar((φ = [0.0, 0.0], σ = 1.0); priors)
    prob = to_logdensity(d, [y])
    r = [0.5, 0.2]
    φ = [r[1] * (1 - r[2]), r[2]]
    @test LogDensityProblems.logdensity(prob, [r; 0.7]) ≈
        logpdf(Uniform(-1, 1), r[1]) + logpdf(prior, r[2]) +
        logpdf(Exponential(1), 0.7) + logpdf(ar((; φ, σ = 0.7)), y)
    @test (@inferred reconstruct_rows(d, [r; 0.7])).θ.φ ≈ φ

    chain = Wren.nuts(
        rng, to_wren(d, [y]), 300, 1;
        adtype = AutoForwardDiff(), progress = false
    )
    fitted = from_inference(d, chain, mean).θ
    @test fitted.φ ≈ θ.φ atol = 0.2
    @test fitted.σ ≈ θ.σ atol = 0.1
end

@testitem "Every parameter has a default prior" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: Cycle, HSGP, INGARCH, StateSpaceGP, VAR,
        observe, replicate
    using InferenceAdapters: default_prior, parameter_rows
    using Distributions: Distribution, Poisson, insupport
    using KernelFunctions: Matern32Kernel
    using TemporalGPs: TemporalGPs

    gp = replicate(HSGP(Matern32Kernel(); m = 3, n = 5), 2)
    for (model, θ) in (
            (ARIMA(2, 1, 1), (θ = [0.3], σ = 1.0, φ = [0.5, 0.2])),
            (
                ARIMA(2, 1, 1; stationary = true, invertible = true),
                (θ = [0.3], σ = 1.0, φ = [0.5, 0.2]),
            ),
            (ETS(:A, :A, :N), (α = 0.4, β = 0.1, σ = 1.0)),
            (
                LocalLevelModel(),
                (level = (; σ = 0.3), irregular = (; σ = 0.6)),
            ),
            (Cycle(), (ρ = 0.9, λ = 1.0, σ = 0.5)),
            (VAR(2, 1), (φ = fill(0.2, 2, 2, 1), σ = [1.0, 2.0])),
            (
                observe(INGARCH(1, 1), (λ, θ) -> Poisson(λ)),
                (ω = 2.0, α = [0.4], β = [0.3]),
            ),
            (gp, (ℓ = [8.0, 3.0], σ = 1.0, β = zeros(2, 3))),
            (StateSpaceGP(Matern32Kernel()), (σ = 1.0, ℓ = 5.0)),
        )
        for row in parameter_rows(model(θ))
            prior = default_prior(row)
            @test prior isa Distribution
            @test insupport(prior, row.value)
        end
    end
end

@testitem "The user's own prior on the weights of an HSGP is theirs to see" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: HSGP, simulate
    using Distributions: Exponential, Normal, logpdf
    using InferenceAdapters: logdensity, parameter_rows, priors, to_logdensity,
        uncertain
    using KernelFunctions: Matern32Kernel

    gp = HSGP(Matern32Kernel(); m = 3, n = 10)
    θ = (; ℓ = 2.0, σ = 1.0, β = zeros(3))
    y = sin.(1:10)
    loglik(d, y) =
        sum(logpdf.(Normal.(simulate(d.model, d.θ, nothing), 1), y))
    given = gp(θ; priors = (; σ = Exponential(1), β = Normal(0, 3)))
    names = [Symbol("β[$i]") for i in 1:3]
    listed(d) = sprint(show, MIME("text/plain"), priors(d))
    @test occursin("β[2] ~ Normal(0.0, 3.0)", listed(given))
    @test !occursin("default", listed(given))
    # A value without a prior is known.
    @test !haskey(first(parameter_rows(given)), :default)

    x, β = [0.8, 0.3, -0.2, 0.4], [0.3, -0.2, 0.4]
    score(sd) = loglik(gp((; ℓ = 2.0, σ = 0.8, β)), y) +
        logpdf(Exponential(1), 0.8) + sum(logpdf.(Normal(0, sd), β))
    @test logdensity(to_logdensity(given, y; loglik), x) ≈ score(3)
    changed = uncertain(given, (names .=> Normal(0, 0.5))...)
    @test logdensity(to_logdensity(changed, y; loglik), x) ≈ score(0.5)
    # Whoever chose it, a fit cannot leave the prior of the weights out.
    for d in (given, changed)
        @test_throws ["part of the model", "β[1]"] to_logdensity(
            d, y; loglik, priors = false
        )
    end
    held = uncertain(given, (names .=> β)...)
    @test logdensity(to_logdensity(held, y; loglik, priors = false), [0.8]) ≈
        loglik(gp((; ℓ = 2.0, σ = 0.8, β)), y)
end

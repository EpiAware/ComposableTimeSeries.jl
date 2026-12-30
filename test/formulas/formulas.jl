@testsnippet Formulas begin
    using ComposableFormulas: predictor
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, DummySeasonal, HSGP, IntegratedRandomWalk,
        LocalTrend, MA, RandomWalk, WhiteNoise, add, chain, simulate
    using Distributions: Normal, Uniform, logpdf, median
    using InferenceAdapters: priors, uncertain
    using KernelFunctions: Matern32Kernel
    using StatsModels: @formula, coefnames

    centred(x) = x .- sum(x) / length(x)
    weeks = [(; week) for week in 1:6]
    ages = [(; week, age) for week in 1:6 for age in (:child, :adult)]
    z = [0.5, -1.2, 0.3, 0.9, -0.4, 1.1]
    many = [z'; reverse(z)']
end

@testitem "A model is a term of a formula" setup = [Formulas] begin
    trend = RandomWalk()
    R = predictor(@formula(log(R) ~ 1 + trend(week)), weeks)
    θ = (intercept = 0.2, trend = (; σ = 0.7, z))
    @test (@inferred R(θ)) ≈ exp.(0.2 .+ centred(cumsum(0.7 .* z)))
    @test coefnames(R).trend == (; week = 1:6)

    # The parameters are those of the model, without the ones with no values.
    trend = ARIMA(1, 1, 0)
    y = zeros(7)
    for t in 1:6
        y[t + 1] = 0.5 * y[t] + 0.7 * z[t]
    end
    f = @formula(mu ~ 0 + trend(week))
    @test predictor(f, weeks)((; trend = (; σ = 0.7, φ = [0.5], z))) ≈
        centred(cumsum(y[2:7]))

    # Partial autocorrelations r give φ₁ = r₁(1 - r₂) and φ₂ = r₂.
    trend = AR(2; stationary = true)
    R = predictor(@formula(mu ~ 0 + trend(week)), weeks)
    @test R((; trend = (; φ = [0.6, -0.3], σ = 0.7, z))) ≈
        centred(simulate(AR(2), (φ = [0.78, -0.3], σ = 0.7), z))
    @test priors(R).trend.φ == Uniform(-1, 1)

    trend = HSGP(Matern32Kernel(); m = 4, n = 6)
    θ = (ℓ = 2.0, σ = 1.3, β = z[1:4])
    @test predictor(@formula(mu ~ 0 + trend(week)), weeks)((; trend = θ)) ≈
        centred(simulate(trend, θ, nothing))

    f = @formula(mu ~ 0 + trend(week))
    @test median(priors(predictor(f, weeks)).trend.ℓ) ≈ 5

    trend = LocalTrend()
    θ = (σ_level = 0.4, σ_slope = 0.2)
    @test predictor(@formula(mu ~ 0 + trend(week)), weeks)(
        (; trend = (; θ..., z = many))
    ) ≈ centred(simulate(trend, θ, many))
end

@testitem "A spline in a formula has a draw for each coefficient" setup =
    [Formulas] begin
    using ComposableTimeSeries: Spline
    trend = chain(RandomWalk(), Spline(6; every = 3))
    ε = z[1:5]
    path = centred(simulate(trend, (; σ = 0.7), ε))
    R = predictor(@formula(mu ~ 0 + trend(week)), weeks)
    @test R((; trend = (; σ = 0.7, z = ε))) ≈ path
    each = predictor(
        @formula(mu ~ 0 + (trend(week) | age)), ages; by = (:age, :week)
    )
    paths = each((; trend_age = (; σ = 0.7, z = many[:, 1:5])))
    @test paths[1, :] ≈ path
end

@testitem "Each group has a series of its own" setup = [Formulas] begin
    models = (
        (RandomWalk(), (; σ = 0.4)), (ARIMA(1, 1, 0), (φ = [0.7], σ = 0.4)),
        (ETS(:A, :A, :N), (α = 0.5, β = 0.1, σ = 0.4)),
        (IntegratedRandomWalk(2), (; σ = 0.4)),
    )
    for (trend, θ) in models
        all = predictor(
            @formula(mu ~ 0 + (trend(week) | age)), ages; by = (:age, :week)
        )
        one(z) = simulate(
            trend, θ, trend isa IntegratedRandomWalk ? z' : z
        )
        paths = all((; trend_age = (; θ..., z = many)))
        @test paths[1, :] ≈ centred(one(z))
        @test paths[2, :] ≈ centred(one(reverse(z)))
    end
    # One group still has a row of its own.
    trend = RandomWalk()
    f = @formula(mu ~ 0 + (trend(week) | age))
    children = predictor(f, ages[1:2:end])
    @test children((; trend_age = (σ = 1.0, z = many[1:1, :]))) ≈
        centred(cumsum(z))
    trend = HSGP(Matern32Kernel(); m = 4, n = 6)
    β = [cos(i * j) for i in 1:2, j in 1:4]
    paths = predictor(
        @formula(mu ~ 0 + (trend(week) | age)), ages; by = (:age, :week)
    )((; trend_age = (; ℓ = 2.0, σ = 1.0, β)))
    @test paths[2, :] ≈
        centred(simulate(trend, (; ℓ = 2.0, σ = 1.0, β = β[2, :]), nothing))
end

@testitem "Each group can have parameters of its own" setup =
    [Formulas] begin
    apart(trend, names) = predictor(
        @formula(mu ~ 0 + (trend(week) | age)), ages; by = (:age, :week),
        separate = (; trend_age = names)
    )
    σ = [0.4, 1.5]
    trend = RandomWalk()
    paths = apart(trend, :σ)
    walks = (@inferred paths((; trend_age = (; σ, z = many))))
    @test walks[1, :] ≈ centred(cumsum(0.4 .* z))
    @test walks[2, :] ≈ centred(cumsum(1.5 .* reverse(z)))

    # Coefficients have a row for each group, here partial autocorrelations.
    trend = AR(2; stationary = true)
    r = [0.6 -0.3; 0.2 0.1]
    @test apart(trend, (:σ, :φ))((; trend_age = (; σ, φ = r, z = many)))[
        1, :,
    ] ≈ centred(simulate(AR(2), (φ = [0.78, -0.3], σ = 0.4), z))
    # A model that runs one group at a time, and one whose draws are weights.
    trend = ETS(:A, :A, :N)
    θ = (α = 0.5, β = 0.1)
    @test apart(trend, :σ)((; trend_age = (; θ..., σ, z = many)))[2, :] ≈
        centred(simulate(trend, (; θ..., σ = 1.5), reverse(z)))
    trend = HSGP(Matern32Kernel(); m = 4, n = 6)
    β = [cos(i * j) for i in 1:2, j in 1:4]
    @test apart(trend, :ℓ)((; trend_age = (; ℓ = [2.0, 3.0], σ = 1.0, β)))[
        2, :,
    ] ≈ centred(simulate(trend, (ℓ = 3.0, σ = 1.0, β = β[2, :]), nothing))
end

@testitem "The parameters of groups can come from a formula" setup =
    [Formulas] begin
    trend = RandomWalk()
    σ = @formula(log(σ) ~ 1 + (1 | age))
    pooled = predictor(
        @formula(mu ~ 0 + (trend(week) | age)), ages; by = (:age, :week),
        separate = (; trend_age = (; σ))
    )
    scale = (intercept = -0.5, age = (σ = 0.3, z = [1.0, -2.0]))
    paths = pooled((; trend_age = (; σ = scale, z = many)))
    @test paths[1, :] ≈ centred(cumsum(exp(-0.2) .* z))
    @test paths[2, :] ≈ centred(cumsum(exp(-1.1) .* reverse(z)))
end

@testitem "Rows can be in any order and skip a step" setup = [Formulas] begin
    using Dates: Date, Week
    trend = RandomWalk()
    f = @formula(mu ~ 0 + trend(week))
    θ = (; trend = (; σ = 1.0, z))
    whole = predictor(f, weeks)(θ)
    order = [6, 1, 2, 6, 4]
    @test predictor(f, weeks[order])(θ) == whole[order]
    @test predictor(predictor(f, weeks), weeks[order])(θ) == whole[order]
    # The average is over the steps from the first row to the last, so that a
    # forecast, of the later steps in `levels`, does not move the past.
    R = predictor(f, weeks[[2, 4]]; levels = weeks)
    path = cumsum(z)
    @test R(θ) ≈ (path .- sum(path[2:4]) / 3)[[2, 4]]
    @test predictor(R, weeks)(θ) ≈ path .- sum(path[2:4]) / 3
    dates = [(; week = Date(2026, 1, 30) + Week(i - 1)) for i in order]
    @test predictor(f, dates)(θ) == whole[order]
    @test predictor(f, [(; week = 0.1 * i) for i in 1:6])(θ) == whole
end

@testitem "Steps to come leave the past as it was" setup = [Formulas] begin
    past, all = ages[1:8], ages
    models = (
        (RandomWalk(), (; σ = 0.4), (; z = many)),
        (AR(1; stationary = true), (φ = [0.6], σ = 0.4), (; z = many)),
        (ETS(:A, :A, :N), (α = 0.5, β = 0.1, σ = 0.4), (; z = many)),
        (
            HSGP(Matern32Kernel(); m = 6, n = 4, ahead = 2), (ℓ = 2.0, σ = 1.0),
            (; β = many),
        ),
    )
    for (trend, θ, draws) in models
        f = @formula(mu ~ 1 + (trend(week) | age))
        alone = predictor(f, past)
        longer = predictor(f, past; levels = all)
        # An HSGP has weights in place of draws, the same for any steps.
        early = haskey(draws, :z) ? (; z = many[:, 1:4]) : draws
        value = alone((intercept = 0.3, trend_age = (; θ..., early...)))
        θs = (intercept = 0.3, trend_age = (; θ..., draws...))
        @test longer(θs) ≈ value
        @test predictor(longer, all)(θs)[1:8] ≈ value
    end
end

@testitem "A formula with a series is fitted like any other" setup =
    [Formulas] begin
    using InferenceAdapters: logdensity, reconstruct_rows, to_logdensity
    trend = RandomWalk()
    R = uncertain(
        predictor(@formula(mu ~ 1 + trend(week)), weeks),
        (:trend, :σ) => Uniform(0, 2)
    )
    x = vcat(0.3, 0.7, z)
    @test (@inferred reconstruct_rows(R, x)) ==
        R((intercept = 0.3, trend = (; σ = 0.7, z)))
    y = reconstruct_rows(R, x) .+ 0.1
    score(mu, y) = sum(logpdf.(Normal.(mu, 0.5), y))
    @test logdensity(to_logdensity(R, y; loglik = score), x) ≈
        logpdf(Normal(), 0.3) + log(1 / 2) + sum(logpdf.(Normal(), z)) +
        6 * logpdf(Normal(0, 0.5), 0.1)
end

@testitem "Terms that cannot work say why" setup = [Formulas] begin
    trend = RandomWalk()
    @test_throws "names the parameter `φ`, and the model has `σ`" predictor(
        @formula(mu ~ 0 + (trend(week) | age)), ages;
        separate = (; trend_age = :φ)
    )
    function term(model, table = weeks)
        trend = model
        return predictor(@formula(mu ~ 0 + trend(week)), table)
    end
    @test_throws "a sum of blocks" term(add(a = AR(1), b = WhiteNoise()))
    @test_throws "needs an input" term(MA(1; noise = false))
    @test_throws "covers 4 steps" term(HSGP(Matern32Kernel(); m = 3, n = 4))(
        (; trend = (ℓ = 2.0, σ = 1.0, β = z[1:3]))
    )
    @test_throws "not evenly spaced" term(
        RandomWalk(), [(; week) for week in (1, 3, 6)]
    )
    R = term(RandomWalk())
    @test_throws "from 1 to 6" predictor(R, [(; week = 7)])
    @test_throws "is 2.5 in row 1" predictor(R, [(; week = 2.5)])
    trend = LocalTrend()
    @test_throws "2 draws at each step" predictor(
        @formula(mu ~ (trend(week) | age)), ages
    )
    @test_throws "numbers or dates" predictor(@formula(mu ~ trend(age)), ages)
    @test_throws "takes one column" predictor(
        @formula(mu ~ trend(week, 2)), weeks
    )
end

@testitem "Changepoints in a formula have a timing prior" setup =
    [Formulas] begin
    using ComposableTimeSeries: Changepoints, changepoint_timing
    using Distributions: Dirichlet
    using InferenceAdapters: logdensity, to_logdensity
    steps = Changepoints(6; every = 5)
    trend = chain(RandomWalk(), steps)
    R = uncertain(
        predictor(@formula(mu ~ 1 + trend(week)), weeks),
        (:trend, :σ) => Uniform(0, 2)
    )
    delay = [0.1, 0.2, 0.4, 0.2, 0.1]
    fit = to_logdensity(R, zeros(6); loglik = (μ, y) -> 0.0)
    @test logdensity(fit, vcat(0.3, 0.7, delay, [0.5, -1.2])) ≈
        logpdf(Normal(), 0.3) + log(1 / 2) +
        logpdf(changepoint_timing(steps), reshape(delay, 5, 1)) +
        logpdf(Normal(), 0.5) + logpdf(Normal(), -1.2)
    # Two windows, each with weights of its own that add up to one.
    wide = Changepoints(11; every = 5)
    curve = chain(RandomWalk(), wide)
    P = predictor(
        @formula(mu ~ 1 + curve(week)), [(; week) for week in 1:11]
    )
    score(R, delay) = logdensity(
        to_logdensity(R, zeros(11); loglik = (μ, y) -> 0.0),
        vcat(0.3, 0.7, delay, zeros(3))
    )
    both = [delay; reverse(delay)]
    own = changepoint_timing(wide; concentration = 3)
    changed = uncertain(P, (:curve, :delay) => own)
    @test score(changed, both) - score(P, both) ≈
        logpdf(own, reshape(both, 5, 2)) -
        logpdf(changepoint_timing(wide), reshape(both, 5, 2))
    @test score(uncertain(P), both) ≈ score(P, both)
    @test score(changed, both ./ 2) == -Inf
    # One set of weights for both windows would give each a part of a change.
    @test_throws "5 × 2" uncertain(P, (:curve, :delay) => Dirichlet(ones(10)))
    f = @formula(mu ~ 1 + (trend(week) | age))
    @test_throws "`delay`, which is a matrix" predictor(
        f, ages; separate = (; trend_age = :delay)
    )
end

@testitem "A formula says which priors of a series are its own" setup =
    [Formulas] begin
    using ComposableTimeSeries: Changepoints
    using InferenceAdapters: model_priors, to_logdensity
    trend = RandomWalk()
    curve = HSGP(Matern32Kernel(); m = 3, n = 6)
    held = chain(RandomWalk(), Changepoints(6; every = 5))
    # The slope of this one is an ordinary parameter with the name of the
    # weights of an `HSGP`.
    smooth = ETS(:A, :A, :N)
    E = predictor(
        @formula(
            mu ~ 1 + trend(week) + (curve(week) | age) + held(week) +
                smooth(week)
        ), ages
    )
    @test Set(model_priors(E)) == Set(
        Symbol.(
            [
                "trend.z", "curve_age.β", "held.z", "smooth.z",
            ]
        )
    )
    # A fit without priors cannot place these draws. Those of `held` are its
    # steps, as the timing of its changepoints has a prior that can be left out.
    for (f, name) in (
            (@formula(mu ~ 1 + trend(week)), "trend.z"),
            (@formula(mu ~ 1 + held(week)), "held.z"),
            (@formula(mu ~ 1 + (curve(week) | age)), "curve_age.β"),
        )
        @test_throws ["part of the model", name] to_logdensity(
            predictor(f, ages), zeros(12); loglik = (μ, y) -> 0.0,
            priors = false
        )
    end
end

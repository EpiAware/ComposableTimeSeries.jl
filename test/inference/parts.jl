@testsnippet Parts begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, Differencing, HSGP, LocalTrend, RandomWalk,
        Spline, TrigSeasonal, add, chain, simulate
    using Distributions: Exponential, LogNormal, MvNormal, Normal, Uniform,
        logpdf, product_distribution
    using InferenceAdapters: parameter_rows, reconstruct_rows, to_turing,
        to_wren
    using KernelFunctions: Matern32Kernel
    using StableRNGs: StableRNG
    using DynamicPPL: DynamicPPL
    using Wren: Wren

    z = [0.5, -1.0, 0.3, 0.2]
    # What Wren and Turing are given to draw and rebuild.
    part(model; options...) = to_wren(model; options...).obj
    names(p) = [row.name for row in parameter_rows(p)]
end

@testitem "A path starts from its history" setup = [Parts] begin
    walk = part(RandomWalk(); length = 5, priors = (; σ = Exponential(1)))
    @test names(walk) == [:σ, :z]
    @test (@inferred reconstruct_rows(walk, [0.7; z])) ≈ 0.7 .* [0; cumsum(z)]
    # A number holds a parameter fixed.
    fixed = part(
        RandomWalk(); length = 5, priors = (; σ = 1), history = [2.0]
    )
    @test names(fixed) == [:z]
    @test reconstruct_rows(fixed, z) ≈ 2 .+ [0; cumsum(z)]

    scales = (σ_level = 0.1, σ_slope = 1.0)
    trend = part(LocalTrend(); length = 5, priors = scales)
    draws = vec([z'; z'])
    @test reconstruct_rows(trend, draws) ≈
        simulate(LocalTrend(), scales, [zeros(2) [z'; z']])
    @test reconstruct_rows(trend, draws)[1] == 0
end

@testitem "A path can draw its steps with their scale" setup = [Parts] begin
    using InferenceAdapters: extra_logprior
    # On top of the prior of the row, which is that of standard draws.
    extra(steps, σ) =
        sum(logpdf.(Normal.(0, σ), steps)) - sum(logpdf.(Normal(), steps))
    prior = (; σ = Exponential(1))
    trend = (σ_level = Exponential(1), σ_slope = 0.2)
    for (model, priors, σ, x) in (
            (RandomWalk(), prior, [0.7], z),
            (ARIMA(1, 1, 0), (φ = 0.5, σ = Exponential(1)), [0.7], z),
            (LocalTrend(), trend, [0.7, 0.2], [z'; reverse(z)']),
        )
        scaled = part(model; length = 5, priors)
        centred = part(model; length = 5, priors, centred = true)
        @test names(centred) == names(scaled) == [names(scaled)[1], :z]
        steps = σ .* (length(σ) == 1 ? x' : x)
        θ = [0.7; vec(steps)]
        @test (@inferred reconstruct_rows(centred, θ)) ≈
            reconstruct_rows(scaled, [0.7; vec(x)])
        @test extra_logprior(centred, nothing, θ, nothing) ≈
            extra(steps, σ)
    end
    curve = HSGP(Matern32Kernel(); m = 3, n = 5)
    @test_throws "has no steps" part(
        curve; length = 5, priors = (ℓ = 1, σ = 1), centred = true
    )
    walk = add(; one = RandomWalk(), two = RandomWalk())
    both = part(
        walk; length = 5, priors = (one = prior, two = (; σ = 2)),
        centred = true
    )
    @test reconstruct_rows(both, [0.7; z; z]) ≈ 2 .* [0; cumsum(z)]
    @test extra_logprior(both, nothing, [0.7; z; z], nothing) ≈
        extra(z, 0.7) + extra(z, 2)
end

@testitem "Several series can have a scale each" setup = [Parts] begin
    using ComposableTimeSeries: replicate
    walks, draws = replicate(RandomWalk(), 2), [z'; reverse(z)']
    σ = [0.5, 2.0]
    for centred in (false, true)
        p = part(
            walks; length = 5, priors = (; σ = fill(Exponential(1), 2)),
            centred
        )
        @test names(p) == [:σ, :z]
        @test length(parameter_rows(p)[1].prior) == 2
        steps = centred ? σ .* draws : draws
        @test (@inferred reconstruct_rows(p, [σ; vec(steps)])) ≈
            [zeros(2) cumsum(σ .* draws; dims = 2)]
    end
    fixed = part(walks; length = 5, priors = (; σ))
    @test reconstruct_rows(fixed, vec(draws))[:, 2] ≈ σ .* draws[:, 1]
    gp = replicate(HSGP(Matern32Kernel(); m = 3, n = 5), 2)
    priors = (ℓ = fill(LogNormal(1, 0.5), 2), σ = Exponential(1))
    curves = part(gp; length = 5, priors)
    β = [cos(i * j) for i in 1:2, j in 1:3]
    @test reconstruct_rows(curves, [2.0; 3.0; 0.7; vec(β)]) ≈
        simulate(gp, (; ℓ = [2.0, 3.0], σ = 0.7, β), nothing)
    @test_throws "takes one prior, or one for each of 2 series" part(
        walks; length = 5, priors = (; σ = fill(Exponential(1), 3))
    )
    @test_throws "`σ` takes one prior" part(
        RandomWalk(); length = 5, priors = (; σ = fill(Exponential(1), 2))
    )
    # A scale for each harmonic of a seasonal.
    season = TrigSeasonal(7; harmonics = 1:2)
    each = part(
        season; length = 4, priors = (; σ = [Exponential(1), Exponential(2)])
    )
    @test logpdf(first(parameter_rows(each)).prior, [0.3, 0.4]) ≈
        logpdf(Exponential(1), 0.3) + logpdf(Exponential(2), 0.4)
    @test_throws "one for each of 2 harmonics" part(
        season; length = 4, priors = (; σ = fill(Exponential(1), 3))
    )
end

@testitem "A path can be a smooth curve" setup = [Parts] begin
    # Its first coefficient has no draw, so the curve starts from zero.
    b = chain(RandomWalk(), Spline(9; every = 4))
    curve = part(b; length = 9, priors = (; σ = 0.5))
    @test names(curve) == [:z]
    @test reconstruct_rows(curve, z) ≈ simulate(b, (; σ = 0.5), [0; z])
    @test reconstruct_rows(curve, z)[1] == 0
end

@testitem "A path can draw its start" setup = [Parts] begin
    walk = part(
        RandomWalk(); length = 5, priors = (; σ = 1), history = [Normal(3, 2)]
    )
    @test names(walk) == [:history, :z]
    @test logpdf(parameter_rows(walk)[1].prior, [2.5]) ≈
        logpdf(Normal(3, 2), 2.5)
    @test (@inferred reconstruct_rows(walk, [2.5; z])) ≈ 2.5 .+ [0; cumsum(z)]
    # The level and the slope of exponential smoothing.
    model, θ = ETS(:A, :A, :N), (α = 0.5, β = 0.1, σ = 0.4)
    start = [Normal(1, 0.8); Normal(0, 0.1);;]
    smooth = part(model; length = 5, priors = θ, history = start)
    @test reconstruct_rows(smooth, [1.2; 0.3; z]) ≈
        simulate(model, θ, [0; z]; history = [1.2; 0.3;;])
    # A chain has a history for each block, given or drawn.
    arima, φ = ARIMA(1, 1, 0), (φ = 0.5, σ = 1.0)
    chained = part(
        arima; length = 5, priors = φ, history = ([0.2], [Normal()])
    )
    @test names(chained) == [:history2, :z]
    @test reconstruct_rows(chained, [2.0; z]) ≈ simulate(
        arima, (φ = [0.5], σ = 1.0), [0; z]; history = ([0.2], [2.0])
    )
    both = part(
        add(a = RandomWalk(), b = RandomWalk()); length = 5,
        priors = (a = (; σ = 1), b = (; σ = 2)), history = (; b = [Normal()])
    )
    @test names(both) == Symbol.(["a.z", "b.history", "b.z"])
    @test reconstruct_rows(both, [z; 2.0; z]) ≈ 2 .+ 3 .* [0; cumsum(z)]
    @test_throws "a distribution for every one" part(
        AR(2); length = 5, priors = (φ = 0.1, σ = 1), history = [1.0, Normal()]
    )
end

@testitem "An autoregression can start from its own spread" setup =
    [Parts] begin
    scales = (φ = [0.5, 0.3], σ = 0.7)
    model = part(AR(2); length = 40, priors = scales, history = :stationary)
    # As many draws as values. The path is linear in them, so this is its
    # covariance.
    A = reduce(hcat, [reconstruct_rows(model, i .== 1:40) for i in 1:40])
    V = A * A'
    # From the Yule-Walker equations.
    γ₀ = 0.49 * 0.7 / (1.3 * (0.7^2 - 0.5^2))
    @test all(V[t, t] ≈ γ₀ for t in 1:40)
    @test all(V[t, t + 1] ≈ γ₀ * 0.5 / 0.7 for t in 1:39)
    @test_throws "only an `AR` with noise" part(
        RandomWalk(); length = 5, priors = (; σ = 1), history = :stationary
    )
    @test_throws "or is `:stationary`" part(
        AR(1); length = 5, priors = (φ = 0.5, σ = 1), history = :zero
    )
end

@testitem "Coefficients have priors on their partial autocorrelations" setup =
    [Parts] begin
    model = ARIMA(2, 1, 0; stationary = true)
    given = part(
        model; length = 5, priors = (φ = Uniform(-1, 1), σ = Exponential(1))
    )
    # There is no `θ`, which would have no values.
    @test Set(names(given)) == Set([:φ, :σ, :z])
    rows = Dict(row.name => row for row in parameter_rows(given))
    @test rows[:φ].support == (-1, 1)
    @test logpdf(rows[:φ].prior, [0.2, 0.3]) ≈ 2log(1 / 2)
    # Partial autocorrelations r give φ₁ = r₁(1 - r₂) and φ₂ = r₂.
    path = simulate(ARIMA(2, 1, 0), (φ = [0.78, -0.3], σ = 0.7), [0; z])
    held = part(model; length = 5, priors = (φ = [0.6, -0.3], σ = 0.7))
    @test reconstruct_rows(held, z) ≈ path
    each = (φ = [Uniform(0, 1), Uniform(-1, 0)], σ = 0.7)
    one_each = part(model; length = 5, priors = each)
    @test reconstruct_rows(one_each, [0.6; -0.3; z]) ≈ path
    @test_throws "truncate it" part(
        model; length = 5, priors = (φ = Normal(), σ = 1)
    )
end

@testitem "A sum and an HSGP are parts of a larger model" setup = [Parts] begin
    gp = HSGP(Matern32Kernel(); m = 3, n = 5)
    curve = part(gp; length = 5, priors = (ℓ = LogNormal(1, 1), σ = 0.4))
    @test names(curve) == [:ℓ, :β]
    @test reconstruct_rows(curve, [2.0; z[1:3]]) ≈
        simulate(gp, (ℓ = 2.0, σ = 0.4, β = z[1:3]), nothing)

    both = add(walk = RandomWalk(), curve = gp)
    summed = part(
        both; length = 5,
        priors = (walk = (; σ = Exponential(1)), curve = (ℓ = 2.0, σ = 0.4))
    )
    @test names(summed) == Symbol.(["walk.σ", "walk.z", "curve.β"])
    @test (@inferred reconstruct_rows(summed, [0.7; z; z[1:3]])) ≈
        0.7 .* [0; cumsum(z)] .+
        simulate(gp, (ℓ = 2.0, σ = 0.4, β = z[1:3]), nothing)
end

@testitem "The density is that of the model by hand" setup = [Parts] begin
    using ForwardDiff: ForwardDiff
    using Wren: @observe, @wren
    y = [0.2, 0.9, 0.4, 0.1, 0.8]
    σ, level = 0.7, 0.3
    byhand = logpdf(Exponential(1), σ) + sum(logpdf.(Normal(), z)) +
        logpdf(Normal(0, 5), level) +
        logpdf(MvNormal(level .+ σ .* [0; cumsum(z)], 0.5), y)
    options = (length = 5, priors = (; σ = Exponential(1)))

    @wren function observed(part, y)
        walk = steps ~ part
        level ~ Normal(0.0, 5.0)
        @observe y ~ MvNormal(level .+ walk, 0.5)
    end
    model = Wren.VecModel(
        observed(to_wren(RandomWalk(); options...), y), Wren.AutoForwardDiff()
    )
    # Wren samples log(σ).
    density, _ = Wren.lp_and_grad(model, [log(σ); z; level])
    @test density ≈ byhand + log(σ)

    DynamicPPL.@model function seen(part, y)
        walk ~ DynamicPPL.to_submodel(part)
        level ~ Normal(0, 5)
        return y ~ MvNormal(level .+ walk, 0.5)
    end
    turing = seen(to_turing(RandomWalk(); options...), y)
    values = Dict(
        DynamicPPL.@varname(walk.σ) => σ, DynamicPPL.@varname(walk.z) => z,
        DynamicPPL.@varname(level) => level
    )
    @test DynamicPPL.logjoint(turing, values) ≈ byhand
end

@testitem "A part says what it is missing" setup = [Parts] begin
    @test_throws "`σ` needs a prior" to_wren(RandomWalk(); length = 5)
    @test_throws "a prior for `s`, and the model has `σ` and `z`" to_wren(
        RandomWalk(); length = 5, priors = (σ = 1, s = 1)
    )
    @test_throws "`walk.σ` needs a prior" to_wren(
        add(; walk = RandomWalk()); length = 5
    )
    @test_throws "has no noise of its own" to_wren(Differencing(1); length = 5)
    @test_throws "at least two steps" to_wren(
        RandomWalk(); length = 1, priors = (; σ = 1)
    )
    @test_throws "has size (1,), and the model needs (2,)" to_wren(
        AR(2); length = 5, priors = (σ = 1, φ = [0.3])
    )
    @test_throws "a named tuple" to_turing(
        RandomWalk(); length = 5, priors = Exponential(1)
    )
    @test sprint(show, to_wren(RandomWalk(); length = 5, priors = (; σ = 1))) ==
        "to_wren(RandomWalk(); length = 5)"
end

@testitem "Changepoints in a part have a timing prior" setup = [Parts] begin
    using ComposableTimeSeries: Changepoints, changepoint_timing, replicate
    steps = Changepoints(11; every = 5)
    model = chain(RandomWalk(), steps)
    delay = exp.(randn(StableRNG(1), 5, 2))
    delay ./= sum(delay; dims = 1)
    # The prior of `delay` in a part.
    of(m; priors...) = only(
        row.prior for row in parameter_rows(
                part(m; length = 11, priors = (; σ = 1, priors...))
            ) if row.name === :delay
    )
    standard = changepoint_timing(steps)
    @test of(model) == of(replicate(model, 2)) == standard
    sudden = changepoint_timing(steps; concentration = 0.2)
    @test of(model; delay = sudden) == sudden != standard
    held = part(model; length = 11, priors = (; σ = 1))
    @test reconstruct_rows(held, [vec(delay); 0.5; -1.0]) ≈
        simulate(model, (; σ = 1, delay), [0.0, 0.5, -1.0])
end

@testitem "A part has a default prior only for its own block" setup =
    [Parts] begin
    using ComposableTimeSeries: loadings, replicate
    prior(p, name) = only(r.prior for r in parameter_rows(p) if r.name === name)
    gp = HSGP(Matern32Kernel(); m = 3, n = 5)
    fixed = (ℓ = 2.0, σ = 0.4)
    pair = replicate(gp, 2)
    for (model, priors) in (
            (gp, fixed), (chain(gp, Differencing(1)), fixed), (pair, fixed),
            (loadings(pair, 2, 3), (; fixed..., Λ = 1)),
        )
        weights = prior(part(model; length = 5, priors), :β)
        @test logpdf(weights, zeros(length(weights))) ≈
            length(weights) * logpdf(Normal(), 0)
    end
    # The slope of exponential smoothing has the name of those weights.
    @test_throws "`β` needs a prior" part(
        ETS(:A, :A, :N); length = 5, priors = (α = 0.5, σ = 1)
    )
    @test_throws "`slope.β` needs a prior" part(
        add(curve = gp, slope = ETS(:A, :A, :N)); length = 5,
        priors = (curve = fixed, slope = (α = 0.5, σ = 1))
    )
end

@testitem "A likelihood alone cannot place the steps of a path" setup =
    [Parts] begin
    using ComposableTimeSeries: Changepoints, link, observe
    using Distributions: Poisson
    using InferenceAdapters: logdensity, model_priors, to_logdensity
    σ = (; σ = Exponential(1))
    gp = HSGP(Matern32Kernel(); m = 3, n = 5)
    curve = (ℓ = Exponential(1), σ = 0.4)
    held = chain(RandomWalk(), Changepoints(5; every = 2))
    for (model, priors, own) in (
            (RandomWalk(), σ, [:z]),
            (ARIMA(1, 1, 0), (φ = Uniform(-1, 1), σ = 1), [:z]),
            (gp, curve, [:β]),
            (held, σ, [:delay, :z]),
            (
                add(walk = RandomWalk(), curve = gp), (walk = σ, curve),
                Symbol.(["walk.z", "curve.β"]),
            ), (
                link(add(walk = RandomWalk(), curve = gp), x -> log1p(exp(x))),
                (walk = σ, curve), Symbol.(["walk.z", "curve.β"]),
            ),
        )
        path = part(model; length = 5, priors)
        @test model_priors(path) == own
        @test_throws ["part of the model", string(own[end])] to_logdensity(
            path, ones(5); loglik = (x, y) -> -sum(abs2, x .- y), priors = false
        )
    end
    @test model_priors(
        part(RandomWalk(); length = 5, priors = σ, centred = true)
    ) == [:z]

    # A model with values and priors, which gives a series its density.
    y = [0.3, 0.1, 0.8, 0.4]
    φ = (φ = Uniform(-1, 1), σ = Exponential(1))
    ar = AR(1)((φ = [0.5], σ = 1.0); priors = φ)
    @test isempty(model_priors(ar))
    x = [0.2, 0.7]
    @test logdensity(to_logdensity(ar, [y]; priors = false), x) ≈
        logpdf(AR(1)((φ = [0.2], σ = 0.7)), y)
    weights = [Symbol("β[$i]") for i in 1:3]
    θ = (ℓ = 2.0, σ = 0.4, β = zeros(3))
    counts = observe(link(gp, exp), (μ, θ) -> Poisson(μ))
    fit = counts(θ; priors = (ℓ = Exponential(1), β = Normal()))
    @test model_priors(fit) == weights
    @test_throws "part of the model" to_logdensity(
        fit, [[1, 0, 2, 1, 0]]; priors = false
    )
    @test isempty(model_priors(counts(θ; priors = (; ℓ = Exponential(1)))))
    both = observe(add(a = gp, b = gp), (μ, θ) -> Poisson(exp(μ)))
    fit = both((a = θ, b = θ); priors = (; b = (; β = Normal())))
    @test model_priors(fit) == Symbol.("b.", weights)
    # The same when a link follows the sum.
    both = observe(link(add(a = gp, b = gp), exp), (μ, θ) -> Poisson(μ))
    fit = both((a = θ, b = θ); priors = (; b = (; β = Normal())))
    @test model_priors(fit) == Symbol.("b.", weights)
end

@testitem "A function of a sum is a part of a larger model" setup =
    [Parts] begin
    using ComposableTimeSeries: link
    using InferenceAdapters: extra_logprior
    softplus(x) = log1p(exp(x))
    gp = HSGP(Matern32Kernel(); m = 3, n = 5)
    both = add(walk = RandomWalk(), curve = gp)
    priors = (walk = (; σ = Exponential(1)), curve = (ℓ = 2.0, σ = 0.4))
    x = [0.7; z; 0.3; -0.2; 1.1]
    inner = part(both; length = 5, priors)
    whole = part(link(both, softplus); length = 5, priors)
    @test names(whole) == names(inner)
    @test (@inferred reconstruct_rows(whole, x)) ≈
        softplus.(reconstruct_rows(inner, x))

    # The steps themselves, a start and a spline after the sum.
    walks = add(a = RandomWalk(), b = RandomWalk())
    options = (
        priors = (a = (; σ = Exponential(1)), b = (; σ = 2)),
        history = (a = [Normal()], b = [3.0]), centred = true,
    )
    x = [0.7; 1.5; z; reverse(z)]
    inner = part(walks; length = 5, options...)
    whole = part(link(walks, softplus); length = 5, options...)
    @test reconstruct_rows(whole, x) ≈ softplus.(reconstruct_rows(inner, x))
    @test extra_logprior(whole, nothing, x, nothing) ≈
        extra_logprior(inner, nothing, x, nothing)
    curve = Spline(9; knots = [5])
    bent = part(chain(walks, curve); length = 9, options.priors)
    x = [0.7; z; reverse(z)]
    @test reconstruct_rows(bent, x) ≈ simulate(
        curve, (;), nothing;
        input = reconstruct_rows(
            part(walks; length = 5, options.priors), x
        )
    )
    @test_throws "after a sum" part(
        chain(walks, AR(1; noise = false)); length = 5, options.priors
    )
end

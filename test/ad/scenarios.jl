# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Per-backend AD gradient test items. Each backend is its own `@testitem`,
# tagged so the per-backend CI can select it with a tag filter (e.g. `julia
# test/ad/runtests.jl enzyme_reverse`). Harness wiring lives in the managed
# `setup.jl`; the SCENARIOS come from the package's own `ADFixtures`
# registry. This starter seed covers every backend the kit knows about; add
# or trim backends and categories to match the package afterwards.

@testitem "ForwardDiff gradients (marginal)" tags =
    [:ad, :forwarddiff] setup = [ADHelpers] begin
    test_working_backend("ForwardDiff")
end

@testitem "ReverseDiff (tape) gradients (marginal)" tags =
    [:ad, :reversediff] setup = [ADHelpers] begin
    test_working_backend("ReverseDiff (tape)")
end

@testitem "ReverseDiff (compiled) gradients (marginal)" tags =
    [:ad, :reversediff_compiled] setup = [ADHelpers] begin
    test_working_backend("ReverseDiff (compiled)")
end

@testitem "Enzyme forward gradients (marginal)" tags =
    [:ad, :enzyme, :enzyme_forward] setup = [ADHelpers] begin
    test_working_backend("Enzyme forward")
end

@testitem "Enzyme reverse gradients (marginal)" tags =
    [:ad, :enzyme, :enzyme_reverse] setup = [ADHelpers] begin
    test_working_backend("Enzyme reverse")
end

@testitem "Mooncake reverse gradients (marginal)" tags =
    [:ad, :mooncake, :mooncake_reverse] setup = [ADHelpers] begin
    test_working_backend("Mooncake reverse")
end

@testitem "Mooncake forward gradients (marginal)" tags =
    [:ad, :mooncake, :mooncake_forward] setup = [ADHelpers] begin
    test_working_backend("Mooncake forward")
end

# Add latent (or other) scenario groups as the package needs, e.g.:
# @testitem "ForwardDiff gradients (latent)" tags = [:ad, :forwarddiff] setup =
#     [ADHelpers] begin
#     test_working_backend("ForwardDiff"; category = :latent)
# end

# Wren copies the arguments of a model that hold arrays, for Enzyme, which
# cannot differentiate the copy of one that also holds a number.
@testitem "A block can be an argument of a Wren model" tags =
    [:ad, :enzyme, :enzyme_forward, :enzyme_reverse] begin
    using ComposableTimeSeries: Covariates, Differencing, HSGP, add, chain,
        link, loadings, observe, regress, replicate, simulate
    using ADFixtures: AutoEnzyme, AutoForwardDiff, Exponential,
        Matern32Kernel, Normal, Wren, logpdf
    using Enzyme: Enzyme
    using ForwardDiff: ForwardDiff
    using ADFixtures.Wren: @addloglikelihood

    Wren.@wren function path(gp, β)
        ℓ ~ Exponential(5)
        σ ~ Exponential(1)
        f = simulate(gp, (; ℓ, σ, β), nothing)
        y ~ Normal(sum(f), 1)
    end
    Wren.@wren function scored(model, fixed, data)
        ℓ ~ Exponential(5)
        σ ~ Exponential(1)
        @addloglikelihood logpdf(model((; ℓ, σ, fixed...)), data)
    end
    # Two paths and the effect of a covariate.
    Wren.@wren function regressed(model, β, input, data)
        ℓ ~ Exponential(5)
        σ ~ Exponential(1)
        gp = (; ℓ, σ, β)
        θ = (a = gp, b = gp, β = [0.7;;])
        latent = (a = nothing, b = nothing)
        @addloglikelihood logpdf(model(θ; input, latent), data)
    end
    gradient(model, adtype, x) =
        last(Wren.lp_and_grad(Wren.VecModel(model, adtype), x))
    scaled(c) = HSGP(ξ -> c * exp(-ξ^2); m = 3, n = 5)
    noisy(gp, s) = observe(gp, (μ, θ) -> Normal(μ, s))
    gp = HSGP(Matern32Kernel(); m = 3, n = 5)
    sum_of(gp) = chain(gp, Differencing(1))
    β, data = [0.3, -0.2, 0.1], [0.2, 0.5, -0.1, 0.3, 0.4]
    for (model, x) in (
            (path(gp, β), [0.4, -0.3, 0.2]),
            (path(link(gp, exp), β), [0.4, -0.3, 0.2]),
            (
                path(replicate(sum_of(gp), 2), permutedims([β β])),
                [0.4, -0.3, 0.2],
            ),
            (path(scaled(1.5), β), [0.4, -0.3, 0.2]),
            (path(sum_of(scaled(1.5)), β), [0.4, -0.3, 0.2]),
            (scored(noisy(gp, 0.5), (; β), data), [0.4, -0.3]),
            (scored(noisy(sum_of(gp), 0.5), (; β), data), [0.4, -0.3]),
            (
                scored(
                    noisy(loadings(replicate(sum_of(gp), 2), 2, 3), 0.5),
                    (β = permutedims([β β]), Λ = [1.0 0.0; 0.2 1.0; 0.5 0.5]),
                    [data data data]'
                ), [0.4, -0.3],
            ),
            (
                regressed(
                    noisy(
                        regress(add(a = gp, b = sum_of(gp)), Covariates(1)),
                        0.5
                    ), β, reshape(data, 1, :), data
                ), [0.4, -0.3],
            ),
        )
        for mode in (Enzyme.Forward, Enzyme.Reverse)
            adtype = AutoEnzyme(; mode, function_annotation = Enzyme.Const)
            @test gradient(model, adtype, x) ≈
                gradient(model, AutoForwardDiff(), x)
        end
    end
end

# Turing copies the predictor of a formula on each gradient.
@testitem "Enzyme differentiates a copy of the predictor of a formula" tags =
    [:ad, :enzyme, :enzyme_reverse] begin
    using ComposableTimeSeries: HSGP, RandomWalk
    using ADFixtures: AutoEnzyme, AutoForwardDiff, Matern32Kernel,
        predictor, @formula
    using DifferentiationInterface: gradient
    using Enzyme: Enzyme
    trend, curve = RandomWalk(), HSGP(Matern32Kernel(); m = 3, n = 6)
    rows = [(; week, age) for week in 1:6 for age in (:child, :adult)]
    E = predictor(
        @formula(mu ~ 1 + trend(week) + (curve(week) | age)), rows
    )
    θ(x) = (
        intercept = x[1], trend = (σ = x[2], z = x[3:8]),
        curve_age = (ℓ = x[9], σ = x[10], β = reshape(x[11:16], 2, 3)),
    )
    copied(E) = x -> sum(abs2, deepcopy(E)(θ(x)))
    f = copied(E)
    x = 1 .+ 0.3 .* sin.(1:16)
    adtype = AutoEnzyme(;
        mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
        function_annotation = Enzyme.Const
    )
    @test gradient(f, adtype, x) ≈ gradient(f, AutoForwardDiff(), x)
end

# A sampler records one tape and replays it at new values, which the scenarios
# above do not, as they record a tape for each set of values.
@testitem "A compiled ReverseDiff tape replays at other values" tags =
    [:ad, :reversediff_compiled] begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, Cycle, HSGP, INGARCH, LocalTrend, MA,
        StateSpaceGP, StochasticVolatility, VAR, WhiteNoise, add,
        parameter_space, simulate
    using ADFixtures: KalmanFilter, Matern32Kernel, Matern52Kernel, as,
        dimension, logpdf, transform, transform_and_logjac
    using ForwardDiff, ReverseDiff
    using ReverseDiff: DiffResults

    function replays(f, recorded, values)
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, recorded))
        gradient = ReverseDiff.gradient!(similar(values), tape, values)
        return isapprox(gradient, ForwardDiff.gradient(f, values))
    end
    flat(θ) = sum(sum(v .^ 2) for v in values(θ))
    # Every value changes sign.
    for block in (
            AR(3; stationary = true), MA(2; invertible = true), Cycle(),
            LocalTrend(), VAR(2, 1), ETS(:A, :Ad, :A; period = 4),
            INGARCH(1, 1), StochasticVolatility(),
            HSGP(Matern32Kernel(); m = 3, n = 5),
        )
        space = as(parameter_space(block))
        x = [0.1 * (-1)^i * i for i in 1:dimension(space)]
        function f(x)
            θ, lj = transform_and_logjac(space, x)
            return flat(θ) + lj
        end
        @test replays(f, x, -x)
    end
    ε = [sin(i * t) for i in 1:2, t in 1:30]
    space = as(parameter_space(Cycle()))
    path(x) = sum(abs2, simulate(Cycle(), transform(space, x), ε))
    @test replays(path, [-0.12, -0.36, -0.02], [0.58, 0.34, 0.68])
    # From a length scale at which the density rounds to zero, to a short one.
    smooth = HSGP(ξ -> exp(-2π^2 * ξ^2); m = 3, n = 5)
    curve(x) =
        sum(abs2, simulate(smooth, (ℓ = x[1], σ = 1.0, β = x[2:4]), nothing))
    @test replays(curve, [900.0, 0.1, 0.2, 0.3], [2.0, -0.3, 0.2, -0.1])
    y = [sin(t) for t in 1:20]
    level = as(parameter_space(LocalLevelModel()))
    function filtered(x)
        d = LocalLevelModel()(
            transform(level, x); filter = KalmanFilter(),
            cov = [2.0 0.0; 0.0 2.0]
        )
        return logpdf(d, y)
    end
    @test replays(filtered, [-2.0, 1.5], [1.5, -3.0])
    # A length scale of two steps, then one of a tenth of a step.
    noisy = add(gp = StateSpaceGP(Matern52Kernel()), noise = WhiteNoise())
    noisy_space = as(parameter_space(noisy))
    function scored(x)
        d = noisy(transform(noisy_space, x); filter = KalmanFilter())
        return logpdf(d, [0.3, -0.9, -0.1, 0.0, -0.5])
    end
    long, short = [0.0, log(2), log(0.4)], [0.0, log(0.1), log(0.4)]
    @test replays(scored, long, short)
    @test replays(scored, short, long)
    # A tape cannot turn to the `-Inf` of a state with no stationary start. It
    # gives `NaN` there, and is right again at the next value inside.
    stationary(x) =
        logpdf(AR(1)((φ = x, σ = 1.0); filter = KalmanFilter()), sin.(1:5))
    tape = ReverseDiff.compile(ReverseDiff.GradientTape(stationary, [0.5]))
    function replay(x)
        result = DiffResults.GradientResult(x)
        ReverseDiff.gradient!(result, tape, x)
        return DiffResults.value(result), DiffResults.gradient(result)
    end
    @test all(isnan, only.(replay([1.2])))
    value, slope = replay([0.3])
    @test value ≈ stationary([0.3])
    @test slope ≈ ForwardDiff.gradient(stationary, [0.3])
end

# A test item is a module, so the arrays below are untyped globals, as in a
# script. Enzyme forward can take one passed by keyword for its own derivative,
# and gives a wrong gradient with no error.
@testitem "Untyped globals passed by keyword" tags =
    [:ad, :enzyme, :enzyme_forward, :enzyme_reverse] begin
    using ComposableTimeSeries: AR, LocalLevelModel, WhiteNoise, add, forecast,
        innovations, linear_gaussian, link, observe, simulate
    using ADFixtures: AutoEnzyme, AutoForwardDiff, KalmanFilter, Normal,
        Poisson, logpdf
    using DifferentiationInterface: gradient
    using Enzyme
    using Enzyme.Compiler: EnzymeRuntimeActivityError

    y, input, history = [0.4, 0.1, -0.2, 0.3], [0.5, -0.3, 0.8, 0.2], [0.7]
    ahead, uniform = [0.1, 0.5, -0.4], fill(0.4, 3)
    counts = [2.0, 1.0, 3.0, 0.0]
    steps, ε0 = [0.3 0.1; -0.2 0.4], [0.2, -0.1]
    cov, mean = [1.3 0.0; 0.0 0.9], [0.4, -0.2]
    const ar, level, filter = AR(1), LocalLevelModel(), KalmanFilter()
    const counted = observe(link(AR(1), exp), (μ, θ) -> Poisson(μ))
    const seen = observe(AR(1), (μ, θ) -> Normal(μ, 1))
    # A sum, with its draws or its parameters as globals.
    const both = add(ar = AR(2), noise = WhiteNoise())
    draws = (ar = y, noise = input)
    fixed = (ar = (φ = [0.4, -0.3], σ = 1.2), noise = (; σ = 0.7))
    θ_both(x) = (ar = (φ = x, σ = 1.2), noise = (; σ = x[1]))
    θ(x) = (φ = [x[1]], σ = x[2])
    θ_level(x) = (level = (; σ = x[1]), irregular = (; σ = x[2]))
    filtered(x) = level(θ_level(x); filter, cov = [1.3 0.0; 0.0 0.9])
    total(x) = sum(abs2, x)
    started(ssm) = total(ssm.prior.Σ0) * total(ssm.prior.μ0) * total(ssm.dyn.Q)

    x = [0.5, 1.3]
    right(f, mode) = gradient(
        f, AutoEnzyme(; mode, function_annotation = Enzyme.Const), x
    ) ≈ gradient(f, AutoForwardDiff(), x)
    modes = (Enzyme.Forward, Enzyme.Reverse)
    for f in (
                x -> total(simulate(ar, θ(x), y; input)),
                x -> total(simulate(ar, θ(x), y; history)),
                x -> total(innovations(ar, θ(x), y; input)),
                x -> total(innovations(ar, θ(x), y; history)),
                x -> started(linear_gaussian(level, θ_level(x); cov, mean)),
                x -> total(forecast(ar(θ(x)), y, ahead; input = ahead)),
                x -> total(forecast(filtered(x), y, steps; ε0)),
                x -> total(simulate(both, θ_both(x), draws)),
                x -> total(simulate(both, fixed, (ar = x, noise = 2 .* x))),
            ), mode in modes
        @test right(f, mode)
    end
    # A distribution keeps the array, which Enzyme refuses.
    for f in (
                x -> logpdf(ar(θ(x); input), y),
                x -> logpdf(ar(θ(x); history), y),
                x -> logpdf(level(θ_level(x); filter, cov, mean), y),
                x -> logpdf(counted(θ(x); latent = y), counts),
                x -> total(simulate(seen, θ(x), ahead, uniform; history)),
            ), mode in modes
        @test_throws EnzymeRuntimeActivityError right(f, mode)
    end
end

# The scenarios all use `Float64` parameters.
@testitem "An HSGP keeps Float32 in a gradient" tags =
    [
    :ad, :forwarddiff, :reversediff, :reversediff_compiled, :enzyme,
    :enzyme_forward, :enzyme_reverse, :mooncake, :mooncake_forward,
    :mooncake_reverse,
] begin
    using ComposableTimeSeries: Differencing, HSGP, chain, replicate, simulate
    using ADFixtures: AutoEnzyme, AutoForwardDiff, AutoMooncake,
        AutoMooncakeForward, AutoReverseDiff, Matern32Kernel
    using DifferentiationInterface: gradient
    using Enzyme, Mooncake, ReverseDiff

    const gp = HSGP(Matern32Kernel(); m = 3, n = 6)
    const several = replicate(chain(gp, Differencing(1)), 2)
    one(x) = sum(abs2, simulate(gp, (ℓ = x[1], σ = x[2], β = x[3:5]), nothing))
    function many(x)
        θ = (ℓ = x[1], σ = x[2], β = reshape(x[3:8], 2, 3))
        return sum(abs2, simulate(several, θ, nothing))
    end
    x = [4.0, 0.5, 0.3, -0.2, 0.6, 0.1, -0.4, 0.2]
    for f in (one, many), backend in (
                AutoForwardDiff(), AutoReverseDiff(),
                AutoReverseDiff(; compile = true), AutoMooncake(),
                AutoMooncakeForward(), AutoEnzyme(; mode = Enzyme.Forward),
                AutoEnzyme(; mode = Enzyme.Reverse),
            )
        slope = collect(gradient(f, backend, Float32.(x)))
        @test eltype(slope) == Float32
        @test slope ≈ gradient(f, AutoForwardDiff(), x)
    end
end

# With an array of `Real` the numbers have no type that Enzyme knows, so it may
# refuse, but it must not give a wrong gradient. Not a scenario of the registry,
# where a refusal would count as broken: refusing is right here.
@testitem "Enzyme is right or refuses for an array of any real number" tags =
    [:ad, :enzyme, :enzyme_forward, :enzyme_reverse] begin
    using ComposableTimeSeries: AR, forecast, innovations, simulate
    using ADFixtures: AutoForwardDiff, logpdf
    using DifferentiationInterface: DifferentiationInterface, Constant
    using Enzyme: Enzyme
    θ(p) = (φ = p[1:6], σ = p[7])
    any_real(x) = convert(Array{Real}, x)
    function with_value(p, x)
        z = any_real(x)
        z[2] = x[2] + p[1]
        return z
    end
    y, h = sin.(1:20), 0.3 .* cos.(1:6)
    uses = (
        "series" => ((p, y) -> logpdf(AR(6)(θ(p)), y), y),
        "history" => ((p, h) -> logpdf(AR(6)(θ(p); history = h), y), h),
        "history of a path" => (
            (p, h) -> sum(abs2, simulate(AR(6), θ(p), y; history = h)), h,
        ),
        "series of innovations" => (
            (p, y) -> sum(abs2, innovations(AR(6), θ(p), y)), y,
        ),
        "series of a forecast" => (
            (p, y) -> sum(abs2, forecast(AR(6)(θ(p)), y, zeros(4))), y,
        ),
    )
    p = [0.1, 0.05, 0.02, 0.03, 0.04, 0.01, 0.7]
    gradient = DifferentiationInterface.gradient
    enzyme(mode, f, x) =
        Enzyme.gradient(mode, Enzyme.Const(f), p, Enzyme.Const(x))[1]
    for (name, (f, x)) in uses, inside in (false, true)
        g(p, x) = inside ? f(p, with_value(p, x)) : f(p, x)
        data = inside ? x : any_real(x)
        right = gradient(g, AutoForwardDiff(), p, Constant(data))
        for mode in (Enzyme.Forward, Enzyme.Reverse)
            with_activity = Enzyme.set_runtime_activity(mode)
            @test collect(enzyme(with_activity, g, data)) ≈ right
            strict = try
                collect(enzyme(mode, g, data))
            catch
                nothing
            end
            @test strict === nothing || strict ≈ right
        end
    end
end

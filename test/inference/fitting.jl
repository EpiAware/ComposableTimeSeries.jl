@testsnippet Fitting begin
    using ComposableTimeSeries: ARIMA, INGARCH, LocalLevelModel, observe,
        simulate, parameter_space
    using ADTypes: AutoForwardDiff
    using DistributionsInference: DistributionsInference as DI,
        distribution_to_logdensity, distribution_to_turing,
        distribution_to_wren, objective_to_distribution
    using Distributions: Exponential, Normal, Poisson, logpdf
    using GeneralisedFilters: KalmanFilter
    using LogDensityProblems: LogDensityProblems
    using Optim: Optim, LBFGS
    using StableRNGs: StableRNG
    using TransformVariables: as, dimension, transform
    import Bijectors

    # The values of `θ` that maximise `loglik(θ)`, by LBFGS over the
    # unconstrained values of the parameter transformations `t`.
    function maximise(loglik, t)
        res = Optim.optimize(
            x -> -loglik(transform(t, x)), zeros(dimension(t)), LBFGS();
            autodiff = AutoForwardDiff()
        )
        return transform(t, Optim.minimizer(res))
    end

    m = ARIMA(1, 0, 0)
    truth = (θ = Float64[], σ = 0.5, φ = [0.6])
    y = simulate(m, truth, randn(StableRNG(1), 300))
end

@testitem "Maximum likelihood on the conditional likelihood" setup = [
    Fitting,
] begin
    θ = maximise(θ -> logpdf(m(θ), y), as(parameter_space(m)))
    # The conditional likelihood from a zero history has a closed form.
    x = vcat(0.0, y[1:(end - 1)])
    φ = sum(y .* x) / sum(abs2, x)
    @test θ.φ[1] ≈ φ rtol = 1.0e-6
    @test θ.σ ≈ sqrt(sum(abs2, y .- φ .* x) / length(y)) rtol = 1.0e-6
end

@testitem "Exact maximum likelihood matches StateSpaceModels.jl" setup = [
    Fitting,
] begin
    import StateSpaceModels as SSM
    rng = StableRNG(2)
    ll = LocalLevelModel()
    θ0 = (level = (; σ = 0.3), irregular = (; σ = 0.6))
    z = simulate(ll, θ0, (level = randn(rng, 200), irregular = randn(rng, 200)))
    cov, mean = [1.0e6 0.0; 0.0 0.0], [z[1], 0.0]
    exact(θ) = logpdf(ll(θ; filter = KalmanFilter(), cov, mean), z)
    θ = maximise(exact, as(parameter_space(ll)))
    s = SSM.LocalLevel(z)
    SSM.fit!(s)
    σε, σl = sqrt.(SSM.get_constrained_values(s))
    @test θ.level.σ ≈ σl rtol = 1.0e-3
    @test θ.irregular.σ ≈ σε rtol = 1.0e-3
end

@testitem "DistributionsInference fits recover the parameters" setup = [
    Fitting,
] begin
    priors = (σ = Exponential(1), φ = Normal(0, 1))
    d = m((θ = Float64[], σ = 1.0, φ = [0.0]); priors)
    prob = distribution_to_logdensity(d, [y]; unconstrained = true)
    res = Optim.optimize(
        x -> -LogDensityProblems.logdensity(prob, x),
        DI.to_unconstrained(prob), LBFGS(); autodiff = AutoForwardDiff()
    )
    fitted = objective_to_distribution(prob, Optim.minimizer(res))
    @test fitted.θ.φ[1] ≈ 0.6 atol = 0.1
    @test fitted.θ.σ ≈ 0.5 atol = 0.1
    # An observed model of counts fits the same way.
    # A mean the optimiser pushes out of range scores as minus infinity.
    counts = observe(INGARCH(1, 1), (λ, θ) -> Poisson(λ; check_args = false))
    θc = (ω = 2.0, α = [0.3], β = [0.4])
    c = simulate(counts, θc, nothing, rand(StableRNG(3), 400))
    dc = counts(
        (ω = 1.0, α = [0.1], β = [0.1]);
        priors = (ω = Exponential(2), α = Exponential(1), β = Exponential(1))
    )
    pc = distribution_to_logdensity(dc, [c]; unconstrained = true)
    rc = Optim.optimize(
        x -> -LogDensityProblems.logdensity(pc, x),
        DI.to_unconstrained(pc), LBFGS(); autodiff = AutoForwardDiff()
    )
    θf = objective_to_distribution(pc, Optim.minimizer(rc)).θ
    @test θf.α[1] + θf.β[1] ≈ 0.7 atol = 0.15
end

@testitem "Turing and Wren models score as the log density" setup = [
    Fitting,
] begin
    import DynamicPPL
    using Wren: Wren
    priors = (σ = Exponential(1), φ = Normal(0, 1))
    d = m((θ = Float64[], σ = 1.0, φ = [0.0]); priors)
    prob = distribution_to_logdensity(d, [y])
    turing = distribution_to_turing(d, [y])
    # The log joint at σ = 0.4 and φ = [0.7], by the model's own names.
    function score(model)
        names = collect(keys(DynamicPPL.VarInfo(model)))
        return DynamicPPL.logjoint(model, Dict(names .=> [0.4, 0.7]))
    end
    @test score(turing) ≈ DI.logdensity(prob, [0.4, 0.7])
    # The model joins a larger one as a submodel.
    DynamicPPL.@model function host(inner)
        fit ~ DynamicPPL.to_submodel(inner)
        return fit
    end
    @test score(host(turing)) ≈ DI.logdensity(prob, [0.4, 0.7])
    wren = distribution_to_wren(d, [y])
    values = Wren.VarNamedTuple(
        Dict(Wren.@vn(θ) => NamedTuple{(:σ, Symbol("φ[1]"))}((0.4, 0.7)))
    )
    @test Wren.logjoint(wren, values) ≈ DI.logdensity(prob, [0.4, 0.7])
end

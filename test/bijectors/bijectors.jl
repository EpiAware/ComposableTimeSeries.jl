@testitem "A series is sampled inside a Turing model" begin
    using Bijectors: Bijectors
    using Bijectors.VectorBijectors: from_linked_vec, linked_optic_vec,
        linked_vec_length, to_linked_vec, with_logabsdet_jacobian
    using ComposableTimeSeries: AR, Covariates, Differencing, LocalLevelModel,
        RandomWalk, VAR, chain, link, observe, regress, replicate
    using Distributions: Exponential, InverseGamma, Normal, Poisson, TDist,
        logpdf
    using DynamicPPL: DynamicPPL, @model
    using ForwardDiff: ForwardDiff
    using GeneralisedFilters: KalmanFilter
    using LinearAlgebra: logabsdet
    using LogDensityProblems: LogDensityProblems
    using StableRNGs: StableRNG

    θ = (φ = [0.5], σ = 0.4)
    level = (level = (; σ = 0.3), irregular = (; σ = 0.5))
    for d in (
            AR(1)(θ; length = 5),
            AR(1)(θ; length = 5, noise = θ -> θ.σ * TDist(4)),
            link(AR(1), exp)(θ; length = 5),
            link(link(AR(1), exp), log)(θ; length = 5),
            LocalLevelModel()(
                level; length = 5, filter = KalmanFilter(),
                cov = [1.0 0.0; 0.0 0.0]
            ),
            replicate(link(AR(1), exp), 2)(θ; length = 3),
            VAR(2, 1)((φ = fill(0.2, 2, 2, 1), σ = [1.0, 2.0]); length = 3),
        )
        y = rand(StableRNG(1), d)
        z, ℓ = with_logabsdet_jacobian(to_linked_vec(d), y)
        @test z isa Vector{Float64}
        @test length(z) == linked_vec_length(d) == length(linked_optic_vec(d))
        back, ℓb = with_logabsdet_jacobian(from_linked_vec(d), z)
        @test back ≈ y
        @test ℓb ≈ -ℓ atol = 1.0e-12
        J = ForwardDiff.jacobian(v -> vec(from_linked_vec(d)(v)), z)
        @test ℓb ≈ first(logabsdet(J)) atol = 1.0e-12
    end

    @model function walk(K)
        σ ~ InverseGamma(3, 1)
        y ~ link(RandomWalk(), exp)((; σ); length = K)
    end
    m = walk(6)
    # A sampler moves over the logs of σ and of the series.
    linked = DynamicPPL.link(DynamicPPL.VarInfo(StableRNG(2), m), m)
    density = DynamicPPL.LogDensityFunction(
        m, DynamicPPL.getlogjoint_internal, linked
    )
    σ, y = 0.5, [1.1, 0.9, 1.4, 2.0, 1.7, 1.2]
    d = link(RandomWalk(), exp)((; σ))
    @test LogDensityProblems.logdensity(density, log.(vcat(σ, y))) ≈
        logpdf(InverseGamma(3, 1), σ) + logpdf(d, y) + log(σ) + sum(log, y)

    # Maps that would be wrong are errors.
    counts = observe(link(RandomWalk(), exp), (μ, θ) -> Poisson(μ))
    summed = chain(link(AR(1), exp), Differencing(1))
    @test_throws ArgumentError to_linked_vec(counts((; σ = 1.0); length = 5))
    @test_throws ArgumentError to_linked_vec(summed(θ; length = 5))
    shifted = regress(link(AR(1), exp), Covariates(1))
    @test_throws ArgumentError to_linked_vec(
        shifted((; θ..., β = ones(1, 1)); input = ones(1, 5))
    )
    @test_throws ArgumentError to_linked_vec(
        AR(1)(θ; length = 5, noise = θ -> Exponential(θ.σ))
    )
end

@testitem "ReverseDiff takes the scale of the noise of a sampled series" begin
    using Bijectors: Bijectors
    using Bijectors.VectorBijectors: from_linked_vec, with_logabsdet_jacobian
    using ComposableTimeSeries: AR, link
    using Distributions: TDist, logpdf
    using ForwardDiff: ForwardDiff
    using ReverseDiff: ReverseDiff

    model = link(AR(2), exp)
    # The ends of this noise are the scale times an infinite number.
    noise = θ -> θ.σ * TDist(5)
    z = cos.(1:20)
    function density(x)
        d = model((φ = x[1:2], σ = exp(x[3])); length = length(z), noise)
        y, lj = with_logabsdet_jacobian(from_linked_vec(d), z)
        return logpdf(d, y) + lj
    end
    x, start = [0.3, -0.2, 0.1], [0.1, 0.1, -0.5]
    expected = ForwardDiff.gradient(density, x)
    @test ReverseDiff.gradient(density, x) ≈ expected
    # A compiled tape replays at values other than those it was made from.
    tape = ReverseDiff.compile(ReverseDiff.GradientTape(density, start))
    @test ReverseDiff.gradient!(tape, x) ≈ expected
end

@testitem "HSGP approaches its kernel's covariance" begin
    using ComposableTimeSeries: HSGP, simulate, parameter_space
    using KernelFunctions: ExponentialKernel, Matern32Kernel,
        Matern52Kernel, SqExponentialKernel, kernelmatrix, with_lengthscale
    using TransformVariables: as, dimension

    n, m, ℓ, σ = 40, 200, 6.0, 1.3
    x = collect((1:n) .- (n + 1) / 2)
    # The rough exponential (Matérn 1/2) kernel converges slowest.
    kernels = (
        (SqExponentialKernel(), 1.0e-3), (ExponentialKernel(), 0.03),
        (Matern32Kernel(), 1.0e-3), (Matern52Kernel(), 1.0e-3),
    )
    for (kernel, tol) in kernels
        b = HSGP(kernel; m, n, c = 3)
        @test keys(parameter_space(b)) == (:ℓ, :σ, :β)
        @test dimension(as(parameter_space(b))) == m + 2
        # Each unit weight gives one weighted basis function, so the sum of
        # their outer products is the covariance of the path.
        unit(j) = (; ℓ, σ, β = [i == j ? 1.0 : 0.0 for i in 1:m])
        paths = [simulate(b, unit(j), nothing) for j in 1:m]
        C = sum(f * permutedims(f) for f in paths)
        K = σ^2 .* kernelmatrix(with_lengthscale(kernel, ℓ), x)
        @test maximum(abs.(C .- K)) < tol * σ^2
    end
end

@testitem "HSGP takes a spectral density" begin
    using ComposableTimeSeries: HSGP, simulate
    using KernelFunctions: Matern32Kernel

    # Matérn 3/2 over angular frequency, with k(τ) = ∫ S(ω) exp(iωτ) dω.
    angular(ω) = 2 * 3^(3 / 2) / (π * (3 + ω^2)^2)
    own = HSGP(ξ -> 2π * angular(2π * ξ); m = 20, n = 30)
    theirs = HSGP(Matern32Kernel(); m = 20, n = 30)
    θ = (ℓ = 5.0, σ = 1.3, β = [sin(j) for j in 1:20])
    @test simulate(own, θ, nothing) ≈ simulate(theirs, θ, nothing)
    @test (@inferred simulate(own, θ, nothing)) isa Vector{Float64}
    @test sprint(show, theirs) ==
        "HSGP(Matern 3/2 Kernel (metric = Distances.Euclidean(0.0)); " *
        "m = 20, n = 30)"
end

@testitem "HSGP counts score through Wren" begin
    using ComposableTimeSeries
    using ComposableTimeSeries: AR, HSGP, chain, simulate, observe, link
    using KernelFunctions: Matern32Kernel, with_lengthscale
    using Distributions: Poisson, Normal, InverseGamma, Exponential, logpdf
    using DistributionsInference: DistributionsInference as DI,
        distribution_to_logdensity, distribution_to_wren
    using Wren: Wren
    using StableRNGs: StableRNG

    n, m = 50, 20
    b = HSGP(Matern32Kernel(); m, n)
    θ = (ℓ = 8.0, σ = 1.0, β = randn(StableRNG(1), m))
    counts = observe(link(b, exp), (μ, θ) -> Poisson(μ))
    y = rand(StableRNG(2), counts(θ; length = n))
    @test length(y) == n
    μ = exp.(simulate(b, θ, nothing))
    @test logpdf(counts(θ), y) ≈ sum(logpdf.(Poisson.(μ), y))

    # The weights have standard normal priors, so a sampler draws the path.
    priors = (ℓ = InverseGamma(5, 40), σ = Exponential(1), β = Normal())
    d = counts(θ; priors)
    prob = distribution_to_logdensity(d, [y])
    wren = Wren.VecModel(distribution_to_wren(d, [y]), nothing)
    # Wren works on the unconstrained scale, where zeros put `ℓ` and `σ` at
    # one with no log Jacobian.
    @test Wren.lp(wren, zeros(m + 2)) ≈
        DI.logdensity(prob, vcat(1.0, 1.0, zeros(m)))

    scaled = with_lengthscale(Matern32Kernel(), 2.0)
    @test_throws ArgumentError HSGP(scaled; m, n)
    @test_throws ArgumentError simulate(b, θ, randn(m))
    @test_throws ArgumentError HSGP(Matern32Kernel(); m, n = 1)
    @test_throws ArgumentError chain(AR(1), b)
end

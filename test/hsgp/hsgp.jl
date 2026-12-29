@testsnippet HSGPs begin
    using ComposableTimeSeries
    using ComposableTimeSeries: _Basis, _map_basis, add, AR, chain, Covariates,
        Differencing, forecast, HSGP, link, loadings, observe, parameter_space,
        regress, replicate, simulate, StateSpaceGP, WhiteNoise
    using Distributions: Exponential, InverseGamma, logpdf, MvNormal, Normal,
        Poisson
    using StableRNGs: StableRNG
    using KernelFunctions: ExponentialKernel, kernelmatrix, Matern32Kernel,
        Matern52Kernel, SqExponentialKernel, with_lengthscale
    using GeneralisedFilters: KalmanFilter
    using ForwardDiff: ForwardDiff
    using TemporalGPs: TemporalGPs
end

@testitem "HSGP approaches its kernel's covariance" setup = [HSGPs] begin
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

@testitem "A periodic HSGP approaches its kernel's covariance" setup =
    [HSGPs] begin
    using KernelFunctions: PeriodicKernel
    n, m, σ = 40, 41, 1.3
    unit(j) = [Float64(i == j) for i in 1:m]
    covariance(b, ℓ) = sum(1:m) do j
        f = simulate(b, (; ℓ, σ, β = unit(j)), nothing)
        f * f'
    end
    for period in (7, 12, 1461 // 40), ℓ in (0.2, 0.5, 2.0, 50.0)
        b = HSGP(PeriodicKernel(); m, n, period)
        K = σ^2 .* kernelmatrix(
            PeriodicKernel(; r = [ℓ]), (1:n) ./ Float64(period)
        )
        @test covariance(b, ℓ) ≈ K rtol = 1.0e-6
    end
    b = HSGP(PeriodicKernel(); m = 9, n = 30, period = 7, ahead = 4)
    θ = (ℓ = 0.8, σ = 1.3, β = cos.(1:9))
    path = @inferred simulate(b, θ, nothing)
    @test path[1:23] ≈ path[8:30]
    @test forecast(b(θ), path, 4) ≈ path[3:6]
    @test sprint(show, b) ==
        "HSGP(PeriodicKernel(); m = 9, n = 30, period = 7, ahead = 4)"
    @test HSGP(PeriodicKernel(); m = 9, n = 30, period = 7, ahead = 4).basis ===
        b.basis
    single = simulate(b, (ℓ = 0.8f0, σ = 1.3f0, β = Float32.(θ.β)), nothing)
    @test eltype(single) == Float32 && single ≈ path

    # Each series can have its own length scale.
    two = replicate(HSGP(PeriodicKernel(); m = 9, n = 30, period = 7), 2)
    paths = simulate(two, (; ℓ = [0.8, 2.0], σ = 1.3, β = [θ.β θ.β]'), nothing)
    @test paths[1, :] ≈ path
    @test paths[2, :] ≈ simulate(b, (; θ..., ℓ = 2.0), nothing)
    @test simulate(chain(b, Differencing(1)), θ, nothing) ≈ cumsum(path)

    @test_throws "unit length scale" HSGP(
        PeriodicKernel(; r = [2.0]); m, n, period = 7
    )
    @test_throws "has to be positive" HSGP(PeriodicKernel(); m, n, period = 0)
end

@testitem "The weights of a periodic HSGP hold for any length scale" setup =
    [HSGPs] begin
    # The same recursion from far above, in high precision.
    function exact(J, ℓ)
        a = inv(4 * ℓ^2)
        r, tail, ratios = zero(a), zero(a), fill(zero(a), J)
        for j in 2000:-1:1
            r = inv(2j / a + r)
            tail = r * (1 + tail)
            j <= J && (ratios[j] = r)
        end
        return sqrt.([1; 2 .* cumprod(ratios)] ./ (1 + 2tail))
    end
    weights = ComposableTimeSeries._harmonic_weights
    slope(f, ℓ) = ForwardDiff.derivative(f, ℓ)
    @test eltype(weights(3, 0.5f0)) == Float32
    for J in (1, 3, 10, 40), ℓ in (0.05, 0.1, 0.3, 1.0, 10.0, 1000.0)
        @test weights(J, ℓ) ≈ exact(J, big(ℓ)) rtol = 1.0e-10
        @test slope(ℓ -> weights(J, ℓ), ℓ) ≈
            slope(ℓ -> exact(J, ℓ), big(ℓ)) rtol = 1.0e-8
    end
    # Shorter ones, which a sampler can try, are close, and the weights fall
    # smoothly towards zero.
    for J in (1, 3, 10)
        for ℓ in (0.01, 0.02, 0.03)
            @test weights(J, ℓ) ≈ exact(J, big(ℓ)) rtol = 0.02
        end
        logs = -12:0.05:-3
        path = stack(x -> weights(J, exp(x)), logs)
        @test all(isfinite, path) && all(>(0), diff(path; dims = 2))
        slopes = stack(x -> slope(x -> log.(weights(J, exp(x))), x), logs)
        @test all(x -> 0 < x < 1, slopes)
        @test maximum(abs, diff(slopes; dims = 2)) < 0.1
        # At a tiny `ℓ` each weight but the first is `(8ℓ^2 / π)^(1 / 4)`.
        @test weights(J, 1.0e-6)[2:end] ≈ fill((8.0e-12 / π)^(1 / 4), J) rtol =
            1.0e-3
    end
end

@testitem "HSGP takes a spectral density" setup = [HSGPs] begin
    # Matérn 3/2 over angular frequency, with k(τ) = ∫ S(ω) exp(iωτ) dω.
    angular(ω) = 2 * 3^(3 / 2) / (π * (3 + ω^2)^2)
    own = HSGP(ξ -> 2π * angular(2π * ξ); m = 20, n = 30)
    theirs = HSGP(Matern32Kernel(); m = 20, n = 30)
    θ = (ℓ = 5.0, σ = 1.3, β = [sin(j) for j in 1:20])
    @test simulate(own, θ, nothing) ≈ simulate(theirs, θ, nothing)
    @test (@inferred simulate(own, θ, nothing)) isa Vector{Float64}
    @test sprint(show, theirs) ==
        "HSGP(Matern32Kernel(); m = 20, n = 30)"
end

@testitem "HSGP gradients hold at a long length scale" setup = [HSGPs] begin
    # The density rounds to zero at the higher frequencies.
    own(ξ) = sqrt(2π) * exp(-2π^2 * ξ^2)
    @test own(60 * 20 / (4 * 1.5 * 49 / 2)) == 0
    for density in (SqExponentialKernel(), own)
        b = HSGP(density; m = 20, n = 50)
        f(ℓ) = sum(simulate(b, (; ℓ, σ = 1.0, β = ones(20)), nothing))
        h = 1.0e-4
        @test ForwardDiff.derivative(f, 60.0) ≈
            (f(60 + h) - f(60 - h)) / 2h rtol = 1.0e-6
    end
    negative = HSGP(ξ -> -1.0; m = 3, n = 5)
    @test_throws DomainError simulate(
        negative, (ℓ = 1.0, σ = 1.0, β = ones(3)), nothing
    )
end

@testitem "HSGP counts score through Wren" setup = [HSGPs] begin
    using DistributionsInference: DistributionsInference as DI,
        to_logdensity, to_wren
    using Wren: Wren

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
    prob = to_logdensity(d, [y])
    wren = Wren.VecModel(to_wren(d, [y]), nothing)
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

@testitem "HSGP forecasts approach the exact Gaussian process" setup = [
    HSGPs,
] begin
    using LinearAlgebra: I, Symmetric

    n, h, m, ℓ, σ, τ = 40, 20, 150, 8.0, 1.2, 0.4
    K = σ^2 .* kernelmatrix(
        with_lengthscale(Matern32Kernel(), ℓ), collect(1.0:(n + h))
    )
    seen, ahead = 1:n, (n + 1):(n + h)
    y = rand(StableRNG(1), MvNormal(Symmetric(K[seen, seen] + τ^2 * I)))
    # The mean and covariance of the steps ahead given noisy steps before.
    function condition(K₁₁, K₂₁, K₂₂)
        G = K₂₁ / (K₁₁ + τ^2 * I)
        return G * y, K₂₂ - G * permutedims(K₂₁)
    end
    exact, V = condition(K[seen, seen], K[ahead, seen], K[ahead, ahead])

    # The path is linear in the weights, so unit weights give the covariances.
    gp = HSGP(Matern32Kernel(); m, n, ahead = h, c = 3)
    unit(i, k) = [i == j ? 1.0 : 0.0 for j in 1:k]
    weighted(j) = gp((; ℓ, σ, β = unit(j, m)))
    A = stack(simulate(gp, weighted(j).θ, nothing) for j in 1:m)
    B = stack(forecast(weighted(j), A[:, j], h) for j in 1:m)
    μ, W = condition(A * A', B * A', B * B')
    for t in (1, 2, 5, 10, 20)
        @test μ[t] ≈ exact[t] atol = 0.01
        @test W[t, t] ≈ V[t, t] rtol = 0.01
    end

    # The Kalman forecast is the exact one, and linear in its draws.
    exact_gp = StateSpaceGP(Matern32Kernel())
    θ = (gp = (; σ, ℓ), noise = (; σ = τ))
    d = add(gp = exact_gp, noise = WhiteNoise())(θ; filter = KalmanFilter())
    zero_draws = zeros(3, h)
    centre = forecast(d, y, zero_draws)
    steps = stack(
        forecast(d, y, reshape(unit(i, 3h), 3, h)) .- centre for i in 1:(3h)
    )
    starts = stack(
        forecast(d, y, zero_draws; ε0 = unit(i, 3)) .- centre for i in 1:3
    )
    @test centre ≈ exact
    @test steps * steps' + starts * starts' ≈ V + τ^2 * I
end

@testitem "HSGP forecasts continue through the verbs" setup = [HSGPs] begin
    using ComposableRecurrences: Resume

    n, h, m = 30, 10, 12
    gp = HSGP(Matern32Kernel(); m, n, ahead = h)
    θ = (ℓ = 8.0, σ = 0.5, β = randn(StableRNG(1), m))
    # A model of all the steps, on the same basis.
    whole = HSGP(Matern32Kernel(); m, n = n + h)
    path = simulate(whole, θ, nothing)
    @test simulate(gp, θ, nothing) ≈ path[1:n]
    @test forecast(gp(θ), path[1:n], h) ≈ path[(n + 1):end]
    @test forecast(gp(θ), path[1:n], 3) ≈ path[(n + 1):(n + 3)]
    (; state) = simulate(gp, θ, nothing; record = Resume())
    @test simulate(gp, θ, 4; history = state) ≈ path[(n + 1):(n + 4)]

    summed = chain(gp, Differencing(1))
    @test forecast(summed(θ), cumsum(path[1:n]), h) ≈ cumsum(path)[(n + 1):end]
    u = rand(StableRNG(2), n + h)
    for wrap in (b -> link(b, exp), b -> link(chain(b, Differencing(1)), exp))
        counts = observe(wrap(gp), (μ, θ) -> Poisson(5μ))
        all = simulate(
            observe(wrap(whole), (μ, θ) -> Poisson(5μ)), θ, nothing, u
        )
        d = counts(θ)
        @test forecast(d, all[1:n], h, u[(n + 1):end]) == all[(n + 1):end]
        @test length(forecast(StableRNG(3), d, all[1:n], h)) == h
    end

    obs(μ, θ) = Poisson(5exp(μ))
    both = observe(add(gp = gp, ar = AR(1)), obs)
    θ₂ = (gp = θ, ar = (φ = [0.6], σ = 0.2))
    ε = randn(StableRNG(4), n + h)
    all = simulate(
        observe(add(gp = whole, ar = AR(1)), obs), θ₂,
        (gp = nothing, ar = ε), u
    )
    d = both(θ₂; latent = (gp = nothing, ar = ε[1:n]))
    @test forecast(
        d, all[1:n], (gp = h, ar = ε[(n + 1):end]), u[(n + 1):end]
    ) == all[(n + 1):end]
    @test length(forecast(StableRNG(5), d, all[1:n], h)) == h

    @test sprint(show, gp) ==
        "HSGP(Matern32Kernel(); m = 12, n = 30, ahead = 10)"

    # The error says how far to extend the model.
    @test_throws "`ahead = 11`" forecast(gp(θ), path[1:n], 11)
    @test_throws "`ahead = 1`" forecast(whole(θ), path, 1)
    @test_throws DimensionMismatch forecast(gp(θ), path[1:5], h)
    @test_throws ArgumentError HSGP(Matern32Kernel(); m, n, ahead = -1)
end

@testitem "Replicated HSGPs have a row of weights each" setup = [HSGPs] begin
    using DistributionsInference: DistributionsInference as DI,
        to_logdensity
    using TransformVariables: as, dimension

    n, m, s = 30, 12, 3
    gp = HSGP(Matern32Kernel(); m, n, ahead = 5)
    β = randn(StableRNG(1), s, m)
    θ = (ℓ = 8.0, σ = 0.5, β = β)
    alone(i, ℓ = 8.0, σ = 0.5) = (; ℓ, σ, β = β[i, :])
    rows(f) = stack(f, 1:s; dims = 1)
    many = replicate(gp, s)
    @test dimension(as(parameter_space(many))) == 2 + s * m
    @test (@inferred simulate(many, θ, nothing)) ≈
        rows(i -> simulate(gp, alone(i), nothing))
    ℓ, σ = [8.0, 3.0, 20.0], [1.0, 2.0, 0.5]
    @test simulate(many, (; ℓ, σ, β), nothing) ≈
        rows(i -> simulate(gp, alone(i, ℓ[i], σ[i]), nothing))

    summed = chain(gp, Differencing(1))
    path = simulate(replicate(summed, s), θ, nothing)
    @test path ≈ rows(i -> simulate(summed, alone(i), nothing))
    @test forecast(replicate(summed, s)(θ), path, 5) ≈
        rows(i -> forecast(summed(alone(i)), path[i, :], 5))

    obs(μ, θ) = Poisson(μ)
    counts = observe(link(many, exp), obs)
    y = rand(StableRNG(2), counts(θ; length = n))
    @test size(y) == (s, n)
    one = observe(link(gp, exp), obs)
    @test logpdf(counts(θ), y) ≈
        sum(i -> logpdf(one(alone(i)), y[i, :]), 1:s)
    priors = (ℓ = InverseGamma(5, 40), σ = Exponential(1), β = Normal())
    prob = to_logdensity(counts(θ; priors), [y])
    x = vcat(8.0, 0.5, vec(β))
    @test DI.logdensity(prob, x) ≈
        logpdf(counts(θ), y) + logpdf(priors.ℓ, 8.0) + logpdf(priors.σ, 0.5) +
        sum(logpdf.(Normal(), β))

    # Series with their own length scale and magnitude take a prior each.
    θ₂ = (; ℓ, σ, β)
    own = (; priors..., ℓ = [InverseGamma(5, k) for k in (40, 15, 90)])
    prob = to_logdensity(counts(θ₂; priors = own), [y])
    @test DI.logdensity(prob, vcat(ℓ, σ, vec(β))) ≈
        logpdf(counts(θ₂), y) + sum(logpdf.(own.ℓ, ℓ)) +
        sum(logpdf.(own.σ, σ)) + sum(logpdf.(Normal(), β))

    @test_throws DimensionMismatch simulate(many, alone(1), nothing)
    @test_throws DimensionMismatch simulate(gp, θ, nothing)
    @test_throws DimensionMismatch simulate(
        many, (; ℓ = ones(2), σ, β), nothing
    )
end

@testitem "Differencing after an HSGP sums the path" setup = [HSGPs] begin
    using ComposableRecurrences: Resume

    m, n, h = 6, 20, 5
    gp = HSGP(Matern32Kernel(); m, n, ahead = h)
    θ = (ℓ = 5.0, σ = 1.3, β = randn(StableRNG(1), m))
    f = simulate(gp, θ, n + h)
    for d in (Differencing(1), Differencing(2), Differencing(1; period = 4))
        start = randn(StableRNG(2), d.d * d.period)
        for history in (nothing, start)
            whole = simulate(d, (;), nothing; input = f, history)
            model = chain(gp, d)
            hs = (nothing, history)
            @test (@inferred simulate(model, θ, nothing; history = hs)) ≈
                whole[1:n]
            (; y, state) =
                simulate(model, θ, nothing; history = hs, record = Resume())
            @test y ≈ whole[1:n]
            @test simulate(model, θ, h; history = state) ≈ whole[(n + 1):end]
            # The blocks after the differencing run on the sum.
            longer = link(chain(gp, d, Differencing(1)), exp)
            @test simulate(
                longer, θ, nothing;
                history = ((nothing, history, nothing), nothing)
            ) ≈ exp.(cumsum(whole[1:n]))
        end
    end
    @test simulate(chain(gp, Differencing(1)), θ, nothing) ≈ cumsum(f[1:n])

    rows = (; θ..., β = randn(StableRNG(3), 2, m))
    walks = replicate(chain(gp, Differencing(1)), 2)
    @test simulate(walks, rows, nothing) ≈
        cumsum(simulate(replicate(gp, 2), rows, nothing); dims = 2)
    @test_throws DimensionMismatch simulate(
        chain(gp, Differencing(1)), θ, nothing; history = (nothing, zeros(2))
    )
    d = observe(chain(gp, Differencing(1)), (μ, θ) -> Normal(μ, 1))(θ)
    y = cumsum(f)
    @test forecast(d, y[1:n], h, fill(0.5, h)) ≈ y[(n + 1):end]
end

@testitem "Which models store the basis of an HSGP" setup = [HSGPs] begin
    holds(::Type{<:_Basis}) = true
    holds(T::DataType) = !ismutabletype(T) && any(holds, fieldtypes(T))
    stores(model) = holds(typeof(model))
    gp = HSGP(Matern32Kernel(); m = 5, n = 20)
    # Functions that capture a real number.
    density(c) = ξ -> c * exp(-ξ^2)
    noisy(c) = (μ, θ) -> Normal(μ, c)
    @test stores(gp)
    @test !stores(HSGP(density(2.0); m = 5, n = 20))
    # A real number anywhere in a model stops every block in it from storing.
    summed = chain(gp, Differencing(1))
    wraps = (
        identity, b -> replicate(b, 2), b -> add(gp = b, ar = AR(1)),
        b -> regress(add(gp = b, ar = AR(1)), Covariates(2)),
        b -> loadings(replicate(b, 2), 2, 3),
    )
    for wrap in wraps, block in (gp, summed)
        model = wrap(block)
        @test stores(model)
        @test stores(observe(model, (μ, θ) -> Normal(μ, 1)))
        @test !stores(observe(model, noisy(2.0)))
    end

    # Inside a gradient an exact boundary factor is fixed, and a float may vary.
    inside(c) = ForwardDiff.derivative(1.0) do x
        block = HSGP(Matern32Kernel(); m = 5, n = 20, c = c(x))
        @test stores(block) == (c(x) isa Union{Integer, Rational})
        x
    end
    foreach(inside, (x -> 3 // 2, x -> 2, x -> 1.5x))

    # The path is the same with either, and for a chain in a chain.
    θ = (ℓ = 6.0, σ = 0.5, β = randn(StableRNG(1), 5))
    path = simulate(summed, θ, nothing)
    @test path ≈ cumsum(simulate(gp, θ, nothing))
    for c in (3 // 2, 1.5)
        same = HSGP(Matern32Kernel(); m = 5, n = 20, c)
        @test simulate(same, θ, nothing) == simulate(gp, θ, nothing)
    end
    @test simulate(_map_basis(b -> b.grid, summed), θ, nothing) ≈ path
    twice = chain(gp, Differencing(1), Differencing(1))
    @test simulate(twice, θ, nothing) ≈ cumsum(path)
    @test simulate(chain(summed, Differencing(1)), θ, nothing) ≈ cumsum(path)
end

@testitem "The gradient of an HSGP follows its boundary factor" setup = [
    HSGPs,
] begin
    # Against finite differences, as a basis taken as fixed misleads ForwardDiff
    # too.
    central(f, x, h) = (f(x + h) - f(x - h)) / 2h
    gradient(f, x) = ForwardDiff.gradient(f, x)
    function differences(f, x)
        along(i) = t -> f([j == i ? t : x[j] for j in eachindex(x)])
        return [central(along(i), x[i], 1.0e-5) for i in eachindex(x)]
    end
    β = randn(StableRNG(5), 6)
    kernel = Matern32Kernel()
    models = (
        c -> HSGP(kernel; m = 6, n = 15, c),
        c -> HSGP(kernel; m = 6, n = 15, ahead = 5, c),
        c -> chain(HSGP(kernel; m = 6, n = 15, c), Differencing(1)),
        c -> link(chain(HSGP(kernel; m = 6, n = 15, c), Differencing(1)), exp),
        c -> HSGP(ξ -> c * exp(-ξ^2); m = 6, n = 15, c),
    )
    # From a length scale below one step to one past the series.
    for model in models, ℓ in (0.3, 4.0, 200.0)
        path(c, ℓ, σ, β) = sum(sin, simulate(model(c), (; ℓ, σ, β), nothing))
        alone(x) = path(x[1], ℓ, 0.5, β)
        @test gradient(alone, [1.6]) ≈ differences(alone, [1.6]) rtol = 1.0e-5
        together(x) = path(x[1], x[2], x[3], x[4:end])
        x = [1.6, ℓ, 0.5, β...]
        @test gradient(together, x) ≈ differences(together, x) rtol = 1.0e-5
    end
    walk(c) = chain(HSGP(kernel; m = 3, n = 15, c), Differencing(1))
    rows(c) = replicate(walk(c), 2)
    θ(ℓ) = (; ℓ, σ = 0.5, β = reshape(β, 2, 3))
    both(x) = sum(
        sin, simulate(rows(x[1]), θ(x[2]), nothing)
    )
    x = [1.6, 4.0]
    @test gradient(both, x) ≈ differences(both, x) rtol = 1.0e-5
end

@testitem "An HSGP keeps the number type of its weights" setup = [HSGPs] begin
    using Adapt: adapt

    own(ξ) = sqrt(2π) * exp(-2π^2 * ξ^2)
    kernels = (
        SqExponentialKernel(), ExponentialKernel(), Matern32Kernel(),
        Matern52Kernel(), own,
    )
    β = randn(StableRNG(1), 2, 5)
    for kernel in kernels, wrap in (identity, b -> chain(b, Differencing(1)))
        gp = wrap(HSGP(kernel; m = 5, n = 20))
        for (model, β) in ((gp, β[1, :]), (replicate(gp, 2), β))
            θ = (; ℓ = 6.0, σ = 0.5, β)
            single = (; ℓ = 6.0f0, σ = 0.5f0, β = Float32.(β))
            path = @inferred simulate(model, single, nothing)
            @test eltype(path) == Float32
            @test path ≈ simulate(model, θ, nothing)
            @test simulate(adapt(Array{Float32}, model), single, nothing) ==
                path
        end
        # The numbers inside a dual number are `Float32` too.
        kernel === own && continue
        slope = ForwardDiff.derivative(6.0f0) do ℓ
            sum(simulate(gp, (; ℓ, σ = 0.5f0, β = Float32.(β[1, :])), nothing))
        end
        @test slope isa Float32
    end

    # `adapt` moves the basis inside any model.
    gp = HSGP(Matern32Kernel(); m = 5, n = 20)
    wraps = (
        b -> link(b, exp), b -> add(gp = b, ar = AR(1)),
        b -> regress(add(gp = b, ar = AR(1)), Covariates(2)),
        b -> loadings(replicate(b, 2), 2, 3),
        b -> observe(b, (μ, θ) -> Normal(μ, 1)),
    )
    bases(x) = x isa _Basis ? [x] :
        isstructtype(typeof(x)) && !(x isa AbstractArray) ?
        reduce(vcat, map(i -> bases(getfield(x, i)), 1:nfields(x)); init = []) :
        []
    for wrap in wraps
        @test eltype(only(bases(wrap(gp))).values) == Float64
        moved = adapt(Array{Float32}, wrap(gp))
        @test eltype(only(bases(moved)).values) == Float32
    end
end

@testitem "A basis asked for again is kept" setup = [HSGPs] begin
    using ComposableTimeSeries: _BASES, _SUMMED_BASES
    gp(n; c = 3 // 2) = HSGP(Matern32Kernel(); m = 4, n, c)
    @test gp(21).basis === gp(21).basis
    @test gp(21).basis === HSGP(SqExponentialKernel(); m = 4, n = 21).basis
    @test gp(21).basis !== gp(22).basis
    @test gp(21; c = 2).basis !== gp(21).basis
    walk(n, d) = chain(gp(n), d)
    summed(model) = first(model.blocks).basis
    again = summed(walk(21, Differencing(1)))
    @test summed(walk(21, Differencing(1))) === again
    @test summed(walk(21, Differencing(1))) !==
        summed(walk(21, Differencing(1; period = 2)))

    # However many are asked for, a few are kept.
    for n in 10:60
        walk(n, Differencing(1))
        @test length(_BASES.entries) <= _BASES.limit
        @test length(_SUMMED_BASES.entries) <= _SUMMED_BASES.limit
    end
    θ = (ℓ = 6.0, σ = 0.5, β = randn(StableRNG(1), 4))
    paths = map(10:60) do n
        Threads.@spawn simulate(walk(n, Differencing(1)), θ, nothing)
    end
    @test fetch.(paths) ==
        [simulate(walk(n, Differencing(1)), θ, nothing) for n in 10:60]
end

@testitem "HSGPs can be added" setup = [HSGPs] begin
    using Distributions: quantile
    slow = HSGP(SqExponentialKernel(); m = 4, n = 9, ahead = 3)
    fast = chain(
        HSGP(Matern32Kernel(); m = 3, n = 9, ahead = 3), Differencing(1)
    )
    both = add(; slow, fast)
    θ = (
        slow = (ℓ = 6.0, σ = 1.0, β = [1.0, 0.2, -0.3, 0.4]),
        fast = (ℓ = 2.0, σ = 0.5, β = [0.3, -0.2, 0.1]),
    )
    path = simulate(both, θ, nothing)
    @test path == simulate(slow, θ.slow, nothing) .+
        simulate(fast, θ.fast, nothing)
    @test rand(both(θ; length = 9)) == path

    counts = observe(both, (μ, θ) -> Poisson(exp(μ)))(θ; length = 9)
    y = rand(StableRNG(1), counts)
    @test logpdf(counts, y) ≈ sum(logpdf.(Poisson.(exp.(path)), y))
    u = [0.2, 0.5, 0.9]
    longer = HSGP(SqExponentialKernel(); m = 4, n = 12)
    walk = chain(HSGP(Matern32Kernel(); m = 3, n = 12), Differencing(1))
    ahead = simulate(add(slow = longer, fast = walk), θ, nothing)[10:12]
    @test forecast(counts, y, 3, u) == quantile.(Poisson.(exp.(ahead)), u)
    @test_throws "no entry `fast`" simulate(both, θ, (; slow = nothing))
end

@testitem "The shortest length scale sets the size of an HSGP" setup =
    [HSGPs] begin
    using KernelFunctions: PeriodicKernel
    count(b) = length(b.basis.frequencies)
    n, shortest, σ = 60, 6, 1.0
    L = 1.5 * (n - 1) / 2
    for (kernel, rule) in (
            (SqExponentialKernel(), 1.75), (Matern52Kernel(), 2.65),
            (Matern32Kernel(), 3.42),
        )
        b = HSGP(kernel; n, shortest)
        @test count(b) == ceil(Int, rule * L / shortest)
        m = count(b)
        # The covariance is close to that of the kernel at this length scale,
        # and at longer ones.
        for ℓ in (6.0, 9.0)
            basis = reduce(
                hcat,
                simulate(b, (; ℓ, σ, β = float.(1:m .== j)), nothing) for
                    j in 1:m
            )
            exact = [kernel(s / ℓ, t / ℓ) for s in 1:n, t in 1:n]
            @test maximum(abs, basis * basis' .- exact) < 0.05
        end
        # Steps ahead need more.
        @test count(HSGP(kernel; n, shortest, ahead = 60)) > m
    end
    season = HSGP(PeriodicKernel(); n, shortest = 0.5, period = 7)
    @test count(season) == 2 * 4 + 1

    kernel = Matern32Kernel()
    @test_throws "`shortest`" HSGP(kernel; n)
    @test_throws "not both" HSGP(kernel; n, m = 3, shortest)
    @test_throws "has to be positive" HSGP(kernel; n, shortest = 0)
    @test_throws "give an HSGP `m`" HSGP(ExponentialKernel(); n, shortest)
    @test_throws "give an HSGP `m`" HSGP(ξ -> 1.0; n, shortest)
end

@testsnippet PartialAutocorrelations begin
    using ComposableTimeSeries: AR, MA, ARIMA, parameter_space, simulate
    using TransformVariables: as, transform, transform_and_logjac, inverse,
        dimension
    using ForwardDiff: ForwardDiff
    using LinearAlgebra: eigvals, logabsdet
    using StableRNGs: StableRNG

    # The Durbin-Levinson recursion by an in-place loop over a matrix.
    function durbin_levinson_loop(r)
        p = length(r)
        Φ = zeros(p, p)
        for k in 1:p
            Φ[k, k] = r[k]
            for j in 1:(k - 1)
                Φ[k, j] = Φ[k - 1, j] - r[k] * Φ[k - 1, k - j]
            end
        end
        return p == 0 ? Float64[] : Φ[p, 1:p]
    end
    # The largest root modulus of 1 - Σ c_l z^l inverted: the companion's
    # spectral radius, below one for a stationary autoregression.
    function spectral_radius(c)
        p = length(c)
        C = [i == 1 ? c[j] : (i == j + 1 ? 1.0 : 0.0) for i in 1:p, j in 1:p]
        return maximum(abs, eigvals(C))
    end
end

@testitem "Stationary AR coefficients" setup = [PartialAutocorrelations] begin
    rng = StableRNG(211)
    for p in (0, 1, 2, 5)
        b = AR(p; stationary = true, noise = false)
        t = as(parameter_space(b))
        x = 2 .* randn(rng, p)
        φ = transform(t, x).φ
        @test φ ≈ durbin_levinson_loop(tanh.(x))
        p > 0 && @test spectral_radius(φ) < 1
        @test inverse(t, (; φ)) ≈ x
        _, ℓ = transform_and_logjac(t, x)
        J = ForwardDiff.jacobian(z -> transform(t, z).φ, x)
        @test ℓ ≈ (p == 0 ? 0.0 : first(logabsdet(J)))
    end
    @test keys(parameter_space(AR(2; stationary = true))) == (:φ, :σ)
    @test_throws ArgumentError inverse(
        as(parameter_space(AR(1; stationary = true, noise = false))),
        (φ = [1.5],)
    )
end

@testitem "Invertible MA coefficients" setup = [PartialAutocorrelations] begin
    rng = StableRNG(212)
    b = MA(3; invertible = true, noise = false)
    t = as(parameter_space(b))
    x = 2 .* randn(rng, 3)
    θ = transform(t, x).θ
    @test θ ≈ -durbin_levinson_loop(tanh.(x))
    @test spectral_radius(-θ) < 1
    @test inverse(t, (; θ)) ≈ x
    _, ℓ = transform_and_logjac(t, x)
    @test ℓ ≈ first(logabsdet(ForwardDiff.jacobian(z -> transform(t, z).θ, x)))
    @test keys(parameter_space(MA(1; invertible = true))) == (:θ, :σ)
end

@testitem "The log Jacobian holds where tanh rounds to one" setup = [
    PartialAutocorrelations,
] begin
    for b in (
            AR(3; stationary = true, noise = false),
            MA(3; invertible = true, noise = false),
        )
        t = as(parameter_space(b))
        ℓ(x) = last(transform_and_logjac(t, x))
        for x in ([19.0, -0.3, 25.0], [-400.0, 1.0, 0.2])
            @test ℓ(x) ≈ Float64(ℓ(big.(x)))
            @test ForwardDiff.gradient(ℓ, x) ≈
                Float64.(ForwardDiff.gradient(ℓ, big.(x)))
        end
    end
    t = as(parameter_space(AR(1; stationary = true, noise = false)))
    ℓ(x) = last(transform_and_logjac(t, [x]))
    # log(1 - tanh(x)^2) tends to 2 log(2) - 2x.
    @test ℓ(30.0) ≈ 2 * log(2) - 60
    @test ForwardDiff.derivative(ℓ, 30.0) ≈ -2
end

@testitem "Constrained coefficients run as the unbounded ones" setup =
    [PartialAutocorrelations] begin
    rng = StableRNG(213)
    x = randn(rng, 3)
    θ = transform(as(parameter_space(AR(2; stationary = true))), x)
    ε = randn(rng, 30)
    @test simulate(AR(2; stationary = true), θ, ε) == simulate(AR(2), θ, ε)
    @inferred parameter_space(AR(2; stationary = true))
    @inferred parameter_space(MA(2; invertible = true, noise = false))
end

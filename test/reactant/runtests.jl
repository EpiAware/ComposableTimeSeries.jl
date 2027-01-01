# Models with Enzyme under Reactant, on their own and in a Wren model, against
# Enzyme on its own.
#
# This has its own environment and is not part of `Pkg.test`, as Reactant is
# large. Run it from the repository root:
#
#   julia --project=test/reactant -e 'using Pkg; Pkg.instantiate()'
#   julia --project=test/reactant test/reactant/runtests.jl
#
# `scenarios.jl` beside this file runs the scenarios of the AD tests.
#
# Set `REACTANT_BACKEND=gpu` to run on a GPU in place of the CPU.

using ADFixtures: Matern32Kernel
using ADFixtures.Wren, ADFixtures.Wren.Dists
using ADTypes: AutoEnzyme, AutoReactant
using ComposableTimeSeries: AR, ARIMA, Differencing, HSGP, LocalTrend, Mean,
    chain, innovations, link, observe, parameter_space, replicate, simulate
using Distributions: logpdf
using Enzyme: Enzyme
using LinearAlgebra: I
using Reactant: Reactant
using StableRNGs: StableRNG
using Test
using TransformVariables: as, transform

Reactant.set_default_backend(get(ENV, "REACTANT_BACKEND", "cpu"))

# A Gaussian process on the daily changes of each series, with the mean of each
# series as a parameter.
@wren function walk(changes, series, m, days)
    σ ~ LogNormal(-3.0, 0.5)
    ℓ ~ LogNormal(3.0, 0.3)
    @iid β ~ Normal(0.0, 1.0) size = (series, m)
    steps = simulate(changes, (; ℓ, σ, β), nothing)
    centre = vec(sum(steps; dims = 2)) ./ days
    level ~ MvNormalScale(0.7 .+ centre, 0.05 * I)
    start = level .- centre
    return hcat(start, start .+ steps)
end
@wren function observed(path, y)
    x = (path ~ path)
    y ~ MvNormalScale(vec(x), 0.1 * I)
end

@testset "A Gaussian process walk over $series series" for series in (1, 4)
    m, days = 45, 120
    gp = HSGP(Matern32Kernel(); m, n = days - 1, c = 2.589)
    changes = replicate(chain(gp, Differencing(1)), series)
    rng = StableRNG(1)
    y = 0.1 .* randn(rng, series * days)
    model = observed(walk(changes, series, m, days), y)
    enzyme = AutoEnzyme(mode = Enzyme.Reverse)
    plain = VecModel(model, enzyme)
    traced = VecModel(model, AutoReactant(enzyme))
    x = 0.1 .* randn(rng, length(vector_parameters(plain)))
    value, gradient = lp_and_grad(plain, x)
    traced_value, traced_gradient = lp_and_grad(traced, x)
    @test Float64(traced_value) ≈ value
    @test Array(traced_gradient) ≈ gradient
end

# A parameter that is one number is a traced number, with no value to check
# while Reactant compiles.
normal(θ) = Wren.Dists.Normal(0, θ.σ)
poisson(λ, θ) = Wren.Dists.Poisson(λ)
values(model, x) = transform(as(parameter_space(model)), x)
path(x, model, ε) = sum(abs2, simulate(model, values(model, x), ε))
density(x, model, y) = logpdf(model(values(model, x)), y)
density_of(x, model, y) = logpdf(model(values(model, x); noise = normal), y)
score(x, model, y, ε) = logpdf(model(values(model, x); latent = ε), y)

@testset "Parameters of one number: $name" for (name, f, n, data...) in (
        (
            "simulate", path, 4, AR(3; stationary = true),
            0.2 .* sin.(1:8),
        ),
        ("two states", path, 2, LocalTrend(), 0.2 .* sin.((1:2) .+ (1:8)')),
        ("default noise", density, 4, ARIMA(1, 1, 1; mean = true), sin.(1:8)),
        ("given noise", density_of, 2, AR(1), sin.(1:8)),
        (
            "a link", density, 3, link(chain(AR(1), Mean()), exp),
            exp.(sin.(1:8)),
        ),
        (
            "observations", score, 2, observe(link(AR(1), exp), poisson),
            [1, 2, 3, 2, 1, 0], 0.2 .* sin.(1:6),
        ),
    )
    x = 0.1 .* (1:n)
    traced = Reactant.to_rarray(collect(x))
    gradient(f, x) = Enzyme.gradient(Enzyme.Reverse, f, x)[1]
    on_device(x) = Reactant.@allowscalar f(x, data...)
    value = Reactant.@compile on_device(traced)
    slope = Reactant.@compile gradient(on_device, traced)
    @test Reactant.to_number(value(traced)) ≈ f(x, data...)
    constants = map(Enzyme.Const, data)
    @test Array(slope(on_device, traced)) ≈
        Enzyme.gradient(Enzyme.Reverse, f, collect(x), constants...)[1]
end

# A program cannot stop at a bad value, so it gives `NaN` where a model that is
# not compiled is an error.
@testset "A bad value gives NaN" begin
    ε = 0.2 .* sin.(1:8)
    θ(σ) = (; φ = [0.5], σ)
    one, linked = AR(1), link(AR(1), exp)
    two = replicate(one, 2)
    each(y) = sum(innovations(linked, θ(0.3), y))
    @test_throws DomainError simulate(one, θ(-0.3), ε)
    @test_throws DomainError simulate(two, θ([0.3, -0.3]), [ε ε]')
    @test_throws DomainError each(ε)
    @test logpdf(linked(θ(0.3)), ε) == -Inf
    traced = Reactant.to_rarray
    number = Reactant.ConcreteRNumber
    @test all(
        isnan, Array(
            Reactant.@jit simulate(one, θ(number(-0.3)), traced(ε))
        )
    )
    both = Reactant.@jit simulate(
        two, θ(traced([0.3, -0.3])), traced([ε ε]')
    )
    @test all(isnan, Array(both))
    @test isnan(Reactant.to_number(Reactant.@jit each(traced(ε))))
    score(y) = logpdf(linked(θ(0.3)), y)
    @test Reactant.to_number(Reactant.@jit score(traced(ε))) == -Inf
end

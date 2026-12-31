@testsnippet Splines begin
    using ComposableTimeSeries
    using ComposableTimeSeries: Differencing, RandomWalk, Spline, WhiteNoise,
        chain, link, observe, parameter_space, replicate, simulate
    using Distributions: Poisson, logpdf
    using StableRNGs: StableRNG

    # The curve with coefficients `c`, and its basis functions as columns.
    curve(b, c) = simulate(b, (;), nothing; input = c)
    basis(b, K) = reduce(hcat, [curve(b, float.(1:K .== k)) for k in 1:K])
end

@testitem "A spline is the B-spline of its knots" setup = [Splines] begin
    # A cubic without knots is a Bernstein polynomial.
    x = (0:9) ./ 9
    B = basis(Spline(10; knots = Float64[]), 4)
    for k in 0:3
        @test B[:, k + 1] ≈ binomial(3, k) .* x .^ k .* (1 .- x) .^ (3 - k)
    end
    # A straight line between the coefficients at the knots.
    c = [1.0, 3.0, 2.0, 2.5]
    @test curve(Spline(10; every = 3, degree = 1), c) ≈
        [1, 5 / 3, 7 / 3, 3, 8 / 3, 7 / 3, 2, 13 / 6, 14 / 6, 2.5]
    # From `scipy.interpolate.BSpline.design_matrix` of SciPy 1.18.1, with the
    # ends `degree + 1` times among the knots.
    B = basis(Spline(8; knots = [3, 6], degree = 2), 5)
    @test B[[2, 5, 7], :] ≈ [
        0.25 0.65 0.1 0 0; 0 1 / 15 2 / 3 4 / 15 0; 0 0 0.1 0.65 0.25
    ]
    B = basis(Spline(12; knots = [4, 5.5, 9]), 7)
    @test B[[2, 6, 11], :] ≈ [
        0.2962963 0.52263374 0.1718107 0.00925926 0 0 0
        0 0 0.19285714 0.67747253 0.12882502 0.00084531 0
        0 0 0 0.00641026 0.12245233 0.57484111 0.2962963
    ] rtol = 1.0e-7
end

@testitem "Any spline starts at its first coefficient and sums to one" setup =
    [Splines] begin
    for degree in 0:4, options in (
                (; every = 7), (; every = 40),
                (; knots = [3.5, 10, 10.25, 28]),
            )
        b = Spline(30; options..., degree)
        K = ComposableTimeSeries._input_steps(b, 30)
        B = basis(b, K)
        @test all(sum(B; dims = 2) .≈ 1) && all(>=(0), B)
        @test B[1, 1] ≈ 1
        # With knots of the user's own it ends at the last coefficient.
        haskey(options, :knots) && @test B[30, K] ≈ 1
        # Each step reads `degree + 1` coefficients in a row.
        @test all(count(>(0), row) <= degree + 1 for row in eachrow(B))
        # A polynomial of the degree is reproduced, here a straight line.
        degree == 0 && continue
        c = B \ (1.0:30)
        @test B * c ≈ 1:30
    end
end

@testitem "A spline can start before its steps and end after" setup =
    [Splines] begin
    # Two steps before the first and three after the last.
    c = [1.0, 3.0, 2.0, 2.5, 0.5, 1.5]
    for degree in 0:3
        whole = Spline(14; knots = [5, 9][1:(2 - (degree == 3))], degree)
        K = ComposableTimeSeries._input_steps(whole, 14)
        stop = degree == 0 ? 15 : 14
        part = Spline(
            9; knots = [1; [5, 9][1:(2 - (degree == 3))]; stop] .- 2, degree
        )
        @test curve(part, c[1:K]) ≈ curve(whole, c[1:K])[3:11]
    end
    # Knots at the first and last steps, and others beyond them.
    c = randn(StableRNG(1), 15)
    for degree in 0:3
        knots = [0, 1, 8, 15, 20, 21, 22, 24]
        # With degree 0 a curve ends at the step after its last.
        n = degree == 0 ? 24 : 25
        longer = Spline(n; knots = knots .+ 1, degree)
        K = ComposableTimeSeries._input_steps(longer, n)
        part = Spline(20; knots, degree)
        @test ComposableTimeSeries._input_steps(part, 20) == K
        @test curve(part, c[1:K]) ≈ curve(longer, c[1:K])[2:21]
        # A knot at an end is where the curve starts or ends already.
        stop = degree == 0 ? 21 : 20
        @test Spline(20; knots = [1, 8, stop], degree).basis.values ==
            Spline(20; knots = [8], degree).basis.values
    end
    @test sprint(show, Spline(9; knots = [0, 1, 4, 9, 10])) ==
        "Spline(9; knots = [0.0, 1.0, 4.0, 9.0, 10.0])"
    b = Spline(9; knots = [-1, 3, 12])
    @test Spline(9; knots = [-1, 3, 12]).basis === b.basis
    @test sprint(show, b) == "Spline(9; knots = [-1.0, 3.0, 12.0])"
end

@testitem "The end of a spline with a gap is like the rest of it" setup =
    [Splines] begin
    coefficients(b, n) = ComposableTimeSeries._input_steps(b, n)
    # At a knot, and part of the way through the last gap.
    for degree in 0:3, n in (29, 30, 33, 36)
        b, longer = Spline(n; every = 7, degree), Spline(50; every = 7, degree)
        K = coefficients(b, n)
        @test K == cld(degree == 0 ? n : n - 1, 7) + degree
        # More steps leave the earlier ones as they are.
        c = randn(StableRNG(n), coefficients(longer, 50))
        @test curve(b, c[1:K]) ≈ curve(longer, c)[1:n]
    end
    # The weights of a cubic at a knot, and one step past it.
    x = 1 / 7
    ahead = [(1 - x)^3, 3x^3 - 6x^2 + 4, -3x^3 + 3x^2 + 3x + 1, x^3] ./ 6
    B = basis(Spline(29; every = 7), 7)
    @test B[29, 5:7] ≈ [1, 4, 1] ./ 6
    B = basis(Spline(30; every = 7), 8)
    @test B[30, 5:8] ≈ ahead
end

@testitem "Degree zero holds a value for each week" setup = [Splines] begin
    weekly = chain(RandomWalk(), Spline(17; every = 7, degree = 0))
    ε = [0.5, -1.0, 2.0]
    path = cumsum(0.3 .* ε)
    @test simulate(weekly, (; σ = 0.3), ε) ≈ path[cld.(1:17, 7)]
    # A last week of one day has a value of its own.
    @test simulate(
        chain(RandomWalk(), Spline(15; every = 7, degree = 0)), (; σ = 0.3), ε
    ) ≈ path[cld.(1:15, 7)]
end

@testitem "A spline follows the blocks before it" setup = [Splines] begin
    b = Spline(20; every = 5)
    model = chain(RandomWalk(), b)
    ε, θ = randn(StableRNG(1), 7), (; σ = 0.4)
    path = curve(b, cumsum(0.4 .* ε))
    @test (@inferred simulate(model, θ, ε)) ≈ path
    @test parameter_space(model) == parameter_space(RandomWalk())
    @test simulate(chain(RandomWalk(), b, Differencing(1)), θ, ε) ≈ cumsum(path)
    @test simulate(link(model, exp), θ, ε) ≈ exp.(path)
    both = [ε'; reverse(ε)']
    @test simulate(replicate(model, 2), θ, both)[2, :] ≈
        simulate(model, θ, reverse(ε))
    @test eltype(simulate(model, (; σ = 0.4f0), Float32.(ε))) == Float32
    # A draw takes one number for each coefficient.
    @test length(rand(StableRNG(2), model(θ; length = 20))) == 20
    @test size(rand(StableRNG(2), replicate(model, 2)(θ; length = 20))) ==
        (2, 20)
    counts = observe(link(model, exp), (μ, θ) -> Poisson(μ))
    y = rand(StableRNG(3), Poisson(2), 20)
    @test logpdf(counts(θ; latent = ε), y) ≈
        sum(logpdf.(Poisson.(exp.(path)), y))
    @test Spline(20; every = 5).basis === b.basis
    @test sprint(show, model) == "chain(RandomWalk(), Spline(20; every = 5))"
    @test sprint(show, Spline(20; knots = [6, 11, 16])) ==
        "Spline(20; knots = [6.0, 11.0, 16.0])"
end

@testitem "A spline says what is wrong" setup = [Splines] begin
    @test_throws "either `every` or `knots`" Spline(9)
    @test_throws "either `every` or `knots`" Spline(9; every = 3, knots = [4])
    @test_throws "at least two steps" Spline(1; every = 3)
    @test_throws "at least one step" Spline(9; every = 0)
    @test_throws "cannot be negative" Spline(9; every = 3, degree = -1)
    @test_throws "have to increase" Spline(9; knots = [4, 4])
    model, θ = chain(RandomWalk(), Spline(9; every = 4)), (; σ = 1.0)
    @test_throws "has 5 coefficients" simulate(model, θ, ones(9))
    @test_throws "covers 9 steps, and not 10" rand(model(θ; length = 10))
    @test_throws "no inverse" logpdf(model(θ; length = 9), ones(9))
end

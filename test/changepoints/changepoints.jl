@testsnippet Switches begin
    using ComposableTimeSeries
    using ComposableTimeSeries: Changepoints, Differencing, RandomWalk,
        WhiteNoise, chain, link, observe, parameter_space, replicate, simulate
    using Distributions: Poisson, logpdf
    using StableRNGs: StableRNG
    using TransformVariables: as, dimension

    # The series from the values it holds.
    held(b, delay, x) = simulate(b, (; delay), nothing; input = x)
    # The weights that put the change of each window at one step.
    at(every, steps) = [Float64(i == s) for i in 1:every, s in steps]
end

@testitem "Changepoints are those of EpiSewer" setup = [Switches] begin
    using ForwardDiff: gradient
    # Values and gradients of `soft_changepoint` in EpiSewer, run in Stan with
    # its steepness of 4.
    delay = [0.1 0.7 0.05; 0.2 0.1 0.05; 0.3 0.1 0.8; 0.4 0.1 0.1]
    cases = [
        (
            tolerance = 0.05, x = [0.2, 1.0, -0.5, 0.7],
            y = [
                0.2, 0.2, 0.2, 0.28, 0.44, 0.68, 1.0, 0.5499727612787784,
                0.09799214472271445, -0.35, -0.5, -0.4399993168490038,
                -0.3799999980212924, 0.58, 0.7,
            ],
            dx = [
                0.42775298237254256, 0.9284062080945468, -0.9774939244126187,
                1.5570222132910292,
            ],
            ddelay = [
                -3.1897482586623016 2.3330340808616907 1.8293786982158795
                -2.584306262415959 2.3324277622441754 2.473274698959811
                -0.33252315413285694 2.316016956414653 1.9690742350223844
                0.5255892789750313 1.4999853098260552 0.7803454081885401
            ],
        ),
        # Two values that are equal.
        (
            tolerance = 0.05, x = [0.2, 1.0, 1.0, 0.7],
            y = [
                0.2, 0.2, 0.2, 0.28, 0.44, 0.68, 1.0, 1.0, 1.0, 1.0, 1.0,
                0.9849999984393552, 0.9699999995053231, 0.73, 0.7,
            ],
            dx = [
                0.42775298237254256, 0.4499577817037632, -0.499045800697439,
                1.5570225159666329,
            ],
            ddelay = [
                -1.0705245355501762 -1.5484103242695875e-8 -0.45734677951906927
                -0.46508253930383364 -1.5484103242695875e-8 -0.618318674739953
                0.30205688042667717 4.936364196026979e-9 -0.4922685587555963
                0.5255892789750313 0.0 -0.1950863520471351
            ],
        ),
        # Two that differ by less than the tolerance.
        (
            tolerance = 0.05, x = [0.2, 1.0, 1.04, 0.98],
            y = [
                0.2, 0.2, 0.2, 0.28, 0.44, 0.68, 1.0, 1.028103207868004,
                1.0322159143863352, 1.036, 1.04, 1.0369999998552326,
                1.0339999999301972, 0.986, 0.98,
            ],
            dx = [
                0.42775298237254256, 0.4085539581908749, -0.457641971530041,
                1.5570225103121236,
            ],
            ddelay = [
                -1.071157336436777 -0.002397723515124163 -0.0914693577350389
                -0.46571534019043453 -0.04386967373445862 -0.12366373465793765
                0.30178755989229705 -0.061760452102728076 -0.09845371175111928
                0.5255892789750313 -0.039999608262028086 -0.03901727040942704
            ],
        ),
        # Another tolerance.
        (
            tolerance = 0.3, x = [0.2, 1.0, 1.25, 0.7],
            y = [
                0.2, 0.2, 0.2, 0.28, 0.44, 0.68, 1.0, 1.1760133721557,
                1.2016766984899268, 1.225, 1.25, 1.2224999974689925,
                1.194999999093263, 0.755, 0.7,
            ],
            dx = [
                0.42775298237254256, 0.3815348085067454, -0.4306228278018632,
                1.5570225162680753,
            ],
            ddelay = [
                -1.076688574807957 -0.008544423295722803 -0.8384690999642352
                -0.47124657856161445 -0.2731018799700356 -1.1335842370215505
                0.2998106977176346 -0.38600282031242894 -0.902492357718593
                0.5255892789750313 -0.2499975516376759 -0.3576583120864143
            ],
        ),
    ]
    w = sin.(1:15)
    for (; tolerance, x, y, dx, ddelay) in cases
        b = Changepoints(15; every = 4, min_distance = 3, tolerance)
        @test held(b, delay, x) ≈ y
        @test gradient(x -> sum(w .* held(b, delay, x)), x) ≈ dx
        # Only relative weights matter here, so the gradient has no part that
        # scales a column.
        relative = ddelay .- sum(delay .* ddelay; dims = 1)
        @test gradient(d -> sum(w .* held(b, d, x)), delay) ≈ relative
    end
end

@testitem "A value holds until its change" setup = [Switches] begin
    b = Changepoints(10; every = 4, min_distance = 3)
    # The windows are steps 3 to 6 and 7 to 10.
    @test held(b, at(4, [2, 4]), [1.0, 2.0, 5.0]) ≈
        [1, 1, 1, 2, 2, 2, 2, 2, 2, 5]
    # The second change waits until three steps after the first.
    @test held(b, at(4, [4, 1]), [1.0, 2.0, 5.0]) ≈
        [1, 1, 1, 1, 1, 2, 2, 2, 5, 5]
    free = Changepoints(10; every = 4, min_distance = 1)
    @test held(free, at(4, [4, 1]), [1.0, 2.0, 5.0]) ≈
        [1, 1, 1, 1, 1, 2, 5, 5, 5, 5]
    # Only the relative sizes of the weights matter.
    delay = exp.(randn(StableRNG(1), 4, 2))
    x = [1.0, 2.0, 5.0]
    @test held(b, 3 .* delay, x) ≈ held(b, delay, x)
    # The last step of a window has the value after the change.
    @test held(b, delay, x)[[2, 6, 10]] ≈ x
    for n in 5:8
        @test held(Changepoints(n; every = 4), ones(4, 1), [1.0, 2.0])[
            1:(n - 4),
        ] == ones(n - 4)
    end
end

@testitem "Changepoints are the same for any kind of array" setup =
    [Switches] begin
    using ForwardDiff: gradient
    # An `Array` takes the loops, and a view the broadcasts of a device array.
    spread = exp.(randn(StableRNG(1), 5, 4))
    # Changes at the first step of a window and at the last, next to each other.
    edges = at(5, [5, 1, 5, 1]) .+ 1.0e-3
    x = randn(StableRNG(2), 3, 5)
    x[:, 3] .= x[:, 2] .+ 0.01
    w = randn(StableRNG(3), 3, 23)
    for min_distance in (1, 3, 5), delay in (spread, edges)
        b = Changepoints(23; every = 5, min_distance)
        loops = held(b, delay, x)
        @test held(b, view(delay, :, :), x) ≈ loops
        @test loops[2, :] ≈ held(b, delay, x[2, :])
        total(d, x) = sum(w .* held(b, d, x))
        @test gradient(d -> total(view(d, :, :), x), delay) ≈
            gradient(d -> total(d, x), delay)
        @test gradient(x -> total(view(delay, :, :), x), x) ≈
            gradient(x -> total(delay, x), x)
    end
end

@testitem "Changepoints follow the blocks before them" setup =
    [Switches] begin
    b = Changepoints(20; every = 6, min_distance = 4)
    model = chain(RandomWalk(), b)
    delay = exp.(randn(StableRNG(1), 6, 3))
    ε, θ = randn(StableRNG(2), 4), (; σ = 0.4, delay)
    path = held(b, delay, cumsum(0.4 .* ε))
    @test (@inferred simulate(model, θ, ε)) ≈ path
    @test dimension(as(parameter_space(model))) == 1 + 18
    # A scale for each change.
    shrunk = chain(WhiteNoise(), Differencing(1), b)
    σ = [0.3, 0.0, 0.0, 2.0]
    @test simulate(shrunk, (; σ, delay), ε) ≈
        held(b, delay, cumsum(σ .* ε))
    @test simulate(chain(RandomWalk(), b, Differencing(1)), θ, ε) ≈
        cumsum(path)
    @test simulate(link(model, exp), θ, ε) ≈ exp.(path)
    both = [ε'; reverse(ε)']
    @test simulate(replicate(model, 2), θ, both) ≈
        [path'; simulate(model, θ, reverse(ε))']
    single = simulate(
        model, (; σ = 0.4f0, delay = Float32.(delay)), Float32.(ε)
    )
    @test eltype(single) == Float32 && single ≈ path
    @test size(rand(StableRNG(2), replicate(model, 2)(θ; length = 20))) ==
        (2, 20)
    counts = observe(link(model, exp), (μ, θ) -> Poisson(μ))
    y = rand(StableRNG(3), Poisson(2), 20)
    @test logpdf(counts(θ; latent = ε), y) ≈
        sum(logpdf.(Poisson.(exp.(path)), y))
    @test sprint(show, model) ==
        "chain(RandomWalk(), Changepoints(20; every = 6, min_distance = 4))"
    @test sprint(show, Changepoints(20)) == "Changepoints(20)"
end

@testitem "Changepoints say what is wrong" setup = [Switches] begin
    @test_throws "more than one window of 14" Changepoints(14)
    @test_throws "at least one step" Changepoints(9; every = 0)
    @test_throws "from 1 step to `every`" Changepoints(
        9; every = 5, min_distance = 6
    )
    @test_throws "has to be positive" Changepoints(
        20; every = 9, sharpness = 0
    )
    @test_throws "tolerance has to be positive" Changepoints(20; tolerance = 0)
    model = chain(RandomWalk(), Changepoints(9; every = 4, min_distance = 2))
    θ = (; σ = 1.0, delay = ones(4, 2))
    @test_throws "a row for each of the 4 steps" simulate(
        model, (; σ = 1.0, delay = ones(2, 4)), ones(3)
    )
    @test_throws "join 3 values" simulate(model, θ, ones(9))
    @test_throws "cover 9 steps, and not 10" rand(model(θ; length = 10))
    @test_throws "no inverse" logpdf(model(θ; length = 9), ones(9))
end

@testitem "The timing prior is that of EpiSewer" begin
    using ComposableTimeSeries: Changepoints, changepoint_timing
    # The weights of the first window and of a later one, from
    # `changepoint_dirichlet_prior` in EpiSewer with an exact root.
    cases = [
        (
            every = 5, min_distance = 3, concentration = 1,
            first = [
                1.6471742742959432, 0.5927641291816964, 0.5201231930447205,
                0.5927641291816967, 1.647174274295943,
            ],
            later = [
                2.0589149458444855, 0.4410850541555144, 0.2600615965223602,
                0.5927641291816967, 1.647174274295943,
            ],
        ),
        (
            every = 5, min_distance = 3, concentration = 0.5,
            first = [
                0.7037134182451072, 0.37717347121385947, 0.33822622108206624,
                0.37717347121385925, 0.7037134182451077,
            ],
            later = [
                0.9639574874030568, 0.2860425125969436, 0.16911311054103415,
                0.37717347121385775, 0.7037134182451077,
            ],
        ),
        (
            every = 7, min_distance = 6, concentration = 0.1,
            first = [
                0.11269400449491153, 0.09901596877496854, 0.09280470467261918,
                0.09097064411500205, 0.09280470467261898, 0.09901596877496803,
                0.11269400449491174,
            ],
            later = [
                0.34999999999999976, 0.10691282108863483, 0.055338461117434845,
                0.03434064406949993, 0.023530854118711957,
                0.017183215110805658, 0.11269400449491318,
            ],
        ),
    ]
    for (; every, min_distance, concentration, first, later) in cases
        b = Changepoints(3every + 1; every, min_distance)
        prior = changepoint_timing(b; concentration)
        @test size(prior) == (every, 3)
        @test [d.alpha for d in prior.dists] ≈ [first, later, later]
    end
end

@testitem "A change can come at any step with the same chance" setup =
    [Switches] begin
    using ComposableTimeSeries: changepoint_timing
    b = Changepoints(16; every = 5, min_distance = 3)
    prior = changepoint_timing(b; concentration = 0.5)
    rng, draws = StableRNG(1), 20_000
    counts = zeros(5, 3)
    for _ in 1:draws
        y = held(b, rand(rng, prior), [0.0, 1.0, 2.0, 3.0])
        for w in 1:3
            steps = (1 + 5 * (w - 1)) .+ (1:5)
            counts[findfirst(i -> y[i] >= w - 0.5, steps), w] += 1
        end
    end
    @test all(x -> isapprox(x, 0.2; atol = 0.015), counts ./ draws)
end

@testitem "Every step has a timing weight" begin
    using ComposableTimeSeries: Changepoints, changepoint_timing
    # A column for each window.
    function weights(every, min_distance, concentration = 1)
        b = Changepoints(3every + 1; every, min_distance)
        prior = changepoint_timing(b; concentration)
        return stack(d.alpha for d in prior.dists)
    end
    for every in (1, 2, 7, 28), min_distance in unique((1, every)),
            concentration in (0.01, 1, 20)
        α = weights(every, min_distance, concentration)
        @test size(α) == (every, 3)
        @test all(>(0), α)
        @test vec(sum(α; dims = 1)) ≈ fill(every * concentration, 3)
    end
    # The rule cannot hold for a gap of a whole window.
    @test weights(7, 7) == weights(7, 6)
    @test_throws "has to be positive" weights(7, 1, 0)
end

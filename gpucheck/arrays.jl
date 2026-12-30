# Splines, changepoints, sums and gradient times on a CUDA GPU, against the CPU.
using ComposableTimeSeries, Adapt
using ComposableTimeSeries: AR, ARIMA, Changepoints, Differencing, HSGP, RandomWalk,
    Spline, WhiteNoise, add, build, chain, link, replicate, simulate
using DifferentiationInterface: DifferentiationInterface, gradient
using ADTypes: AutoEnzyme, AutoMooncake
using KernelFunctions: Matern32Kernel
using Random: Xoshiro
import Enzyme, Mooncake
const JL = get(ENV, "ARRAY", "CuArray") == "JLArray"
if JL
    using JLArrays; const Device = JLArray; JLArrays.allowscalar(false)
else
    using CUDA; const Device = CuArray; CUDA.allowscalar(false)
    CUDA.versioninfo()
end
# Neither takes a JLArray.
const MODES = JL ? () : (
        "Mooncake" => AutoMooncake(),
        "Enzyme" => AutoEnzyme(;
            mode = Enzyme.Reverse, function_annotation = Enzyme.Const
        ),
    )
if JL
    wait_for(x) = x
else
    wait_for(x) = (CUDA.synchronize(); x)
end
function report(name, f)
    text = try
        f()
    catch e
        "ERROR " * first(replace(sprint(showerror, e), "\n" => " "), 300)
    end
    println(rpad(name, 60), text)
    return flush(stdout)
end
same(x, host) = isapprox(x, host; rtol = 1.0e-5) ? "ok" :
    "WRONG by up to $(maximum(abs, x .- host))"

rng, n = Xoshiro(1), 120
spline = chain(RandomWalk(), Spline(n; every = 10))
jumps = chain(RandomWalk(), Changepoints(n; every = 14))
sum_first = link(add(walk = RandomWalk(), noise = WhiteNoise()), exp)
gp = HSGP(Matern32Kernel(); m = 45, n)
delay(x) = exp.(x)
# Each model as a function of one array, as the parameters of a fit would be:
# the draws, the weights of the Gaussian process or, for `delay`, the timing.
draws(k) = S -> S == 1 ? 0.1 .* randn(rng, k) : 0.1 .* randn(rng, S, k)
timing = randn(rng, 14, (n - 1) ÷ 14)
models = (
    ("AR(1)", AR(1), D -> (; φ = [0.5], σ = 0.7), draws(n), true),
    ("spline", spline, D -> (; σ = 0.4), draws(15), true),
    ("changepoints", jumps, D -> (; σ = 0.4, delay = delay(timing)),
        draws((n - 1) ÷ 14 + 1), true),
    ("HSGP", gp, D -> (; ℓ = 21.0, σ = 0.2), draws(45), false),
)
function run(model, θ, x, D, noise)
    full = noise ? θ(D) : merge(θ(D), (; β = x))
    operators = adapt(D, build(model, full))
    return simulate(model, full, noise ? x : nothing; operators)
end
best(f, k = 100) = minimum(_ -> (@elapsed wait_for(f())), 1:k)
for (name, one, θ, make, noise) in models, S in (1, 100, 1000)
    model = S == 1 ? one : replicate(one, S)
    x = make(S)
    dx = Device(x)
    f(x, D) = run(model, θ, x, D, noise)
    loss(x, D) = sum(abs2, f(x, D))
    report("$name, $S series, value", () -> same(Array(f(dx, Device)), f(x, Array)))
    host = gradient(x -> loss(x, Array), AutoMooncake(), x)
    for (b, ad) in MODES
        report(
            "$name, $S series, $b gradient",
            () -> same(Array(gradient(x -> loss(x, Device), ad, dx)), host)
        )
    end
    report("$name, $S series, µs: value CPU, value device", () -> begin
        t = best.((() -> f(x, Array), () -> f(dx, Device)))
        join(round.(1.0e6 .* t; digits = 1), ", ")
    end)
    # A prepared gradient, as a sampler uses.
    for (b, ad) in MODES
        report("$name, $S series, µs: $b gradient CPU, device", () -> begin
            t = map(((x, Array), (dx, Device))) do (x, D)
                g(x) = loss(x, D)
                prep = DifferentiationInterface.prepare_gradient(g, ad, x)
                best(() -> gradient(g, prep, ad, x))
            end
            join(round.(1.0e6 .* t; digits = 1), ", ")
        end)
    end
end
# A chain that starts with a sum takes draws under the names of its blocks.
let θ = (walk = (; σ = 0.1), noise = (; σ = 0.2))
    x = 0.1 .* randn(rng, n)
    y(x, D) = simulate(
        sum_first, θ, (walk = x, noise = 2 .* x);
        operators = adapt(D, build(sum_first, θ))
    )
    report("exp of a sum, value", () -> same(Array(y(Device(x), Device)), y(x, Array)))
    host = gradient(x -> sum(abs2, y(x, Array)), AutoMooncake(), x)
    for (b, ad) in MODES
        report(
            "exp of a sum, $b gradient", () -> same(
                Array(gradient(x -> sum(abs2, y(x, Device)), ad, Device(x))), host
            )
        )
    end
end
# The timing of the changepoints as the parameters.
let x = 0.1 .* randn(rng, 200, (n - 1) ÷ 14 + 1), model = replicate(jumps, 200)
    function y(t, D)
        θ = (; σ = 0.4, delay = delay(t))
        return simulate(model, θ, D(x); operators = adapt(D, build(model, θ)))
    end
    report("changepoint timing, value", () -> same(Array(y(Device(timing), Device)), y(timing, Array)))
    host = gradient(t -> sum(abs2, y(t, Array)), AutoMooncake(), timing)
    for (b, ad) in MODES
        report(
            "changepoint timing, $b gradient", () -> same(
                Array(gradient(t -> sum(abs2, y(t, Device)), ad, Device(timing))), host
            )
        )
    end
end
# The example of the docs page on GPUs, with 50,000 draws.
let model = replicate(ARIMA(1, 1, 1), 500), θ = (θ = [0.3], σ = 0.7, φ = [0.5])
    z = randn(rng, 500, 100)
    y = simulate(model, θ, randn(rng, 500, 100))
    function logposterior(z, D)
        path = simulate(model, θ, z; operators = adapt(D, build(model, θ)))
        return -(sum(abs2, z) + sum(abs2, D(y) .- path)) / 2
    end
    host = gradient(z -> logposterior(z, Array), AutoMooncake(), z)
    for (b, ad) in MODES
        report(
            "docs example, $b gradient", () -> same(
                Array(gradient(z -> logposterior(z, Device), ad, Device(z))), host
            )
        )
    end
end

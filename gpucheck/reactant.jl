# Models that Reactant compiles, on a GPU against plain Julia on the CPU.
using ComposableTimeSeries, Enzyme, Reactant
using ComposableTimeSeries: AR, ARIMA, Changepoints, HSGP, RandomWalk, Spline,
    chain, link, replicate, simulate
using Distributions: logpdf
using KernelFunctions: Matern32Kernel
using Random: Xoshiro
Reactant.set_default_backend(get(ENV, "REACTANT_BACKEND", "gpu"))
println("devices: ", Reactant.devices())
same(x, host) = isapprox(x, host; rtol = 1.0e-8) ? "ok" :
    "WRONG by up to $(maximum(abs, x .- host))"
rng, n = Xoshiro(1), 120
walk(σ, z, model) = sum(abs2, simulate(model, (; σ), z))
const timing = exp.(randn(rng, 14, (n - 1) ÷ 14))
jumps(σ, z, model) = sum(abs2, simulate(model, (; σ, delay = timing), z))
gp(σ, β, model) = sum(abs2, simulate(model, (; ℓ = 21.0, σ, β), nothing))
arima(σ, y, model) = logpdf(model((θ = [0.3], σ, φ = [0.5])), y)
draws(S, k) = S == 1 ? 0.1 .* randn(rng, k) : 0.1 .* randn(rng, S, k)
cases = (
    ("AR(1) by simulate", (σ, z, m) -> sum(abs2, simulate(m, (; φ = [0.5], σ), z)),
        AR(1), n),
    ("ARIMA(1, 1, 1) by logpdf", arima, ARIMA(1, 1, 1), n),
    ("spline", walk, chain(RandomWalk(), Spline(n; every = 10)), 15),
    ("changepoints", jumps, chain(RandomWalk(), Changepoints(n; every = 14)),
        (n - 1) ÷ 14 + 1),
    ("HSGP", gp, HSGP(Matern32Kernel(); m = 45, n), 45),
)
# The timing of the changepoints is known, which plain Enzyme needs this for.
const HOST = set_runtime_activity(Reverse)
best(f, k = 100) = round(1.0e6 * minimum(_ -> (@elapsed f()), 1:k); digits = 1)
for (name, f, one, k) in cases, S in (1, 100, 1000)
    model = S == 1 ? one : replicate(one, S)
    σ, x = 0.7, draws(S, k)
    text = try
        loss(σ, x) = f(σ, x, model)
        slope(σ, x) = Enzyme.gradient(Reverse, loss, σ, x)
        σr, xr = ConcreteRNumber(σ), Reactant.to_rarray(x)
        value = @compile loss(σr, xr)
        compiled = @compile slope(σr, xr)
        dσ, dx = compiled(σr, xr)
        hσ, hx = Enzyme.gradient(HOST, f, σ, x, Const(model))
        time = best(() -> Reactant.synchronize(compiled(σr, xr)))
        host = best(() -> Enzyme.gradient(HOST, f, σ, x, Const(model)))
        "value $(same(Reactant.to_number(value(σr, xr)), f(σ, x, model))), " *
            "gradient $(same(Reactant.to_number(dσ), hσ)) and " *
            "$(same(Array(dx), hx)), µs: plain CPU $host, compiled $time"
    catch e
        "ERROR " * first(replace(sprint(showerror, e), "\n" => " "), 300)
    end
    println(rpad("$name, $S series", 40), text)
    flush(stdout)
end

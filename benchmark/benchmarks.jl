# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Benchmark suite definition. Build a BenchmarkTools `BenchmarkGroup` named
# `SUITE`; the managed `run.jl` / `compare.jl` consume it. Put AD-gradient
# benchmarks under the `"AD gradients"` group so the comparison comment folds
# them into a compact per-(scenario x backend) matrix. Edit freely.

using BenchmarkTools
using ComposableTimeSeries

# One second per benchmark, matching the pull request workflow. benchpkg runs
# this script for every revision and has no flag for the budget, and an
# untuned run otherwise defaults to five seconds per benchmark.
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 1

const SUITE = BenchmarkGroup()

# `benchmark-history.yaml` sets `BENCHMARK_TIER` to the tier it is timing:
# empty for the default tier, or a `benchmark_history_tiers` name on its daily
# schedule. Read it here to add a grid too slow for every push, e.g.
#   const FULL = get(ENV, "BENCHMARK_TIER", "") == "full"

# A Gaussian process summed over the steps for a number of series, as
# the model written with this package and as the matrix product by hand. The
# package should take no longer.
using ComposableTimeSeries: Differencing, HSGP, build, chain, replicate,
    simulate
using KernelFunctions: Matern32Kernel
import DifferentiationInterface as DI
using Random: Xoshiro

const WALK_GP = HSGP(Matern32Kernel(); m = 45, n = 119, c = 2.589)
const WALK_BASIS = let m = 45, L = 2.589 * 118 / 2
    basis = [sin(π * j * (t - 60 + L) / 2L) / sqrt(L) for j in 1:m, t in 1:119]
    cumsum(basis; dims = 2)
end

function walk_parameters(x, series)
    return (;
        ℓ = exp(x[1]), σ = exp(x[2]),
        β = reshape(x[3:end], series, size(WALK_BASIS, 1)),
    )
end
function walk_by_hand(θ, basis)
    return (θ.β .* build(WALK_GP, θ).forward') * basis
end

const WALKS = NamedTuple[]
SUITE["Evaluation"] = BenchmarkGroup()
for series in (1, 4, 50)
    model = replicate(chain(WALK_GP, Differencing(1)), series)
    x = vcat(2.0, 0.1, 0.3 .* randn(Xoshiro(1), series * size(WALK_BASIS, 1)))
    θ = walk_parameters(x, series)
    basis = WALK_BASIS
    simulate(model, θ, nothing) ≈ walk_by_hand(θ, basis) ||
        error("the model and the product by hand differ")
    name = "HSGP walk, $series series"
    SUITE["Evaluation"][name] = BenchmarkGroup()
    SUITE["Evaluation"][name]["package"] =
        @benchmarkable simulate($model, $θ, nothing)
    SUITE["Evaluation"][name]["by hand"] =
        @benchmarkable walk_by_hand($θ, $basis)
    package(x) = sum(abs2, simulate(model, walk_parameters(x, series), nothing))
    # An argument, as Enzyme refuses a function that holds an array.
    by_hand(x, basis) =
        sum(abs2, walk_by_hand(walk_parameters(x, series), basis))
    push!(
        WALKS, (name = "$name, package", f = package, x = x, contexts = ()),
        (
            name = "$name, by hand", f = by_hand, x = x,
            contexts = (DI.Constant(basis),),
        )
    )
end

# The AD gradient grid, read from the package-owned `test/ADFixtures`
# registry: declare a scenario or a broken pair there, not here.
using ADFixtures
using EpiAwarePackageTools: ad_excluded_scenarios

let grad = BenchmarkGroup()
    # The benchmark workflows give each backend its own runner and
    # name it here, so the other backends are never prepared.
    only = get(ENV, "BENCHMARK_AD_BACKEND", "")
    # The history workflow sets this when it reads only the group
    # names, so each gradient gets a placeholder and none is prepared.
    list_only = get(ENV, "BENCHMARK_LIST_ONLY", "") == "true"
    for entry in ADFixtures.backends()
        isempty(only) || entry.name == only || continue
        excluded = ad_excluded_scenarios(ADFixtures, entry.name)
        for scen in vcat(ADFixtures.scenarios(), WALKS)
            scen.name in excluded && continue
            if list_only
                haskey(grad, scen.name) ||
                    (grad[scen.name] = BenchmarkGroup())
                grad[scen.name][entry.name] = @benchmarkable nothing
                continue
            end
            # A pair that fails to prepare and is not declared broken
            # or skipped must stop the run, not drop out of the grid.
            prep = try
                DI.prepare_gradient(
                    scen.f, entry.backend, scen.x, scen.contexts...
                )
            catch err
                error(
                    "gradient preparation failed for ", scen.name,
                    " on ", entry.name, "; declare it broken or ",
                    "skipped in test/ADFixtures with its reason. ",
                    sprint(showerror, err)
                )
            end
            haskey(grad, scen.name) ||
                (grad[scen.name] = BenchmarkGroup())
            grad[scen.name][entry.name] = @benchmarkable DI.gradient(
                $(scen.f), $prep, $(entry.backend), $(scen.x),
                $(scen.contexts)...
            )
        end
    end
    SUITE["AD gradients"] = grad
end

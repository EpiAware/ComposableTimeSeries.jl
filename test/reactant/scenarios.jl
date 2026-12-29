# The scenarios of the AD tests under Reactant, against Enzyme alone.
#
#   julia --project=test/reactant test/reactant/scenarios.jl [NAME...]
#
# With names, only the scenarios that contain one of them run. All of them take
# about 40 minutes.
#
# `ADFixtures.backend_broken_scenarios()["Reactant"]` lists those that do not
# run, each with the cause. They have to stop with an error, so that Reactant
# never gives a wrong number and one that starts to work is noticed.

using ADFixtures: ADFixtures
using ComposableTimeSeries
using Enzyme: Enzyme
using Reactant: Reactant
using Test

Reactant.set_default_backend(get(ENV, "REACTANT_BACKEND", "cpu"))

gradient(f, x) = Enzyme.gradient(Enzyme.Reverse, f, x)[1]

function run_scenario(s)
    data = map(c -> c.data, s.contexts)
    traced = Reactant.to_rarray(s.x)
    # Models read single parameters from the vector.
    f(x) = Reactant.@allowscalar s.f(x, data...)
    value = Reactant.@compile f(traced)
    slope = Reactant.@compile gradient(f, traced)
    return Reactant.to_number(value(traced)), Array(slope(f, traced))
end

const BROKEN = ADFixtures.backend_broken_scenarios()["Reactant"]
const SCENARIOS = ADFixtures.scenarios()
selected(s) = isempty(ARGS) || any(a -> occursin(a, s.name), ARGS)

@testset "Scenarios under Reactant" begin
    # A name that matches no scenario would hide nothing and say nothing.
    @test keys(BROKEN) ⊆ map(s -> s.name, SCENARIOS)
    @testset "$(s.name)" for s in filter(selected, SCENARIOS)
        println(s.name)
        if haskey(BROKEN, s.name)
            @test_throws Exception run_scenario(s)
        else
            value, slope = run_scenario(s)
            data = map(c -> c.data, s.contexts)
            expected = Enzyme.gradient(
                Enzyme.Reverse, s.f, s.x, map(Enzyme.Const, data)...
            )
            @test value ≈ s.f(s.x, data...) rtol = 1.0e-8
            @test slope ≈ first(expected) rtol = 1.0e-8
        end
    end
end

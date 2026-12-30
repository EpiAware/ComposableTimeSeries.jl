using Pkg
Pkg.activate("cts-gpu"; shared = false)
epiaware(name, rev) = PackageSpec(; url = "https://github.com/EpiAware/$name.jl", rev)
Pkg.add([
    epiaware("ComposableTimeSeries", "ee6dfddd1f45eda45068d161b04b2fcea26239dc"),
    epiaware("ComposableRecurrences", "bb71e20db7f9961b5ae4fc1cc86fb89a6ab8b989"),
    epiaware("EpiAwareADTools", "4eb299bccca1b96082b67c0f47968eb772e5c699"),
    PackageSpec(; name = "Reactant", version = "0.2.329"),
    PackageSpec.(["CUDA", "Adapt", "ADTypes", "DifferentiationInterface",
        "Distributions", "KernelFunctions", "Enzyme", "Mooncake"])...,
])
Pkg.status()

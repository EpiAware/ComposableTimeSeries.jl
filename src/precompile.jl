# The common first calls on named models, so they do not compile when a
# session starts: simulate, score and forecast a series. The GeneralisedFilters
# extension has its own for a filter.
@setup_workload begin
    ε = [0.1 * sin(t) for t in 1:24]
    θa = (θ = [0.3], σ = 1.0, φ = [0.5])
    θe = (α = 0.3, β = 0.1, γ = 0.2, σ = 1.0)
    θb = (
        trend = (σ_level = 0.3, σ_slope = 0.1), season = (; σ = 0.2),
        irregular = (; σ = 0.5),
    )
    @compile_workload begin
        for (m, θ) in (
                (ARIMA(1, 1, 1), θa),
                (ETS(:A, :A, :A; period = 4), θe),
            )
            y = simulate(m, θ, ε)
            innovations(m, θ, y)
            d = m(θ)
            Distributions.logpdf(d, y)
            forecast(d, y, zeros(4))
        end
        simulate(
            BasicStructuralModel(4), θb,
            (trend = permutedims(hcat(ε, ε)), season = ε, irregular = ε),
        )
    end
end

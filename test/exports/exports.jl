@testitem "Only named models are exported" begin
    using ComposableTimeSeries
    exported = filter(
        n -> n !== :ComposableTimeSeries &&
            Base.isexported(ComposableTimeSeries, n),
        names(ComposableTimeSeries)
    )
    @test Set(exported) == Set(
        [
            :ARIMA, :SARIMA, :ARIMAX, :ETS, :LocalLevelModel,
            :LocalLinearTrendModel, :BasicStructuralModel,
        ]
    )
end

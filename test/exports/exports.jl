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
    for name in (
            :chain, :add, :simulate, :innovations, :statespace, :AR, :VAR,
            :VMA, :SeasonalVAR, :SeasonalVMA, :VARIMA, :VSARIMA, :loadings,
            :DynamicFactorModel, :INGARCH, :GARCH, :StochasticVolatility,
            :IntegratedRandomWalk, :Matern,
        )
        @test Base.ispublic(ComposableTimeSeries, name)
        @test !Base.isexported(ComposableTimeSeries, name)
    end
end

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
    # Names that users import, so dropping one from `public` breaks them.
    for name in (
            :AR, :AbstractBlock, :Covariates, :Cycle, :Differencing,
            :DummySeasonal, :DynamicFactorModel, :GARCH, :HSGP, :INGARCH,
            :IntegratedRandomWalk, :LocalTrend, :MA, :RandomWalk, :SeasonalAR,
            :SeasonalMA, :SeasonalVAR, :SeasonalVMA, :StateSpaceGP,
            :StochasticVolatility, :TrigSeasonal, :VAR, :VARIMA, :VMA,
            :VSARIMA, :WhiteNoise, :add, :blocks, :build, :chain, :custom,
            :forecast, :innovations, :linear_gaussian, :link, :loadings,
            :nhistory, :nnoise, :noise_scale, :observe, :parameter_space,
            :regress, :replicate, :simulate, :statespace,
        )
        @test Base.ispublic(ComposableTimeSeries, name)
    end
end

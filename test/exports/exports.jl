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
            :IntegratedRandomWalk, :LocalTrend, :MA, :Mean, :RandomWalk,
            :SeasonalAR, :SeasonalMA, :SeasonalVAR, :SeasonalVMA, :StateSpaceGP,
            :StochasticVolatility, :TrigSeasonal, :VAR, :VARIMA, :VMA, :VSARIMA,
            :WhiteNoise, :add, :blocks, :build, :chain, :correlate, :custom,
            :forecast, :innovations, :linear_gaussian, :link, :loadings,
            :nhistory, :nnoise, :noise_scale, :observe, :parameter_space,
            :regress, :replicate, :simulate, :statespace,
        )
        @test Base.ispublic(ComposableTimeSeries, name)
    end
end

@testitem "A block is plain data" begin
    using ComposableTimeSeries: AR, MA, SeasonalAR, VAR, WhiteNoise, add,
        correlate, link, replicate
    for block in (
            AR(1), MA(1), SeasonalAR(1, 4), VAR(2, 1), ARIMA(1, 1, 1),
            ETS(:A, :A, :A; period = 4), BasicStructuralModel(4),
            link(AR(1), exp), replicate(AR(1), 2), correlate(VAR(2, 1)),
            add(ar = AR(1), noise = WhiteNoise()),
        )
        @test isbits(block)
    end
end

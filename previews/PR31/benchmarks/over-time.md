# Performance over time

How `ComposableTimeSeries`'s benchmark suites have moved across recent revisions: an overall summary across the package first, then one section per suite.

## Skipped & broken benchmarks

_No known skipped or broken benchmarks._

The performance timeline (per-benchmark plots and a ratio table) is published to the [`benchmarks` branch](https://github.com/EpiAware/ComposableTimeSeries.jl/tree/benchmarks/history) on each push to `main` and each tagged release.

## About these benchmarks

The evaluation suite times a Gaussian process summed over the steps, for 1, 4 and 50 series. Each is timed as `replicate(chain(HSGP(...), Differencing(1)), n)` and as the matrix product written by hand, which should take the same time.

The gradient suite times the gradient of each scenario in `test/ADFixtures`, and of the same Gaussian process both ways, on each backend.

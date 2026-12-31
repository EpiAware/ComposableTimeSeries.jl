# EnzymeCore extension

`ComposableTimeSeriesEnzymeCoreExt` is loaded automatically when EnzymeCore is available alongside ComposableTimeSeries.

## Scope

Marks the stored basis of an [`HSGP`](/lib/public#ComposableTimeSeries.HSGP) as constant for Enzyme.jl, so that it can differentiate a function that holds one or a Wren.jl model that takes one.

A function that holds its data can stop Enzyme with "Function argument passed to autodiff cannot be proven readonly", as a forecast or a Kalman filter does. Pass the data as `Constant` arguments of DifferentiationInterface, or say that the function is constant with `AutoEnzyme(; function_annotation = Enzyme.Const)`.

In forward mode, take care with ordinary globals inside the function that is differentiated: [the EpiAwareADTools FAQ](https://epiawareadtools.epiaware.org/dev/how-to/faq#enzyme-globals) explains.

## Public API

The extension's docstrings render here.

ComposableTimeSeriesEnzymeCoreExt.ComposableTimeSeriesEnzymeCoreExt

```julia
ComposableTimeSeriesEnzymeCoreExt
```

Marks the stored basis of an [`HSGP`](/lib/public#ComposableTimeSeries.HSGP) as constant for Enzyme.jl, so that it can differentiate a function that holds one or a Wren.jl model that takes one.

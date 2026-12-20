@doc raw"""
    ComposableTimeSeries

Composable time series models built from small blocks.

Each block is a light specification of one part of a model, such as
autoregression or differencing. Verbs combine blocks into larger models, and
named models such as ARIMA are constructors over blocks and verbs. All
computation runs through the operators in ComposableRecurrences.

# Examples

```julia
using ComposableTimeSeries
```
"""
module ComposableTimeSeries

# All genuine module-scope `using`/`import` statements live here, in
# the main module file, rather than scattered across included files.
using ComposableRecurrences: ComposableRecurrences
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS,
    TYPEDEF, TYPEDFIELDS, TYPEDSIGNATURES

# Register the standard EpiAware docstring conventions before any
# docstrings are defined (see src/docstrings.jl).
include("docstrings.jl")

end # module ComposableTimeSeries

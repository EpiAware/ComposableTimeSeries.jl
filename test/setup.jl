# Loops over time, from the equations that define the blocks. A series is a
# vector with a number per step, or a vector per step for several series.
@testsnippet Loops begin
    using ComposableTimeSeries
    using ComposableTimeSeries: innovations, nhistory, nnoise,
        parameter_space, simulate
    using Distributions: Normal, logpdf
    using StableRNGs: StableRNG

    steps(x::AbstractVector) = collect(x)
    steps(x::AbstractMatrix) = [x[:, t] for t in axes(x, 2)]

    # `y_t = u_t + Σ_l c(l, t) y_{t-l}` after the outputs `h`.
    function ar_loop(@nospecialize(c), u, h)
        y, p = [h; u], length(h)
        for t in eachindex(u), l in 1:p
            y[p + t] += c(l, t) * y[p + t - l]
        end
        return y[(p + 1):end]
    end
    # `y_t = u_t + Σ_l c(l, t) u_{t-l}` after the inputs `h`.
    function ma_loop(@nospecialize(c), u, h)
        x, y, q = [h; u], copy(u), length(h)
        for t in eachindex(u), l in 1:q
            y[t] += c(l, t) * x[q + t - l]
        end
        return y
    end
    # `x_t = T x_{t-1} + R η_t` and `y_t = Z' x_t`, from zeros, with a column
    # of noise terms per step.
    function statespace_loop(ss, η)
        x = zeros(size(ss.T, 1))
        return map(eachcol(η)) do ηt
            x = ss.T * x + ss.R * ηt
            ss.Z' * x
        end
    end
end

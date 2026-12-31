@doc raw"""
    ComposableTimeSeriesBijectorsExt

The Bijectors.jl maps between a series and an unconstrained vector, so that
a Turing.jl model can sample a series with `y ~ model(θ; length)`.
A series is unconstrained already, unless the model ends in a
[`link`](@ref ComposableTimeSeries.link), whose inverse is then the map.
"""
module ComposableTimeSeriesBijectorsExt

using Bijectors: Bijectors
using Bijectors.VectorBijectors: TypedIdentity, from_vec, optic_vec, to_vec
using ChangesOfVariables: ChangesOfVariables, with_logabsdet_jacobian
using ComposableTimeSeries: BoundModel, Chain, Correlated, Link, Loaded,
    Observed, Regression, Replicate, Sum, _ladj, blocks
using Distributions: ArrayLikeVariate
using EpiAwareADTools: nondifferentiable
using InverseFunctions: InverseFunctions, inverse

# A function applied to each value of a series.
struct _Elementwise{F}
    f::F
end
(e::_Elementwise)(x) = map(e.f, x)
InverseFunctions.inverse(e::_Elementwise) = _Elementwise(inverse(e.f))
function ChangesOfVariables.with_logabsdet_jacobian(e::_Elementwise, x)
    pairs = map(v -> with_logabsdet_jacobian(e.f, v), x)
    return map(first, pairs), sum(_ladj, pairs)
end

# The map from a series to the values before the links at the end of its
# model, which are unconstrained when the noise is. The blocks come last first.
_unlink(blocks::Tuple{Link, Vararg}) =
    _after(_unlink(Base.tail(blocks)), first(blocks).finv)
function _unlink(blocks::Tuple)
    any(_has_link, blocks) && throw(
        ArgumentError(
            "a series can only be sampled from a model whose links are at " *
                "its end"
        )
    )
    return TypedIdentity()
end
_after(::TypedIdentity, f) = _Elementwise(f)
_after(e::_Elementwise, f) = _Elementwise(e.f ∘ f)

_has_link(block) = false
_has_link(::Link) = true
_has_link(b::Union{Chain, Sum}) = any(_has_link, values(b.blocks))
_has_link(b::Union{Replicate, Regression, Loaded, Correlated}) =
    _has_link(b.block)

# Bounded noise would bound the series. Only a comparison uses the ends, but
# ReverseDiff records them, and an infinite one makes the gradient of the scale
# `NaN`, so the check is not differentiated.
_check_noise(::Nothing, θ) = nothing
function _check_noise(noise, θ)
    dist = noise(θ)
    all(isinf, (minimum(dist)..., maximum(dist)...)) || throw(
        ArgumentError("a series with bounded noise cannot be sampled")
    )
    return nothing
end

function _to_unconstrained(d::BoundModel)
    d.model isa Observed && throw(
        ArgumentError(
            "the observations of an observed model cannot be sampled: sample " *
                "its latent draws and condition on the observations"
        )
    )
    nondifferentiable(() -> _check_noise(d.noise, d.θ))()
    return _unlink(reverse(blocks(d.model)))
end

function Bijectors.VectorBijectors.to_linked_vec(d::BoundModel)
    return to_vec(d) ∘ _to_unconstrained(d)
end
function Bijectors.VectorBijectors.from_linked_vec(d::BoundModel)
    return inverse(_to_unconstrained(d)) ∘ from_vec(d)
end
Bijectors.VectorBijectors.linked_vec_length(d::BoundModel) = prod(size(d))
Bijectors.VectorBijectors.linked_optic_vec(d::BoundModel) = optic_vec(d)

end

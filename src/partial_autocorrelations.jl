# Lag coefficients from unconstrained values through partial
# autocorrelations (Monahan 1984; Jones 1980): `tanh` maps each value to a
# partial autocorrelation in (-1, 1), and the Durbin-Levinson recursion maps
# these to the coefficients of a stationary autoregression. With `sign = -1`
# the coefficients are negated, which gives an invertible moving average.
struct _PartialAutocorrelations <: VectorTransform
    p::Int
    sign::Int
end

dimension(t::_PartialAutocorrelations) = t.p

# φ⁽ᵏ⁾ⱼ = φ⁽ᵏ⁻¹⁾ⱼ - rₖ φ⁽ᵏ⁻¹⁾ₖ₋ⱼ and φ⁽ᵏ⁾ₖ = rₖ, without mutation.
function _durbin_levinson(r)
    φ = r[1:min(1, end)]
    for k in 2:length(r)
        φ = vcat(φ .- r[k] .* reverse(φ), r[k:k])
    end
    return φ
end

# Step k maps φ⁽ᵏ⁻¹⁾ through `I - rₖ J`, with `J` the reversal of k - 1
# values, whose eigenvalues are 1 (⌈(k-1)/2⌉ times) and -1 (⌊(k-1)/2⌋ times);
# `tanh` adds log(1 - rₖ²). `tanh(x)` rounds to ±1 at large x, so log(1 ± rₖ)
# is log(2) - log(1 + exp(∓2xₖ)).
function _partial_logjac(x)
    ℓ = zero(float(eltype(x)))
    for k in eachindex(x)
        n = k - 1
        ℓ += (n + 2) * log(oftype(ℓ, 2)) - (cld(n, 2) + 1) * log1pexp(2x[k]) -
            (fld(n, 2) + 1) * log1pexp(-2x[k])
    end
    return ℓ
end

function transform_with(
        flag::LogJacFlag, t::_PartialAutocorrelations, x::AbstractVector,
        index
    )
    z = x[index:(index + t.p - 1)]
    φ = t.sign .* _durbin_levinson(tanh.(z))
    ℓ = flag isa NoLogJac ? flag : _partial_logjac(z)
    return φ, ℓ, index + t.p
end

function inverse_eltype(::_PartialAutocorrelations, ::Type{V}) where {V}
    return float(eltype(V))
end

# The partial autocorrelations of coefficients, by the recursion run
# backwards: rₖ = φ⁽ᵏ⁾ₖ, then
# φ⁽ᵏ⁻¹⁾ⱼ = (φ⁽ᵏ⁾ⱼ + rₖ φ⁽ᵏ⁾ₖ₋ⱼ) / (1 - rₖ²).
function _partials(t::_PartialAutocorrelations, y)
    _check_length(y, t.p, "the coefficients")
    φ = t.sign .* float.(y)
    r = similar(φ)
    for k in t.p:-1:1
        r[k] = _unless(!(abs(φ[k]) < 1), φ[k]) do
            throw(
                ArgumentError(
                    "the coefficients are outside the " *
                        (t.sign == 1 ? "stationary" : "invertible") * " region"
                )
            )
        end
        head = φ[1:(k - 1)]
        φ = (head .+ r[k] .* reverse(head)) ./ (1 - r[k]^2)
    end
    return r
end

function inverse_at!(
        x::AbstractVector, index, t::_PartialAutocorrelations,
        y::AbstractVector
    )
    x[index:(index + t.p - 1)] = atanh.(_partials(t, y))
    return index + t.p
end

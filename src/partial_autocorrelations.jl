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
    φ = similar(r, 0)
    for k in eachindex(r)
        φ = vcat(φ .- r[k] .* reverse(φ), r[k])
    end
    return φ
end

# Step k maps φ⁽ᵏ⁻¹⁾ through `I - rₖ J`, with `J` the reversal of k - 1
# values, whose eigenvalues are 1 (⌈(k-1)/2⌉ times) and -1 (⌊(k-1)/2⌋ times);
# `tanh` adds log(1 - rₖ²).
function _partial_logjac(r)
    ℓ = sum(log1p.(-r .^ 2); init = zero(eltype(r)))
    for k in eachindex(r)
        n = k - 1
        ℓ += cld(n, 2) * log1p(-r[k]) + fld(n, 2) * log1p(r[k])
    end
    return ℓ
end

function transform_with(
        flag::LogJacFlag, t::_PartialAutocorrelations, x::AbstractVector,
        index
    )
    r = tanh.(x[index:(index + t.p - 1)])
    φ = t.sign .* _durbin_levinson(r)
    ℓ = flag isa NoLogJac ? flag : _partial_logjac(r)
    return φ, ℓ, index + t.p
end

function inverse_eltype(::_PartialAutocorrelations, ::Type{V}) where {V}
    return float(eltype(V))
end

# The recursion run backwards: rₖ = φ⁽ᵏ⁾ₖ, then
# φ⁽ᵏ⁻¹⁾ⱼ = (φ⁽ᵏ⁾ⱼ + rₖ φ⁽ᵏ⁾ₖ₋ⱼ) / (1 - rₖ²).
function inverse_at!(
        x::AbstractVector, index, t::_PartialAutocorrelations,
        y::AbstractVector
    )
    length(y) == t.p || throw(
        DimensionMismatch("expected $(t.p) coefficients, got $(length(y))")
    )
    φ = t.sign .* float.(y)
    for k in t.p:-1:1
        r = φ[k]
        abs(r) < 1 || throw(
            ArgumentError(
                "the coefficients are outside the " *
                    (t.sign == 1 ? "stationary" : "invertible") * " region"
            )
        )
        x[index + k - 1] = atanh(r)
        head = φ[1:(k - 1)]
        φ = (head .+ r .* reverse(head)) ./ (1 - r^2)
    end
    return index + t.p
end

"""
    truncated(d0::UnivariateDistribution; [lower::Real], [upper::Real])
    truncated(d0::UnivariateDistribution, lower::Real, upper::Real)

A _truncated distribution_ `d` of a distribution `d0` to the interval
``[l, u]=```[lower, upper]` has the probability density (mass) function:

```math
f(x; d_0, l, u) = \\frac{f_{d_0}(x)}{P_{Z \\sim d_0}(l \\le Z \\le u)}, \\quad x \\in [l, u],
```
where ``f_{d_0}(x)`` is the probability density (mass) function of ``d_0``.

The function throws an error if ``l > u``.

```julia
truncated(d0; lower=l)           # d0 left-truncated to the interval [l, Inf)
truncated(d0; upper=u)           # d0 right-truncated to the interval (-Inf, u]
truncated(d0; lower=l, upper=u)  # d0 truncated to the interval [l, u]
truncated(d0, l, u)              # d0 truncated to the interval [l, u]
```

The function falls back to constructing a [`Truncated`](@ref) wrapper.

# Implementation

To implement a specialized truncated form for distributions of type `D`, one or more of the
following methods should be implemented:
- `truncated(d0::D, l::T, u::T) where {T <: Real}`: interval-truncated
- `truncated(d0::D, ::Nothing, u::Real)`: right-truncated
- `truncated(d0::D, l::Real, u::Nothing)`: left-truncated
"""
function truncated end
function truncated(d::UnivariateDistribution, l::Real, u::Real)
    return truncated(d, promote(l, u)...)
end
function truncated(
    d::UnivariateDistribution;
    lower::Union{Real,Nothing}=nothing,
    upper::Union{Real,Nothing}=nothing,
)
    return truncated(d, lower, upper)
end
function truncated(d::UnivariateDistribution, ::Nothing, u::Real)
    # (log)ucdf = (log)tp = (log) P(X ≤ u) where X ~ d
    logucdf = logtp = logcdf(d, u)
    ucdf = tp = exp(logucdf)

    Truncated(d, nothing, promote(u, oftype(ucdf, -Inf), zero(ucdf), ucdf, tp, logtp)...)
end
function truncated(d::UnivariateDistribution, l::Real, ::Nothing)
    # (log)lcdf = (log) P(X < l) where X ~ d
    loglcdf = _logcdf_noninclusive(d, l)
    lcdf = exp(loglcdf)

    # (log)tp = (log) P(l ≤ X) where X ∼ d
    # Above the median, 1 - P(X < l) loses the mass in the tail (`loglcdf` rounds to zero), so
    # P(l ≤ X) is evaluated directly
    if loglcdf < -logtwo
        logtp = log1mexp(loglcdf)
        tp = exp(logtp)
    else
        logtp = _logccdf_inclusive(d, l)
        tp = _ccdf_inclusive(d, l)
    end

    l, loglcdf, lcdf, ucdf, tp, logtp = promote(l, loglcdf, lcdf, one(lcdf), tp, logtp)
    Truncated(d, l, nothing, loglcdf, lcdf, ucdf, tp, logtp)
end
truncated(d::UnivariateDistribution, ::Nothing, ::Nothing) = d
function truncated(d::UnivariateDistribution, l::T, u::T) where {T <: Real}
    l <= u || error("the lower bound must be less or equal than the upper bound")

    # (log)lcdf = (log) P(X < l) where X ~ d
    loglcdf = _logcdf_noninclusive(d, l)
    lcdf = exp(loglcdf)

    # (log)ucdf = (log) P(X ≤ u) where X ~ d
    logucdf = logcdf(d, u)
    ucdf = exp(logucdf)

    # (log)tp = (log) P(l ≤ X ≤ u) where X ∼ d
    # Above the median, P(X ≤ u) - P(X < l) loses the mass in the tail, so it is evaluated as
    # P(X ≥ l) - P(X > u)
    logtp = if loglcdf < -logtwo
        logsubexp(loglcdf, logucdf)
    else
        logsubexp(_logccdf_inclusive(d, l), logccdf(d, u))
    end
    tp = exp(logtp)

    Truncated(d, promote(l, u, loglcdf, lcdf, ucdf, tp, logtp)...)
end

"""
    Truncated

Generic wrapper for a truncated distribution.

The *truncated normal distribution* is a particularly important one in the family of truncated distributions.
Unlike the general case, truncated normal distributions support `mean`, `mode`, `modes`, `var`, `std`, and `entropy`.
Log-normal distributions truncated from one side (only a lower or only an upper bound) support `mean`, `var`, and `std`.
"""
struct Truncated{D<:UnivariateDistribution, S<:ValueSupport, T<: Real, TL<:Union{T,Nothing}, TU<:Union{T,Nothing}} <: UnivariateDistribution{S}
    untruncated::D      # the original distribution (untruncated)
    lower::TL     # lower bound
    upper::TU     # upper bound
    loglcdf::T    # log-cdf of lower bound (exclusive): log P(X < lower)
    lcdf::T       # cdf of lower bound (exclusive): P(X < lower)
    ucdf::T       # cdf of upper bound (inclusive): P(X ≤ upper)

    tp::T         # the probability of the truncated part, i.e. ucdf - lcdf
    logtp::T      # log(tp), i.e. log(ucdf - lcdf)

    function Truncated(d::UnivariateDistribution, l::TL, u::TU, loglcdf::T, lcdf::T, ucdf::T, tp::T, logtp::T) where {T <: Real, TL <: Union{T,Nothing}, TU <: Union{T,Nothing}}
        new{typeof(d), value_support(typeof(d)), T, TL, TU}(d, l, u, loglcdf, lcdf, ucdf, tp, logtp)
    end
end

const LeftTruncated{D<:UnivariateDistribution,S<:ValueSupport,T<:Real} = Truncated{D,S,T,T,Nothing}
const RightTruncated{D<:UnivariateDistribution,S<:ValueSupport,T<:Real} = Truncated{D,S,T,Nothing,T}

### Constructors of `Truncated` are deprecated - users should call `truncated`
@deprecate Truncated(d::UnivariateDistribution, l::Real, u::Real) truncated(d, l, u)
@deprecate Truncated(d::UnivariateDistribution, l::T, u::T, lcdf::T, ucdf::T, tp::T, logtp::T) where {T <: Real} Truncated(d, l, u, log(lcdf), lcdf, ucdf, tp, logtp)

function truncated(d::Truncated, l::T, u::T) where {T<:Real}
    return truncated(
        d.untruncated,
        d.lower === nothing ? l : max(l, d.lower),
        d.upper === nothing ? u : min(u, d.upper),
    )
end
function truncated(d::Truncated, ::Nothing, u::Real)
    return truncated(d.untruncated, d.lower, d.upper === nothing ? u : min(u, d.upper))
end
function truncated(d::Truncated, l::Real, ::Nothing)
    return truncated(d.untruncated, d.lower === nothing ? l : max(l, d.lower), d.upper)
end

namedparams(d::Truncated) = (; d.untruncated, d.lower, d.upper)
partype(d::Truncated{<:UnivariateDistribution,<:ValueSupport,T}) where {T<:Real} = promote_type(partype(d.untruncated), T)

Base.eltype(::Type{<:Truncated{D}}) where {D<:UnivariateDistribution} = eltype(D)
Base.eltype(d::Truncated) = eltype(d.untruncated)

### range and support

islowerbounded(d::RightTruncated) = islowerbounded(d.untruncated)
islowerbounded(d::Truncated) = islowerbounded(d.untruncated) || isfinite(d.lower)

isupperbounded(d::LeftTruncated) = isupperbounded(d.untruncated)
isupperbounded(d::Truncated) = isupperbounded(d.untruncated) || isfinite(d.upper)

minimum(d::RightTruncated) = minimum(d.untruncated)
minimum(d::Truncated) = max(minimum(d.untruncated), d.lower)

maximum(d::LeftTruncated) = maximum(d.untruncated)
maximum(d::Truncated) = min(maximum(d.untruncated), d.upper)

function insupport(d::Truncated{<:UnivariateDistribution,<:Union{Discrete,Continuous}}, x::Real)
    return _in_closed_interval(x, d.lower, d.upper) && insupport(d.untruncated, x)
end

### evaluation

# Far in a tail, the cached probabilities of the bounds no longer carry the information the
# distribution functions need: above the median, `lcdf` and `ucdf` round to one, and far below
# it, `lcdf`, `ucdf` and `tp` underflow. For a bound above the median, the methods below
# therefore work with the upper tail P(X > x) of the untruncated distribution instead of
# P(X ≤ x), recomputing the tail probability of that bound. The log probabilities are used by
# the log functions and the quantiles, and by `cdf` and `ccdf` where `tp` underflowed.

# whether the lower bound lies above the median, i.e. P(X < lower) ≥ 1/2 (the test `truncated`
# uses to compute `logtp`), and whether the upper bound lies below it, i.e. P(X ≤ upper) ≤ 1/2
_lower_above_median(d::Truncated) = d.loglcdf >= -logtwo
_lower_above_median(::RightTruncated) = false
_upper_below_median(d::Truncated) = 2 * d.ucdf <= 1
_upper_below_median(::LeftTruncated) = false

# log P(X ≥ lower), log P(X ≤ upper) and log P(X > upper) for X ~ d.untruncated, with the
# values of a missing bound
_logccdf_lower(d::Truncated) = _logccdf_inclusive(d.untruncated, d.lower)
_logccdf_lower(d::RightTruncated) = zero(d.logtp)
_logcdf_upper(d::Truncated) = logcdf(d.untruncated, d.upper)
_logcdf_upper(d::LeftTruncated) = zero(d.logtp)
_logccdf_upper(d::Truncated) = logccdf(d.untruncated, d.upper)
_logccdf_upper(d::LeftTruncated) = oftype(d.logtp, -Inf)

# log(1 - exp(a - b)) for log probabilities a ≤ b (up to rounding), i.e. the log of the
# complement of their ratio; log(0) = -Inf for a == b, also when both are -Inf.
# The differences of the (possibly large) log probabilities are taken before `log1mexp`, so
# that a result close to zero keeps its precision and the complement of the probability stays
# accurate.
function _log1mexp_ratio(a::Real, b::Real)
    a == b && return oftype(a - b, -Inf)
    return log1mexp(min(a - b, zero(a - b)))
end

# clamp `x` to the support, converting a bound to the type of `x` only where it replaces `x`
# (the bound of a discrete distribution may be infinite or lie between two support points)
function _clamp_to_support(d::Truncated, x)
    min_x, max_x = extrema(d)
    return x < min_x ? oftype(x, min_x) : x > max_x ? oftype(x, max_x) : x
end

# The inverses of P(X ≤ x) = exp(lp) and of P(X > x) = exp(lp) for X ~ d0. The probability
# itself is passed on where it is a normal floating point number, and its logarithm where it
# underflows. For other number types, such as dual numbers, the probability is always passed
# on: the inverses of the probabilities support more of them than those of the logarithms.
function _invlogcdf(d0::UnivariateDistribution, lp::AbstractFloat)
    p = exp(lp)
    return p >= floatmin(p) ? quantile(d0, p) : invlogcdf(d0, lp)
end
_invlogcdf(d0::UnivariateDistribution, lp::Real) = quantile(d0, exp(lp))
function _invlogccdf(d0::UnivariateDistribution, lp::AbstractFloat)
    p = exp(lp)
    return p >= floatmin(p) ? cquantile(d0, p) : invlogccdf(d0, lp)
end
_invlogccdf(d0::UnivariateDistribution, lp::Real) = cquantile(d0, exp(lp))

# The quantile of `d` for the probability p given as `logp = log(p)` and `log1mp = log(1 - p)`.
# Near the upper end, P(X ≤ x) may round to one while P(X > x) is still accurate, and the other
# way round near the lower end, so the quantile is taken from the tail it is closer to.
function _quantile(d::Truncated, logp::Real, log1mp::Real)
    d0 = d.untruncated
    x = if _lower_above_median(d) || (!_upper_below_median(d) && logp >= -logtwo)
        # P(X > x) = P(X > upper) + (1 - p) P(lower ≤ X ≤ upper)
        _invlogccdf(d0, logaddexp(_logccdf_upper(d), log1mp + d.logtp))
    else
        # P(X ≤ x) = P(X < lower) + p P(lower ≤ X ≤ upper)
        _invlogcdf(d0, logaddexp(d.loglcdf, logp + d.logtp))
    end
    return _clamp_to_support(d, x)
end

# The candidates of `_quantile` are computed from log probabilities of the untruncated
# distribution, and rounding can move them across a jump of the distribution functions of a
# discrete distribution. The functions below move a candidate to the smallest atom that satisfies
# the definition of the quantile, P(X ≤ x) ≥ p, evaluated with the distribution functions of `d`.

# The atoms of a discrete distribution are addressed by integer indices, in increasing or
# decreasing order. By default they are the integers in its support, limited to those that the
# type `T` of the quantile represents exactly. Differences of these indices cannot overflow.
_exact_integers(::Type{<:Real}) = _exact_integers(Int64)
_exact_integers(::Type{T}) where {T<:Base.BitInteger64} = Int128(typemin(T)), Int128(typemax(T))
function _exact_integers(::Type{T}) where {T<:Base.IEEEFloat}
    return -Int128(maxintfloat(T)), Int128(maxintfloat(T))
end
_exact_integers(T::Type{BigFloat}) = -BigInt(maxintfloat(T)), BigInt(maxintfloat(T))

# `x` rounded to an integer in `[lo, hi]`, and `lo` if `x` is NaN
function _round_between(rounding::F, x::Real, lo::I, hi::I) where {F,I<:Integer}
    return x > lo ? (x < hi ? rounding(I, x) : hi) : lo
end

# first and last index
function _atom_indices(::Type{T}, d::DiscreteUnivariateDistribution) where {T<:Real}
    lo, hi = _exact_integers(T)
    return _round_between(ceil, minimum(d), lo, hi), _round_between(floor, maximum(d), lo, hi)
end
function _atom_indices(::Type{<:Real}, d::DiscreteNonParametric)
    return firstindex(support(d)), lastindex(support(d))
end
function _atom_indices(::Type{T}, d::DiscreteAffineDistribution) where {T<:Real}
    return _atom_indices(T, d.ρ)
end

# atom with index `i`
function _atom(::Type{T}, ::DiscreteUnivariateDistribution, i::Integer) where {T<:Real}
    return T <: AbstractFloat ? T(i) : i
end
_atom(::Type{<:Real}, d::DiscreteNonParametric, i::Integer) = support(d)[i]
function _atom(::Type{T}, d::DiscreteAffineDistribution, i::Integer) where {T<:Real}
    return d.μ + d.σ * _atom(T, d.ρ, i)
end

# an estimate of the index of the atom `x`
function _atom_index(::Type{T}, ::DiscreteUnivariateDistribution, x::Real) where {T<:Real}
    return _round_between(round, x, _exact_integers(T)...)
end
function _atom_index(::Type{<:Real}, d::DiscreteNonParametric, x::Real)
    return searchsortedfirst(support(d), x)
end
function _atom_index(::Type{T}, d::DiscreteAffineDistribution, x::Real) where {T<:Real}
    return _atom_index(T, d.ρ, (x - d.μ) / d.σ)
end

# whether index `i` belongs to an atom: the support may lack integers between its bounds
_isatom(d::DiscreteUnivariateDistribution, i::Integer) = insupport(d, i)
_isatom(::DiscreteNonParametric, ::Integer) = true
_isatom(d::DiscreteAffineDistribution, i::Integer) = _isatom(d.ρ, i)

# atom with index `i` as a quantile of type `T`, and `nothing` if it is truncated or if `T`
# cannot represent it
function _truncated_atom(::Type{T}, d::Truncated, i::Integer) where {T<:Real}
    y = _atom(T, d.untruncated, i)
    _in_closed_interval(y, d.lower, d.upper) || return nothing
    T <: Base.BitInteger && !(typemin(T) <= y <= typemax(T)) && return nothing
    return convert(T, y)
end

# The last index from `i` towards `limit` (in either direction) for which `pred` holds, where
# `pred` holds for `i` and, once it does not hold for an index, for none beyond it. The step is
# doubled until `pred` does not hold and the enclosed indices are bisected, so the number of
# evaluations is logarithmic in the distance.
function _last_true(pred::P, i::I, limit::I) where {P,I<:Integer}
    step = i <= limit ? one(I) : -one(I)
    stop = limit + step
    while i != limit
        j = step > 0 ? min(i + step, limit) : max(i + step, limit)
        if !pred(j)
            stop = j
            break
        end
        i = j
        step *= 2
    end
    while abs(stop - i) > 1
        j = i + div(stop - i, 2)
        if pred(j)
            i = j
        else
            stop = j
        end
    end
    return i
end

# The indices of the first and of the last atom of the untruncated distribution above `x`, or of
# those below `x` in reverse order, and `nothing` if there are none
function _atoms_beyond(d::Truncated, x::T, above::Bool) where {T<:Real}
    d0 = d.untruncated
    lo, hi = _atom_indices(T, d0)
    lo <= hi || return nothing
    isincreasing = _atom(T, d0, lo) <= _atom(T, d0, hi)
    near, far = above == isincreasing ? (lo, hi) : (hi, lo)
    isbeyond(i) = above ? _atom(T, d0, i) > x : _atom(T, d0, i) < x
    estimate = clamp(_atom_index(T, d0, x), lo, hi)
    isbeyond(estimate) && return _last_true(isbeyond, estimate, near), far
    last_not_beyond = _last_true(!isbeyond, estimate, far)
    return last_not_beyond == far ? nothing : (last_not_beyond + cmp(far, near), far)
end

# The smallest atom `y` for which `reaches(f(d, y), target)` holds for a distribution function
# `f`, starting from `x`. No tolerance is involved, so exact ties are distinguished from adjacent
# numbers. If no atom reaches the target, the last one before the end of the support or before a
# NaN is returned.
function _refine_discrete_quantile(
    d::Truncated{<:DiscreteUnivariateDistribution}, x::T, f::F, reaches::R, target::Real
) where {T<:Real,F,R}
    (isfinite(d.logtp) && isfinite(x) && !isnan(target)) || return x
    fx = f(d, x)
    isnan(fx) && return x
    above = !reaches(fx, target)
    atoms = _atoms_beyond(d, x, above)
    atoms === nothing && return x
    first, last = atoms

    # whether atom `i` is on the same side of the target as `x`
    function agrees(i)
        y = _truncated_atom(T, d, i)
        y === nothing && return false
        fy = f(d, y)
        return !isnan(fy) && reaches(fy, target) != above
    end
    i = agrees(first) ? _last_true(agrees, first, last) : nothing
    if above && i != last
        # the search ended below the first atom that reaches the target
        next = i === nothing ? first : i + cmp(last, first)
        y_next = _truncated_atom(T, d, next)
        if y_next !== nothing && reaches(f(d, y_next), target)
            i = next
        end
    end
    (i === nothing || !_isatom(d.untruncated, i)) && return x
    return convert(T, _atom(T, d.untruncated, i))
end

# whether `f` is equal to `target` not only for the atom `x` but, due to rounding, also for larger
# atoms with mass in between, i.e. although the function `other_f` of the other tail differs
function _isrounded_plateau(
    d::Truncated, x::T, f::F, target::Real, other_f::G
) where {T<:Real,F,G}
    atoms = _atoms_beyond(d, x, true)
    atoms === nothing && return false
    first, last = atoms
    function istied(i)
        y = _truncated_atom(T, d, i)
        return y !== nothing && f(d, y) == target
    end
    istied(first) || return false
    logpdf(d.untruncated, _truncated_atom(T, d, first)) > -Inf && return true
    a = other_f(d, x)
    b = other_f(d, _truncated_atom(T, d, _last_true(istied, first, last)))
    return a != b && !isnan(a) && !isnan(b)
end

# P(X ≤ x) ≥ p and P(X > x) ≤ 1 - p are the same condition, in terms of the lower and the upper tail
const _LOWER_TAIL = (; f = cdf, logf = logcdf, reaches = >=)
const _UPPER_TAIL = (; f = ccdf, logf = logccdf, reaches = <=)

# Refine the candidate `x0` with the larger of the two tails, i.e. the one whose probability was
# specified. Only if that is ambiguous, because the tail is equal to the target and `isextreme` or
# on a plateau caused by rounding, use the smaller and hence more accurate tail instead.
function _refine_larger_tail(
    d::Truncated, x0::Real, larger::Tuple, smaller::Tuple, isextreme::Bool
)
    f, _, target = larger
    x = _refine_discrete_quantile(d, x0, larger...)
    f(d, x) == target || return x
    isambiguous = isextreme || _isrounded_plateau(d, x, f, target, smaller[1])
    return isambiguous ? _refine_discrete_quantile(d, x0, smaller...) : x
end

# whether the probability `p` of a tail of `d` is only accurate as a logarithm
_tail_underflows(::Truncated, ::Real) = false
function _tail_underflows(d::Truncated, p::AbstractFloat)
    return p < floatmin(p) || (!_tp_underflows(d) && d.tp * p < floatmin(p))
end

# Refine the candidate `x` of the quantile for which `tail` has the probability `p`, or the
# logarithm of the probability `logp`. The quantiles of 0 and 1 are the bounds of the support.
_refine_quantile(::Truncated, x, p, tail, other) = x
function _refine_quantile(
    d::Truncated{<:DiscreteUnivariateDistribution}, x::Real, p::Real, tail, other
)
    0 < p < 1 || return x
    if p <= one(p) / 2
        _tail_underflows(d, p) && return _refine_quantile_log(d, x, log(p), tail, other)
        return _refine_discrete_quantile(d, x, tail.f, tail.reaches, p)
    end
    q = one(p) - p
    _tail_underflows(d, q) && return _refine_quantile_log(d, x, log(q), other, tail)
    larger = (tail.f, tail.reaches, p)
    smaller = (other.f, other.reaches, q)
    isextreme = q isa AbstractFloat && q < sqrt(eps(one(q)))
    return _refine_larger_tail(d, x, larger, smaller, isextreme)
end

_refine_quantile_log(::Truncated, x, logp, tail, other) = x
function _refine_quantile_log(
    d::Truncated{<:DiscreteUnivariateDistribution}, x::Real, logp::Real, tail, other
)
    -Inf < logp < 0 || return x
    larger = (tail.logf, tail.reaches, logp)
    if logp isa AbstractFloat && logp > -oftype(logp, logtwo)
        smaller = (other.logf, other.reaches, log1mexp(logp))
        logp > -floatmin(logp) && return _refine_discrete_quantile(d, x, smaller...)
        isextreme = logp > -sqrt(eps(one(logp)))
        return _refine_larger_tail(d, x, larger, smaller, isextreme)
    end
    return _refine_discrete_quantile(d, x, larger...)
end

# the probabilities are promoted with `logtp` first, so that e.g. a `Float32` probability does
# not limit the precision of a `Float64` distribution's quantile
function quantile(d::Truncated, p::Real)
    p, _ = promote(p, d.logtp)
    x = _quantile(d, log(p), log1p(-p))
    return _refine_quantile(d, x, p, _LOWER_TAIL, _UPPER_TAIL)
end
function cquantile(d::Truncated, q::Real)
    q, _ = promote(q, d.logtp)
    x = _quantile(d, log1p(-q), log(q))
    return _refine_quantile(d, x, q, _UPPER_TAIL, _LOWER_TAIL)
end
function invlogcdf(d::Truncated, lp::Real)
    lp, _ = promote(lp, d.logtp)
    x = _quantile(d, lp, log1mexp(lp))
    return _refine_quantile_log(d, x, lp, _LOWER_TAIL, _UPPER_TAIL)
end
function invlogccdf(d::Truncated, lq::Real)
    lq, _ = promote(lq, d.logtp)
    x = _quantile(d, log1mexp(lq), lq)
    return _refine_quantile_log(d, x, lq, _UPPER_TAIL, _LOWER_TAIL)
end

function logpdf(d::Truncated, x::Real)
    result = logpdf(d.untruncated, x) - d.logtp
    return _in_closed_interval(x, d.lower, d.upper) ? result : oftype(result, -Inf)
end

# whether P(lower ≤ X ≤ upper) underflowed, so that only the log probabilities carry information
_tp_underflows(d::Truncated) = !(d.tp >= floatmin(typeof(d.tp)))
# P(X ≥ lower) and P(X > upper) for X ~ d.untruncated, with the values of a missing bound
_ccdf_lower(d::Truncated) = _ccdf_inclusive(d.untruncated, d.lower)
_ccdf_lower(d::RightTruncated) = one(d.tp)
_ccdf_upper(d::Truncated) = ccdf(d.untruncated, d.upper)
_ccdf_upper(d::LeftTruncated) = zero(d.tp)

function cdf(d::Truncated, x::Real)
    if _tp_underflows(d)
        result = exp(logcdf(d, x))
        return min(result, one(result))
    end
    d0 = d.untruncated
    result = if _lower_above_median(d)
        # P(lower ≤ X ≤ x) = P(X ≥ lower) - P(X > x)
        (_ccdf_lower(d) - ccdf(d0, x)) / d.tp
    else
        # P(lower ≤ X ≤ x) = P(X ≤ x) - P(X < lower)
        (cdf(d0, x) - d.lcdf) / d.tp
    end
    result = clamp(result, 0, 1)
    # Special cases for values outside of the support to avoid e.g. NaN issues with `Binomial`
    return if d.lower !== nothing && x < d.lower
        zero(result)
    elseif d.upper !== nothing && x >= d.upper
        one(result)
    else
        result
    end
end

function logcdf(d::Truncated, x::Real)
    d0 = d.untruncated
    result = if _lower_above_median(d)
        # P(lower ≤ X ≤ x) / P(lower ≤ X ≤ upper)
        #   = (1 - P(X > x) / P(X ≥ lower)) / (1 - P(X > upper) / P(X ≥ lower))
        logccdf_lower = _logccdf_lower(d)
        _log1mexp_ratio(logccdf(d0, x), logccdf_lower) -
            _log1mexp_ratio(_logccdf_upper(d), logccdf_lower)
    else
        # P(lower ≤ X ≤ x) / P(lower ≤ X ≤ upper)
        #   = P(X ≤ x) (1 - P(X < lower) / P(X ≤ x)) / P(lower ≤ X ≤ upper)
        logcdf_x = logcdf(d0, x)
        (logcdf_x - d.logtp) + _log1mexp_ratio(d.loglcdf, logcdf_x)
    end
    # next to a bound, rounding can leave the log probability slightly above zero
    result = min(result, zero(result))
    # Special cases for values outside of the support to avoid e.g. NaN issues with `Binomial`
    return if d.lower !== nothing && x < d.lower
        oftype(result, -Inf)
    elseif d.upper !== nothing && x >= d.upper
        zero(result)
    else
        result
    end
end

# Whether all of the mass of a truncation with a lower bound lies above `x`, so that
# P(X > x | lower ≤ X ≤ upper) is exactly one. That holds below the lower bound, and at the
# lower bound unless the distribution has mass there: as in `_logcdf_noninclusive`, only a
# discrete distribution is taken to have mass at a point, and it has none at a bound outside
# its support. Returning one there, instead of the ratio of two tail probabilities that are
# equal up to rounding, keeps `ccdf` from falling short of one and `logccdf` from exceeding
# zero at the bound.
_below_mass(d::Truncated, x::Real) = _below_mass(d.untruncated, d.lower, x)
_below_mass(::UnivariateDistribution, lower::Real, x::Real) = x <= lower
function _below_mass(d0::DiscreteUnivariateDistribution, lower::Real, x::Real)
    return x < lower || (x == lower && !insupport(d0, lower))
end

function ccdf(d::Truncated, x::Real)
    if _tp_underflows(d)
        result = exp(logccdf(d, x))
        return min(result, one(result))
    end
    d0 = d.untruncated
    result = if _upper_below_median(d)
        # P(x < X ≤ upper) = P(X ≤ upper) - P(X ≤ x)
        (d.ucdf - cdf(d0, x)) / d.tp
    else
        # P(x < X ≤ upper) = P(X > x) - P(X > upper)
        (ccdf(d0, x) - _ccdf_upper(d)) / d.tp
    end
    result = clamp(result, 0, 1)
    # Special cases for values outside of the support to avoid e.g. NaN issues with `Binomial`
    return if d.lower !== nothing && _below_mass(d, x)
        one(result)
    elseif d.upper !== nothing && x > d.upper
        zero(result)
    else
        result
    end
end

function logccdf(d::Truncated, x::Real)
    d0 = d.untruncated
    result = if _upper_below_median(d)
        # P(x < X ≤ upper) / P(lower ≤ X ≤ upper)
        #   = (1 - P(X ≤ x) / P(X ≤ upper)) / (1 - P(X < lower) / P(X ≤ upper))
        logcdf_upper = _logcdf_upper(d)
        _log1mexp_ratio(logcdf(d0, x), logcdf_upper) - _log1mexp_ratio(d.loglcdf, logcdf_upper)
    else
        # P(x < X ≤ upper) / P(lower ≤ X ≤ upper)
        #   = P(X > x) (1 - P(X > upper) / P(X > x)) / P(lower ≤ X ≤ upper)
        logccdf_x = logccdf(d0, x)
        (logccdf_x - d.logtp) + _log1mexp_ratio(_logccdf_upper(d), logccdf_x)
    end
    # next to a bound, rounding can leave the log probability slightly above zero
    result = min(result, zero(result))
    # Special cases for values outside of the support to avoid e.g. NaN issues with `Binomial`
    return if d.lower !== nothing && _below_mass(d, x)
        zero(result)
    elseif d.upper !== nothing && x > d.upper
        oftype(result, -Inf)
    else
        result
    end
end

## random number generation

function rand(rng::AbstractRNG, d::Truncated)
    d0 = d.untruncated
    tp = d.tp
    lower = d.lower
    upper = d.upper
    if tp > 0.25
        while true
            r = rand(rng, d0)
            if _in_closed_interval(r, lower, upper)
                return r
            end
        end
    elseif tp > sqrt(eps(typeof(float(tp))))
        return quantile(d0, d.lcdf + rand(rng) * d.tp)
    else
        # computation in log-space fixes numerical issues if d.tp is small (#1548); above the
        # median, from the upper tail: P(X > x) = P(X > upper) + U P(lower ≤ X ≤ upper) with the
        # uniform U = exp(-E)
        x = if _lower_above_median(d)
            _invlogccdf(d0, logaddexp(_logccdf_upper(d), d.logtp - randexp(rng)))
        else
            _invlogcdf(d0, logaddexp(d.loglcdf, d.logtp - randexp(rng)))
        end
        return _clamp_to_support(d, x)
    end
end

## show

show(io::IO, d::Truncated) = _showcall(io, "truncated", d.untruncated, d.lower, d.upper)

function _showname(io::IO, d::Truncated)
    print(io, "Truncated ")
    _showname(io, d.untruncated)
end

function _showparams(io::IO, d::Truncated)
    _showparams(io, d.untruncated)
    _showsection(io, "Truncation", _bounds(d.lower, d.upper))
end


### specialized truncated distributions

include(joinpath("truncated", "normal.jl"))
include(joinpath("truncated", "lognormal.jl"))
include(joinpath("truncated", "exponential.jl"))
include(joinpath("truncated", "uniform.jl"))
include(joinpath("truncated", "loguniform.jl"))
include(joinpath("truncated", "discrete_uniform.jl"))

#### Utilities

# utilities to handle closed intervals represented with possibly `nothing` bounds
_in_closed_interval(x::Real, l::Real, u::Real) = l ≤ x ≤ u
_in_closed_interval(x::Real, ::Nothing, u::Real) = x ≤ u
_in_closed_interval(x::Real, l::Real, ::Nothing) = x ≥ l

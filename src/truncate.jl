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

# Overflow-safe integer index helpers for scalable discrete inverse refinement.
_index_dist(a::T, b::T) where {T<:Base.BitSigned} =
    a <= b ? (unsigned(b) - unsigned(a)) : (unsigned(a) - unsigned(b))
_index_dist(a::T, b::T) where {T<:Base.BitUnsigned} =
    a <= b ? (b - a) : (a - b)
_index_dist(a::Integer, b::Integer) = abs(b - a)

function _step_toward(a::T, limit::T, step) where {T<:Base.BitSigned}
    dist = _index_dist(a, limit)
    delta = min(oftype(dist, step), dist)
    return a <= limit ? signed(unsigned(a) + delta) : signed(unsigned(a) - delta)
end
function _step_toward(a::T, limit::T, step) where {T<:Base.BitUnsigned}
    dist = _index_dist(a, limit)
    delta = min(oftype(dist, step), dist)
    return a <= limit ? (a + delta) : (a - delta)
end
function _step_toward(a::Integer, limit::Integer, step)
    dist = abs(limit - a)
    delta = min(oftype(dist, step), dist)
    return a <= limit ? (a + delta) : (a - delta)
end

function _index_midpoint(a::T, b::T) where {T<:Base.BitSigned}
    lo, hi = a <= b ? (a, b) : (b, a)
    return (lo >> 1) + (hi >> 1) + (lo & hi & one(T))
end
function _index_midpoint(a::T, b::T) where {T<:Base.BitUnsigned}
    lo, hi = a <= b ? (a, b) : (b, a)
    return lo + ((hi - lo) >>> 1)
end
function _index_midpoint(a::Integer, b::Integer)
    lo, hi = a <= b ? (a, b) : (b, a)
    return lo + fld(hi - lo, 2)
end

_double_step(step::T) where {T<:Base.BitUnsigned} =
    step <= (typemax(T) >> 1) ? (step << 1) : typemax(T)
_double_step(step::Integer) = step << 1

# Binary search on `[lo, hi]` for the smallest index where a monotone non-decreasing
# predicate holds, or the largest index where a monotone non-increasing predicate holds.
function _first_index_pred(pred::P, lo::I, hi::I) where {P,I<:Integer}
    lo > hi && return nothing
    pred(lo) && return lo
    pred(hi) || return nothing
    while _index_dist(lo, hi) > 1
        mid = _index_midpoint(lo, hi)
        if pred(mid)
            hi = mid
        else
            lo = mid
        end
    end
    return hi
end
function _last_index_pred(pred::P, lo::I, hi::I) where {P,I<:Integer}
    lo > hi && return nothing
    pred(hi) && return hi
    pred(lo) || return nothing
    while _index_dist(lo, hi) > 1
        mid = _index_midpoint(lo, hi)
        if pred(mid)
            lo = mid
        else
            hi = mid
        end
    end
    return lo
end

# Starting at `k_est` between `k_false_side` and `k_true_side`, find the index closest to
# `k_false_side` where `pred` holds (assuming `pred` transitions from false on `k_false_side`
# to true on `k_true_side`). Brackets locally by powers of two before bisecting so distant
# caps such as `typemax(Int64)` are never evaluated unless needed.
function _find_boundary_toward(
    pred::P, k_est::I, k_true_side::I, k_false_side::I
) where {P,I<:Integer}
    if pred(k_est)
        k_est == k_false_side && return k_est
        first_t = k_est
        last_f = k_false_side
        step = one(_index_dist(k_est, k_false_side))
        while true
            probe = _step_toward(first_t, k_false_side, step)
            if pred(probe)
                first_t = probe
                first_t == k_false_side && return first_t
                step = _double_step(step)
            else
                last_f = probe
                break
            end
        end
    else
        k_est == k_true_side && return nothing
        last_f = k_est
        first_t = k_true_side
        step = one(_index_dist(k_est, k_true_side))
        while true
            probe = _step_toward(last_f, k_true_side, step)
            if !pred(probe)
                last_f = probe
                last_f == k_true_side && return nothing
                step = _double_step(step)
            else
                first_t = probe
                break
            end
        end
    end
    while _index_dist(last_f, first_t) > 1
        mid = _index_midpoint(last_f, first_t)
        if pred(mid)
            first_t = mid
        else
            last_f = mid
        end
    end
    return first_t
end

# Search along ordered indices from `i_start` toward `i_limit` (inclusive, in either order)
# for the first valid support point satisfying `cmp(f(d, y), target)`. Checks `i_start`
# first (O(1) for ordinary ±1 ties), then brackets exponentially and bisects (O(log distance)).
# If no valid point up to `i_limit` satisfies `cmp`, returns the furthest valid non-NaN point.
function _search_first_true(
    d::Truncated, x, f::F, cmp::C, target, point::G, i_start::I, i_limit::I
) where {F,C,G,I<:Integer}
    valid, y = point(i_start)
    valid || return x
    vy = f(d, y)
    isnan(vy) && return x
    cmp(vy, target) && return y
    i_start == i_limit && return y

    lo = i_start
    lo_val = y
    hi = i_limit
    hi_val = y
    found_true = false
    step = one(_index_dist(i_start, i_limit))
    while true
        probe = _step_toward(lo, i_limit, step)
        vp_valid, yp = point(probe)
        if !vp_valid
            hi = probe
            break
        end
        vp = f(d, yp)
        if isnan(vp)
            hi = probe
            break
        elseif cmp(vp, target)
            hi = probe
            hi_val = yp
            found_true = true
            break
        else
            lo = probe
            lo_val = yp
            lo == i_limit && return lo_val
            step = _double_step(step)
        end
    end

    while _index_dist(lo, hi) > 1
        mid = _index_midpoint(lo, hi)
        vm_valid, ym = point(mid)
        if !vm_valid
            hi = mid
            found_true = false
            continue
        end
        vm = f(d, ym)
        if isnan(vm)
            hi = mid
            found_true = false
        elseif cmp(vm, target)
            hi = mid
            hi_val = ym
            found_true = true
        else
            lo = mid
            lo_val = ym
        end
    end
    return found_true ? hi_val : lo_val
end

# Search along ordered indices from `i_start` toward `i_limit` (inclusive, in either order)
# for the furthest valid support point still satisfying `cmp(f(d, y), target)`, returning `x`
# if `i_start` itself fails. Checks `i_start` first (O(1) fast path), then brackets
# exponentially and bisects (O(log distance)).
function _search_last_true(
    d::Truncated, x, f::F, cmp::C, target, point::G, i_start::I, i_limit::I
) where {F,C,G,I<:Integer}
    valid, y = point(i_start)
    valid || return x
    vy = f(d, y)
    (isnan(vy) || !cmp(vy, target)) && return x
    i_start == i_limit && return y

    last_true = i_start
    best = y
    first_false = i_limit
    step = one(_index_dist(i_start, i_limit))
    while true
        probe = _step_toward(last_true, i_limit, step)
        vp_valid, yp = point(probe)
        if vp_valid
            vp = f(d, yp)
            if !isnan(vp) && cmp(vp, target)
                last_true = probe
                best = yp
                last_true == i_limit && return best
                step = _double_step(step)
                continue
            end
        end
        first_false = probe
        break
    end

    while _index_dist(last_true, first_false) > 1
        mid = _index_midpoint(last_true, first_false)
        vm_valid, ym = point(mid)
        if vm_valid
            vm = f(d, ym)
            if !isnan(vm) && cmp(vm, target)
                last_true = mid
                best = ym
                continue
            end
        end
        first_false = mid
    end
    return best
end

function _integer_index_range_capped(
    ::Type{I}, x::Real, min_x::Real, max_x::Real, lo_cap::I, hi_cap::I, forward::Bool
) where {I<:Integer}
    (isnan(min_x) || isnan(max_x)) && return nothing
    min_x > hi_cap && return nothing
    max_x < lo_cap && return nothing
    lo_k = min_x <= lo_cap ? lo_cap : ceil(I, min_x)
    hi_k = max_x >= hi_cap ? hi_cap : floor(I, max_x)
    lo_k > hi_k && return nothing
    if forward
        x >= hi_cap && return nothing
        i_next = isinteger(x) ? convert(I, x) + one(I) : ceil(I, x)
        i_start = max(lo_k, i_next)
        return i_start > hi_k ? nothing : (i_start, hi_k)
    else
        x <= lo_cap && return nothing
        i_prev = isinteger(x) ? convert(I, x) - one(I) : floor(I, x)
        i_start = min(hi_k, i_prev)
        return i_start < lo_k ? nothing : (i_start, lo_k)
    end
end
_integer_index_range(x::T, min_x::Real, max_x::Real, forward::Bool) where {T<:Base.BitInteger} =
    _integer_index_range_capped(T, x, min_x, max_x, typemin(T), typemax(T), forward)
function _integer_index_range(x::T, min_x::Real, max_x::Real, forward::Bool) where {T<:Base.IEEEFloat}
    max_int = maxintfloat(T)
    abs(x) > max_int && return nothing
    hi_cap = Int64(max_int)
    return _integer_index_range_capped(Int64, x, min_x, max_x, -hi_cap, hi_cap, forward)
end
function _integer_index_range(x::AbstractFloat, min_x::Real, max_x::Real, forward::Bool)
    max_int = maxintfloat(x)
    abs(x) > max_int && return nothing
    hi_cap = BigInt(max_int)
    return _integer_index_range_capped(BigInt, x, min_x, max_x, -hi_cap, hi_cap, forward)
end
_integer_index_range(x::Real, min_x::Real, max_x::Real, forward::Bool) =
    _integer_index_range_capped(Int64, x, min_x, max_x, typemin(Int64), typemax(Int64), forward)

function _with_discrete_axis(
    cb::CB, d0::DiscreteNonParametric, x, min_x, max_x, forward::Bool
) where {CB}
    xs = support(d0)
    lo_idx = searchsortedfirst(xs, min_x)
    hi_idx = searchsortedlast(xs, max_x)
    lo_idx > hi_idx && return nothing
    point = i -> (true, oftype(x, xs[i]))
    if forward
        i_start = max(lo_idx, searchsortedlast(xs, x) + 1)
        i_start > hi_idx && return nothing
        return cb(point, i_start, hi_idx)
    else
        i_start = min(hi_idx, searchsortedfirst(xs, x) - 1)
        i_start < lo_idx && return nothing
        return cb(point, i_start, lo_idx)
    end
end

function _with_affine_rho_axis(
    cb::CB, μ, σ, ρ::DiscreteNonParametric, x, min_x, max_x, forward::Bool
) where {CB}
    xs = support(ρ)
    lo_all = firstindex(xs)
    hi_all = lastindex(xs)
    lo_all > hi_all && return nothing
    val_at = i -> oftype(x, μ + σ * xs[i])
    point = i -> (true, val_at(i))
    if σ > 0
        lo_i = _first_index_pred(i -> val_at(i) >= min_x, lo_all, hi_all)
        lo_i === nothing && return nothing
        hi_i = _last_index_pred(i -> val_at(i) <= max_x, lo_i, hi_all)
        hi_i === nothing && return nothing
        if forward
            i_start = _first_index_pred(i -> val_at(i) > x, lo_i, hi_i)
            i_start === nothing && return nothing
            return cb(point, i_start, hi_i)
        else
            i_start = _last_index_pred(i -> val_at(i) < x, lo_i, hi_i)
            i_start === nothing && return nothing
            return cb(point, i_start, lo_i)
        end
    else
        lo_i = _first_index_pred(i -> val_at(i) <= max_x, lo_all, hi_all)
        lo_i === nothing && return nothing
        hi_i = _last_index_pred(i -> val_at(i) >= min_x, lo_i, hi_all)
        hi_i === nothing && return nothing
        if forward
            i_start = _last_index_pred(i -> val_at(i) > x, lo_i, hi_i)
            i_start === nothing && return nothing
            return cb(point, i_start, lo_i)
        else
            i_start = _first_index_pred(i -> val_at(i) < x, lo_i, hi_i)
            i_start === nothing && return nothing
            return cb(point, i_start, hi_i)
        end
    end
end

_clamp_round_int64(z::Real, lo::Int64, hi::Int64) =
    z <= lo ? lo : z >= hi ? hi : round(Int64, z)

_affine_cmp_val(μ::Base.BitInteger, σ::Base.BitInteger, k::Int64, ::Base.BitInteger) =
    widen(μ) + widen(σ) * widen(k)
_affine_cmp_val(μ, σ, k::Int64, x) = oftype(x, μ + σ * k)

function _affine_safe_point(
    μ::Base.BitInteger, σ::Base.BitInteger, k::Int64, x::T, ρ, min_x, max_x
) where {T<:Base.BitInteger}
    insupport(ρ, k) || return (false, x)
    yw = widen(μ) + widen(σ) * widen(k)
    if typemin(T) <= yw <= typemax(T)
        y = T(yw)
        return (min_x <= y <= max_x, y)
    end
    return (false, x)
end
function _affine_safe_point(μ, σ, k::Int64, x, ρ, min_x, max_x)
    insupport(ρ, k) || return (false, x)
    y = oftype(x, μ + σ * k)
    return (isfinite(y) && min_x <= y <= max_x, y)
end

function _with_affine_rho_axis(
    cb::CB, μ, σ, ρ::DiscreteUnivariateDistribution, x, min_x, max_x, forward::Bool
) where {CB}
    (isfinite(μ) && isfinite(σ)) || return nothing
    min_ρ, max_ρ = extrema(ρ)
    (isnan(min_ρ) || isnan(max_ρ)) && return nothing
    min_ρ > typemax(Int64) && return nothing
    max_ρ < typemin(Int64) && return nothing
    lo_ρ = min_ρ <= typemin(Int64) ? typemin(Int64) : ceil(Int64, min_ρ)
    hi_ρ = max_ρ >= typemax(Int64) ? typemax(Int64) : floor(Int64, max_ρ)
    lo_ρ > hi_ρ && return nothing

    z_x = (float(x) - float(μ)) / float(σ)
    isfinite(z_x) || return nothing
    k_est = _clamp_round_int64(z_x, lo_ρ, hi_ρ)
    point = k -> _affine_safe_point(μ, σ, k, x, ρ, min_x, max_x)

    increasing = (σ > 0) == forward
    k_true, k_false = increasing ? (hi_ρ, lo_ρ) : (lo_ρ, hi_ρ)
    k_start = if forward
        _find_boundary_toward(k -> _affine_cmp_val(μ, σ, k, x) > x, k_est, k_true, k_false)
    else
        _find_boundary_toward(k -> _affine_cmp_val(μ, σ, k, x) < x, k_est, k_true, k_false)
    end
    k_start === nothing && return nothing

    bound = forward ? max_x : min_x
    k_limit = if isfinite(bound)
        z_b = (float(bound) - float(μ)) / float(σ)
        isfinite(z_b) || return nothing
        k_b = increasing ? _clamp_round_int64(z_b, k_start, hi_ρ) : _clamp_round_int64(z_b, lo_ρ, k_start)
        if forward
            _find_boundary_toward(k -> _affine_cmp_val(μ, σ, k, x) <= max_x, k_b, k_start, k_true)
        else
            _find_boundary_toward(k -> _affine_cmp_val(μ, σ, k, x) >= min_x, k_b, k_start, k_true)
        end
    else
        k_true
    end
    k_limit === nothing && return nothing
    return cb(point, k_start, k_limit)
end

function _with_discrete_axis(
    cb::CB, d0::DiscreteUnivariateDistribution, x, min_x, max_x, forward::Bool
) where {CB}
    bounds = _integer_index_range(x, min_x, max_x, forward)
    bounds === nothing && return nothing
    i_start, i_limit = bounds
    point = k -> (y = oftype(x, k); (insupport(d0, y), y))
    return cb(point, i_start, i_limit)
end

function _refine_single_atom(d::Truncated, x, y, f::F, cmp::C, target, min_x, max_x, forward::Bool) where {F,C}
    if forward
        (y > x && y <= max_x) || return x
        vy = f(d, y)
        return isnan(vy) ? x : y
    else
        (y < x && y >= min_x) || return x
        vy = f(d, y)
        return (!isnan(vy) && cmp(vy, target)) ? y : x
    end
end

function _refine_discrete_quantile_d0(
    d::Truncated, d0::DiscreteAffineDistribution, x, f::F, cmp::C, target,
    min_x, max_x, forward::Bool,
) where {F,C}
    μ, σ, ρ = d0.μ, d0.σ, d0.ρ
    while ρ isa DiscreteAffineDistribution
        μ = μ + σ * ρ.μ
        σ = σ * ρ.σ
        ρ = ρ.ρ
    end
    if iszero(σ)
        return _refine_single_atom(d, x, oftype(x, μ), f, cmp, target, min_x, max_x, forward)
    elseif ρ isa Dirac
        return _refine_single_atom(d, x, oftype(x, μ + σ * ρ.value), f, cmp, target, min_x, max_x, forward)
    end
    res = _with_affine_rho_axis(μ, σ, ρ, x, min_x, max_x, forward) do point, i_start, i_limit
        forward ?
            _search_first_true(d, x, f, cmp, target, point, i_start, i_limit) :
            _search_last_true(d, x, f, cmp, target, point, i_start, i_limit)
    end
    return res === nothing ? x : res
end

function _refine_discrete_quantile_d0(
    d::Truncated, d0::DiscreteUnivariateDistribution, x, f::F, cmp::C, target,
    min_x, max_x, forward::Bool,
) where {F,C}
    res = _with_discrete_axis(d0, x, min_x, max_x, forward) do point, i_start, i_limit
        forward ?
            _search_first_true(d, x, f, cmp, target, point, i_start, i_limit) :
            _search_last_true(d, x, f, cmp, target, point, i_start, i_limit)
    end
    return res === nothing ? x : res
end

# Determine whether an evaluated tie `f(d, x) == target` spans multiple support atoms with
# real positive mass (as opposed to an isolated evaluated tie or a genuine zero-mass run).
function _has_positive_plateau_indexed(
    d::Truncated, d0::DiscreteUnivariateDistribution, x,
    f::F, target, alt_f::AF, point::G, i_start::I, i_limit::I
) where {F,AF,G,I<:Integer}
    valid, x_next = point(i_start)
    valid || return false
    v_next = f(d, x_next)
    (isnan(v_next) || v_next != target) && return false
    logpdf(d0, x_next) > -Inf && return true
    x_hi = i_start == i_limit ? x_next :
        _search_last_true(d, x_next, f, ==, target, point, _step_toward(i_start, i_limit, 1), i_limit)
    a_lo = alt_f(d, x)
    a_hi = alt_f(d, x_hi)
    return !isnan(a_lo) && !isnan(a_hi) && a_lo != a_hi
end

_has_positive_plateau(::Truncated, ::Dirac, x, f, target, alt_f) = false
function _has_positive_plateau(
    d::Truncated, d0::DiscreteAffineDistribution, x, f::F, target, alt_f::AF
) where {F,AF}
    μ, σ, ρ = d0.μ, d0.σ, d0.ρ
    while ρ isa DiscreteAffineDistribution
        μ = μ + σ * ρ.μ
        σ = σ * ρ.σ
        ρ = ρ.ρ
    end
    (iszero(σ) || ρ isa Dirac) && return false
    min_x, max_x = extrema(d)
    res = _with_affine_rho_axis(μ, σ, ρ, x, min_x, max_x, true) do point, i_start, i_limit
        _has_positive_plateau_indexed(d, d0, x, f, target, alt_f, point, i_start, i_limit)
    end
    return res === true
end
function _has_positive_plateau(
    d::Truncated, d0::DiscreteUnivariateDistribution, x, f::F, target, alt_f::AF
) where {F,AF}
    min_x, max_x = extrema(d)
    res = _with_discrete_axis(d0, x, min_x, max_x, true) do point, i_start, i_limit
        _has_positive_plateau_indexed(d, d0, x, f, target, alt_f, point, i_start, i_limit)
    end
    return res === true
end

# Refine a discrete truncated inverse candidate `x` in the caller's own probability or
# log-probability coordinate so it is the smallest support atom of `d` satisfying
# `cmp(f(d, y), target)`. Mapping through log-probabilities and back can overshoot or
# undershoot an exact discrete jump by a rounding step; checking `f(d, y)` directly distinguishes
# ties from adjacent floats without introducing a tolerance, while exponential bracketing and
# bisection over ordered support indices keep large zero-mass runs logarithmic.
_refine_discrete_quantile(::Truncated, x, f, cmp, target) = x
_refine_discrete_quantile(::Truncated{<:Dirac}, x, f, cmp, target) = x
function _refine_discrete_quantile(
    d::Truncated{<:DiscreteUnivariateDistribution}, x, f::F, cmp::C, target
) where {F,C}
    (isfinite(d.logtp) && isfinite(x) && !isnan(target)) || return x
    v = f(d, x)
    isnan(v) && return x
    min_x, max_x = extrema(d)
    return _refine_discrete_quantile_d0(
        d, d.untruncated, x, f, cmp, target, min_x, max_x, !cmp(v, target)
    )
end

_tail_underflows(d::Truncated, prob::AbstractFloat) =
    prob < floatmin(prob) || (!_tp_underflows(d) && d.tp * prob < floatmin(prob))

# Refine first in the caller's own coordinate; if that lands on an evaluated tie in a
# severe-quantization extreme tail or inside an ambiguous positive-mass plateau (while
# leaving isolated evaluated ties and genuine zero-mass runs untouched), re-refine in the
# higher-precision complementary/log tail starting from `_quantile`'s candidate `x0`.
function _refine_with_tail_fallback(
    d::Truncated{<:DiscreteUnivariateDistribution}, x0,
    f::F, cmp::C, target,
    alt_f::AF, alt_cmp::AC, alt_target,
    extreme_tail::Bool,
) where {F,C,AF,AC}
    x = _refine_discrete_quantile(d, x0, f, cmp, target)
    (isfinite(d.logtp) && isfinite(x) && !isnan(target)) || return x
    v = f(d, x)
    (isnan(v) || v != target) && return x
    if extreme_tail || _has_positive_plateau(d, d.untruncated, x, f, target, alt_f)
        return _refine_discrete_quantile(d, x0, alt_f, alt_cmp, alt_target)
    end
    return x
end

# Refine discrete truncated inverses in the caller's own coordinate while preserving both
# endpoints (`0` and `1`), using log-tail space when the small tail underflows/is subnormal,
# and disambiguating positive-mass rounded plateaus or extreme-tail ties via the smaller tail.
_refine_quantile(::Truncated, x, p) = x
function _refine_quantile(d::Truncated{<:DiscreteUnivariateDistribution}, x, p::Real)
    zero(p) < p < one(p) || return x
    if p <= one(p) / 2
        if p isa AbstractFloat && _tail_underflows(d, p)
            return _refine_discrete_quantile(d, x, logcdf, >=, log(p))
        end
        return _refine_discrete_quantile(d, x, cdf, >=, p)
    else
        q = one(p) - p
        if q isa AbstractFloat && _tail_underflows(d, q)
            return _refine_discrete_quantile(d, x, logccdf, <=, log(q))
        end
        extreme = q isa AbstractFloat && q < sqrt(eps(one(p)))
        return _refine_with_tail_fallback(d, x, cdf, >=, p, ccdf, <=, q, extreme)
    end
end

_refine_cquantile(::Truncated, x, q) = x
function _refine_cquantile(d::Truncated{<:DiscreteUnivariateDistribution}, x, q::Real)
    zero(q) < q < one(q) || return x
    if q <= one(q) / 2
        if q isa AbstractFloat && _tail_underflows(d, q)
            return _refine_discrete_quantile(d, x, logccdf, <=, log(q))
        end
        return _refine_discrete_quantile(d, x, ccdf, <=, q)
    else
        p = one(q) - q
        if p isa AbstractFloat && _tail_underflows(d, p)
            return _refine_discrete_quantile(d, x, logcdf, >=, log(p))
        end
        extreme = p isa AbstractFloat && p < sqrt(eps(one(q)))
        return _refine_with_tail_fallback(d, x, ccdf, <=, q, cdf, >=, p, extreme)
    end
end

_refine_invlogcdf(::Truncated, x, lp) = x
function _refine_invlogcdf(d::Truncated{<:DiscreteUnivariateDistribution}, x, lp::Real)
    oftype(lp, -Inf) < lp < zero(lp) || return x
    if lp isa AbstractFloat
        if lp > -floatmin(lp)
            return _refine_discrete_quantile(d, x, logccdf, <=, log1mexp(lp))
        elseif lp > -oftype(lp, logtwo)
            extreme = lp > -sqrt(eps(one(lp)))
            return _refine_with_tail_fallback(d, x, logcdf, >=, lp, logccdf, <=, log1mexp(lp), extreme)
        end
    end
    return _refine_discrete_quantile(d, x, logcdf, >=, lp)
end

_refine_invlogccdf(::Truncated, x, lq) = x
function _refine_invlogccdf(d::Truncated{<:DiscreteUnivariateDistribution}, x, lq::Real)
    oftype(lq, -Inf) < lq < zero(lq) || return x
    if lq isa AbstractFloat
        if lq > -floatmin(lq)
            return _refine_discrete_quantile(d, x, logcdf, >=, log1mexp(lq))
        elseif lq > -oftype(lq, logtwo)
            extreme = lq > -sqrt(eps(one(lq)))
            return _refine_with_tail_fallback(d, x, logccdf, <=, lq, logcdf, >=, log1mexp(lq), extreme)
        end
    end
    return _refine_discrete_quantile(d, x, logccdf, <=, lq)
end

# the probabilities are promoted with `logtp` first, so that e.g. a `Float32` probability does
# not limit the precision of a `Float64` distribution's quantile
function quantile(d::Truncated, p::Real)
    p, _ = promote(p, d.logtp)
    x = _quantile(d, log(p), log1p(-p))
    return _refine_quantile(d, x, p)
end
function cquantile(d::Truncated, q::Real)
    q, _ = promote(q, d.logtp)
    x = _quantile(d, log1p(-q), log(q))
    return _refine_cquantile(d, x, q)
end
function invlogcdf(d::Truncated, lp::Real)
    lp, _ = promote(lp, d.logtp)
    x = _quantile(d, lp, log1mexp(lp))
    return _refine_invlogcdf(d, x, lp)
end
function invlogccdf(d::Truncated, lq::Real)
    lq, _ = promote(lq, d.logtp)
    x = _quantile(d, log1mexp(lq), lq)
    return _refine_invlogccdf(d, x, lq)
end

pdf(d::Truncated, x::Real) = exp(logpdf(d, x))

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

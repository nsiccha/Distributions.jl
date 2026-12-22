# Testing discrete univariate distributions

module TestTruncate

using Distributions
using ForwardDiff: Dual, ForwardDiff
using Random: MersenneTwister
using StatsFuns
import JSON
using Test
using ..Main: fdm

function verify_and_test_drive(jsonfile, selected, n_tsamples::Int,lower::Int,upper::Int)
    R = JSON.parsefile(jsonfile)
    for dct in R
        ex = dct["expr"]
        dsym = Symbol(dct["dtype"])
        if dsym in [:Skellam, :NormalInverseGaussian]
            continue
        end

        dname = string(dsym)

        dsymt = Symbol("truncated($(dct["dtype"]),$lower,$upper")
        dnamet = string(dsym)

        # test whether it is included in the selected list
        # or all are selected (when selected is empty)
        if !isempty(selected) && !(dname in selected)
            continue
        end

        # perform testing
        d0 = eval(Meta.parse(ex))
        if minimum(d0) > lower || maximum(d0) < upper
            continue
        end

        println("    testing truncated(", ex, ", ", lower, ", ", upper, ")")
        d = truncated(d0,lower,upper)
        if d0 isa Uniform
            @test d isa Uniform
            @test minimum(d) == lower
            @test maximum(d) == upper
        elseif d0 isa DiscreteUniform
            @test d isa DiscreteUniform
            @test minimum(d) == lower
            @test maximum(d) == upper
        else
            @test d isa Truncated
            verify_and_test(d, dct, n_tsamples)
        end
    end
end


_parse_x(d::DiscreteUnivariateDistribution, x) = round(Int, x)
_parse_x(d::ContinuousUnivariateDistribution, x) = Float64(x)

_json_value(x::Number) = x

_json_value(x::AbstractString) =
    x == "inf" ? Inf :
    x == "-inf" ? -Inf :
    x == "nan" ? NaN :
    error("Invalid numerical value: $x")

function verify_and_test(d::UnivariateDistribution, dct::AbstractDict, n_tsamples::Int)
    # verify stats
    @test minimum(d) ≈ max(_json_value(dct["minimum"]),d.lower)
    @test maximum(d) ≈ min(_json_value(dct["maximum"]),d.upper)
    @test extrema(d) == (minimum(d), maximum(d))
    @test d == deepcopy(d)

    # verify logpdf and cdf at certain points
    pts = dct["points"]
    for pt in pts
        x = _parse_x(d, pt["x"])
        lp = d.lower <= x <= d.upper ? Float64(pt["logpdf"]) - d.logtp : -Inf
        cf = x < d.lower ? 0.0 : x >= d.upper ? 1.0 : (Float64(pt["cdf"]) - d.lcdf)/d.tp
        if !isa(d, Distributions.Truncated{Distributions.StudentizedRange{Float64},Distributions.Continuous})
            @test logpdf(d, x) ≈ lp atol=sqrt(eps())
        end
        @test cdf(d, x) ≈ cf atol=sqrt(eps())
        # NOTE: some distributions use pdf() in StatsFuns.jl which have no generic support yet
        if !any(T -> d isa T, [Distributions.Truncated{Distributions.NoncentralChisq{Float64},Distributions.Continuous, Float64},
                           Distributions.Truncated{Distributions.NoncentralF{Float64},Distributions.Continuous, Float64},
                           Distributions.Truncated{Distributions.NoncentralT{Float64},Distributions.Continuous, Float64},
                           Distributions.Truncated{Distributions.StudentizedRange{Float64},Distributions.Continuous, Float64},
                           Distributions.Truncated{Distributions.Rician{Float64},Distributions.Continuous, Float64},
                           Distributions.Truncated{Distributions.Hypergeometric,Distributions.Discrete, Float64}])
            @test isapprox(logpdf(d, Dual(float(x))), lp, atol=sqrt(eps()))
        end
        # NOTE: this test is disabled as StatsFuns.jl doesn't have generic support for cdf()
        # @test isapprox(cdf(d, Dual(x))   , cf, atol=sqrt(eps()))
    end

    # test if truncated quantile function can be evaluated consistently for different types at certain points
    @test isapprox(quantile(d, 0), quantile(d, Float32(0)))
    @test isapprox(quantile(d, 1), quantile(d, Float32(1.0)))
    @test isapprox(quantile(d, Float64(0.3)), quantile(d, Float32(0.3)))
    @test isapprox(quantile(d, Float64(0.7)), quantile(d, Float32(0.7)))

    try
        m = mgf(d,0.0)
        @test m == 1.0
        m = mgf(d,Dual(0.0))
        @test m == 1.0
    catch e
        isa(e, MethodError) || throw(e)
    end
    try
        c = cf(d,0.0)
        @test c == 1.0
        c = cf(d,Dual(0.0))
        @test c == 1.0
        # test some extra values: should all be well-defined
        for t in (0.1,-0.1,1.0,-1.0)
            @test !isnan(cf(d,t))
            @test !isnan(cf(d,Dual(t)))
        end
    catch e
        isa(e, MethodError) || throw(e)
    end

    # generic testing
    if isa(d, Cosine)
        n_tsamples = floor(Int, n_tsamples / 10)
    end
end

# default methods
for (μ, lower, upper) in [(0, -1, 1), (1, 2, 4)]
    d = truncated(Normal(μ, 1), lower, upper)
    @test d.untruncated === Normal(μ, 1)
    @test d.lower == lower
    @test d.upper == upper
    @test truncated(Normal(μ, 1); lower=lower, upper=upper) === d
end
for bound in (-2, 1)
    d = @test_deprecated Distributions.Truncated(Normal(), Float64(bound), Inf)
    @test truncated(Normal(); lower=bound, upper=Inf) == d

    d_nothing = truncated(Normal(); lower=bound)
    @test truncated(Normal(); lower=bound, upper=nothing) == d_nothing
    @test extrema(d_nothing) == promote(bound, Inf)

    d = @test_deprecated Distributions.Truncated(Normal(), -Inf, Float64(bound))
    @test truncated(Normal(); lower=-Inf, upper=bound) == d

    d_nothing = truncated(Normal(); upper=bound)
    @test truncated(Normal(); lower=nothing, upper=bound) == d_nothing
    @test extrema(d_nothing) == promote(-Inf, bound)
end
@test truncated(Normal()) === Normal()

## main

for c in ["discrete",
          "continuous"]

    title = string(uppercase(c[1]), c[2:end])
    println("    [$title]")
    println("    ------------")
    jsonfile = joinpath(@__DIR__, "ref", "$(c)_test.ref.json")
    verify_and_test_drive(jsonfile, ARGS, 10^6,3,5)
    println()
end

## automatic differentiation

f = x -> logpdf(truncated(Normal(x[1], x[2]), x[3], x[4]), mean(x))
at = [0.0, 1.0, 0.0, 1.0]
@test isapprox(ForwardDiff.gradient(f, at), fdm(f, at), atol=1e-6)

    @testset "errors" begin
        @test_throws ErrorException truncated(Normal(), 1, 0)
        @test_throws DomainError truncated(Uniform(), 1, 2)
        @test_throws ErrorException truncated(Exponential(), 3, 1)
    end

    @testset "#1328" begin
        dist = Poisson(2.0)
        dist_zeroinflated = MixtureModel([Dirac(0.0), dist], [0.4, 0.6])
        dist_zerotruncated = truncated(dist; lower=1)
        dist_zeromodified = MixtureModel([Dirac(0.0), dist_zerotruncated], [0.4, 0.6])

        @test logsumexp(logpdf(dist, x) for x in 0:1000) ≈ 0 atol=1e-15
        @test logsumexp(logpdf(dist_zeroinflated, x) for x in 0:1000) ≈ 0 atol=1e-15
        @test logsumexp(logpdf(dist_zerotruncated, x) for x in 0:1000) ≈ 0 atol=1e-15
        @test logsumexp(logpdf(dist_zeromodified, x) for x in 0:1000) ≈ 0 atol=1e-15
    end
end

@testset "show" begin
    # the display is tested in test/show.jl
    @test repr(truncated(Normal(), 2.0, 3.0)) == "truncated(Normal(0.0, 1.0), 2.0, 3.0)"
end

@testset "sampling with small mass (#1548)" begin
    d = truncated(Beta(10, 100); lower=0.5)
    x = rand(d, 10_000)
    @test mean(x) ≈ 0.5 atol=0.05
end

@testset "quantile examples (#1726)" begin
  d_narrow = truncated(Normal(0, 0.01), -1, 1.2)

  # prior to patch #1727 this was offering either ±Inf
  @test quantile(d_narrow, 1) ≤ d_narrow.upper && quantile(d_narrow, 1) ≈ d_narrow.upper
  @test quantile(d_narrow, 0) ≥ d_narrow.lower && quantile(d_narrow, 0) ≈ d_narrow.lower

  @test isa(quantile(d_narrow, ForwardDiff.Dual(0., 0.)), ForwardDiff.Dual)

  d = truncated(Normal(0, 2), 0, 1)

  # prior to patch #1727 this was offering 1.0000000000000002 > 1.
  @test quantile(d, 1) ≤ d.upper && quantile(d, 1) ≈ d.upper

  @test isa(quantile(d, ForwardDiff.Dual(1.,0.)), ForwardDiff.Dual)
end

@testset "cdf outside of [0, 1] (#1854)" begin
    dist = truncated(Normal(2.5, 0.2); lower=0.0)
    @test @inferred(cdf(dist, 3.741058503233821e-17)) === 0.0
    @test @inferred(ccdf(dist, 3.741058503233821e-17)) === 1.0
    @test @inferred(cdf(dist, 1.4354474178676617e-18)) === 0.0
    @test @inferred(ccdf(dist, 1.4354474178676617e-18)) === 1.0
    @test @inferred(cdf(dist, 8.834854780587132e-18)) === 0.0
    @test @inferred(ccdf(dist, 8.834854780587132e-18)) === 1.0

    μ, σ, lower, upper = 2.122039143928797, 0.07327367710864985, 1.9521656132878236, 2.8274429454898398
    dist = truncated(Normal(μ, σ); lower = lower, upper = upper)
    @test @inferred(cdf(dist, 2.82)) === 1.0
    # P(X > 2.82 | lower ≤ X ≤ upper) is about 5.2e-22, not zero: the upper tail is evaluated from
    # P(X > x), which does not round to zero the way 1 - P(X ≤ x) does
    ccdf_ref = setprecision(BigFloat, 256) do
        Q(x) = erfc((big(x) - big(μ)) / (big(σ) * sqrt(big(2)))) / 2
        (Q(2.82) - Q(upper)) / (Q(lower) - Q(upper))
    end
    @test @inferred(ccdf(dist, 2.82)) ≈ Float64(ccdf_ref) rtol=1e-12
end

@testset "ccdf at the lower bound" begin
    # A distribution without mass at the lower bound has P(X > lower | lower ≤ X ≤ upper) = 1.
    # The ratio of the two tail probabilities that gives the values above the bound equals one
    # only up to rounding there: it can fall short of one, and its logarithm can exceed zero.
    # The values at the bound are therefore exact.
    @testset "$d" for d in (
        truncated(Normal(); lower=-30.0), truncated(Normal(); lower=-1.0),
        truncated(Normal(); lower=1.0), truncated(Normal(); lower=3.0),
        truncated(Normal(); lower=10.0), truncated(Normal(); lower=30.0),
        truncated(Normal(), 8.0, 9.0),
        truncated(Normal(), -1.0, 2.0), truncated(Normal(), -0.3, 0.1),
        truncated(Normal(), 20.0, 40.0), truncated(LogNormal(), 5.0, 50.0),
        truncated(Beta(2.0, 5.0), 0.2, 0.7), truncated(TDist(3.0), 4.0, 6.0),
        truncated(Cauchy(); lower=100.0), truncated(Normal(0.0f0, 1.0f0); lower=3.0f0),
        # discrete distributions whose lower bound is not a point of their support
        truncated(Poisson(2.0); lower=1.5), truncated(Binomial(10, 0.3), 2.5, 7.5),
    )
        l = d.lower
        @test @inferred(ccdf(d, l)) == 1
        @test @inferred(logccdf(d, l)) == 0
        @test ccdf(d, prevfloat(l)) == 1
        @test logccdf(d, prevfloat(l)) == 0
        # next to the bounds the values stay probabilities
        xs = if d.untruncated isa DiscreteUnivariateDistribution
            float.(minimum(d):min(maximum(d), minimum(d) + 10))
        else
            ks = (1, 2, 5, 17, 100, 10_000)
            u = d.upper
            vcat([nextfloat(l, k) for k in ks], u === nothing ? typeof(l)[] : [prevfloat(u, k) for k in ks])
        end
        for x in xs
            @test 0 <= ccdf(d, x) <= 1
            @test 0 <= cdf(d, x) <= 1
            @test logccdf(d, x) <= 0
            @test logcdf(d, x) <= 0
        end
    end

    # a discrete distribution keeps its mass at the lower bound out of the strict upper tail
    p = Poisson(2.0)
    d = truncated(p; lower=2)
    ref = ccdf(p, 2) / ccdf(p, 1)
    @test ref < 1
    @test ccdf(d, 2) ≈ ref
    @test logccdf(d, 2) ≈ log(ref)
    @test ccdf(d, 1) === 1.0
    @test logccdf(d, 1) === 0.0
end

@testset "distribution functions, quantiles and samples in deep tails" begin
    # Far in a tail, P(X ≤ bound) rounds to one or underflows, so cdf, ccdf, their logarithms,
    # quantile and rand have to work from log probabilities and, above the median, from the upper
    # tail P(X > x) of the untruncated distribution. The references are the closed forms of the
    # tails in BigFloat.
    setprecision(BigFloat, 2048) do
        Q(z) = erfc(z / sqrt(big(2))) / 2                    # P(Z > z) for a standard normal Z
        # P(X > x) for X ~ d0
        S(d0::Normal, x) = Q((big(x) - big(d0.μ)) / big(d0.σ))
        S(d0::LogNormal, x) = Q((log(big(x)) - big(d0.μ)) / big(d0.σ))
        S(d0::Gamma, x) = (1 + big(x)) * exp(-big(x))        # shape 2, scale 1
        S(d0::Poisson, k) = 1 - exp(-big(d0.λ)) * sum(big(d0.λ)^i / factorial(big(i)) for i in 0:Int(k))
        # P(X ≥ x) for X ~ d0
        Sincl(d0::DiscreteUnivariateDistribution, k) = S(d0, k - 1)
        Sincl(d0, x) = S(d0, x)
        # the mass of the untruncated distribution from `lower` on, and above `upper`
        mass_from(d0, ::Nothing) = big(1)
        mass_from(d0, lower) = Sincl(d0, lower)
        mass_above(d0, ::Nothing) = big(0)
        mass_above(d0, upper) = S(d0, upper)

        rng = MersenneTwister(2024)
        for (d0, lower, upper, xs, rtol) in (
            (Normal(), 8.0, 9.0, (8.1, 8.5, 8.9), 1e-13),                     # issue #2089
            (Normal(), 40.0, nothing, (40.01, 40.1, 40.5), 1e-11),
            (Normal(), 40.0, 41.0, (40.01, 40.5, 40.99), 1e-11),
            (Normal(), nothing, -40.0, (-40.5, -40.1, -40.01), 1e-11),
            (Normal(), -41.0, -40.0, (-40.99, -40.5, -40.01), 1e-11),
            (Normal(), -1.0, 10.0, (0.0, 5.0, 9.0), 1e-12),                   # only the upper bound in a tail
            (LogNormal(-40.0, 1.0), 1.0, nothing, (1.01, 1.1), 1e-11),
            (LogNormal(-3.0, 0.2), 1.0, nothing, (1.01, 1.05), 1e-12),
            (LogNormal(-8.0, 1.0), 1.0, exp(1.0), (1.1, 2.0), 1e-13),
            (Gamma(2.0, 1.0), 200.0, nothing, (200.5, 201.0, 205.0), 1e-11),
            (Poisson(2.0), 100, nothing, (100, 101, 103), 1e-10),
        )
            d = truncated(d0, lower, upper)
            tp = mass_from(d0, lower) - mass_above(d0, upper)
            @test d.logtp ≈ Float64(log(tp)) rtol=rtol
            for x in xs
                cdf_ref = (mass_from(d0, lower) - S(d0, x)) / tp
                ccdf_ref = (S(d0, x) - mass_above(d0, upper)) / tp
                @test cdf(d, x) ≈ Float64(cdf_ref) rtol=rtol
                @test ccdf(d, x) ≈ Float64(ccdf_ref) rtol=rtol
                @test cdf(d, x) + ccdf(d, x) ≈ 1 rtol=rtol
                @test logcdf(d, x) ≈ Float64(log(cdf_ref)) atol=rtol
                @test logccdf(d, x) ≈ Float64(log(ccdf_ref)) atol=rtol
                @test pdf(d, x) > 0
                @test pdf(d, x) ≈ exp(logpdf(d, x)) rtol=1e-14
                # the quantiles invert the distribution functions where the probability is not
                # within rounding of 0 or 1
                p = cdf(d, x)
                if d0 isa ContinuousUnivariateDistribution && 1e-10 < p < 1 - 1e-10
                    @test quantile(d, p) ≈ x rtol=1e-8 atol=1e-8
                    @test cquantile(d, ccdf(d, x)) ≈ x rtol=1e-8 atol=1e-8
                    @test invlogcdf(d, logcdf(d, x)) ≈ x rtol=1e-8 atol=1e-8
                    @test invlogccdf(d, logccdf(d, x)) ≈ x rtol=1e-8 atol=1e-8
                end
            end

            @test minimum(d) <= quantile(d, 0) ≈ minimum(d)
            if d0 isa ContinuousUnivariateDistribution || isfinite(maximum(d))
                # (an integer quantile cannot represent an infinite maximum)
                @test maximum(d) >= quantile(d, 1) ≈ maximum(d)
            end
            m = median(d)
            @test minimum(d) <= m <= maximum(d)
            if d0 isa ContinuousUnivariateDistribution
                @test cdf(d, m) ≈ 0.5 rtol=1e-8
                for p in (0.01, 0.3, 0.9, 0.999)
                    @test cdf(d, quantile(d, p)) ≈ p rtol=1e-8
                end
            else
                @test cdf(d, m) >= 0.5 && cdf(d, m - 1) < 0.5
            end

            x = rand(rng, d, 10_000)
            @test all(isfinite, x)
            @test all(xi -> insupport(d, xi), x)
            if d0 isa ContinuousUnivariateDistribution
                for p in (0.1, 0.5, 0.9)
                    @test mean(x .<= quantile(d, p)) ≈ p atol=0.03
                end
            else
                @test mean(x .== minimum(d)) ≈ pdf(d, minimum(d)) atol=0.03
            end
        end
    end
end

@testset "mass of a truncation in the upper tail" begin
    # above the median, 1 - P(X < lower) rounds to zero in the tail, so P(X ≥ lower) must be
    # computed directly
    setprecision(BigFloat, 256) do
        Q(z) = erfc(big(z) / sqrt(big(2))) / 2
        for (d0, l, u, x, logtp) in (
            (Normal(), 40.0, nothing, 40.5, log(Q(40))),
            (LogNormal(-40.0, 1.0), 1.0, nothing, 1.5, log(Q(40))),
            (Normal(), 40.0, 41.0, 40.5, log(Q(40) - Q(41))),
            (Poisson(2.0), 40, nothing, 41, log(sum(exp(-big(2)) * big(2)^k / factorial(big(k)) for k in 40:400))),
        )
            d = truncated(d0, l, u)
            @test d.logtp ≈ logtp rtol=1e-14
            @test logpdf(d, x) ≈ logpdf(d0, x) - logtp rtol=1e-14
        end
    end
end

@testset "exact discrete jumps in truncated inverses" begin
    # Fitted (1, 1, 6) categorical truncated at upper=2 has exact 0.5 mass at category 1
    ss = suffstats(Categorical, 3, [1, 2, 3, 3, 3, 3, 3, 3])
    d_fit = truncated(fit_mle(Categorical, ss); upper=2)
    @test cdf(d_fit, 1) === 0.5
    @test ccdf(d_fit, 1) === 0.5
    @test @inferred(median(d_fit)) === 1
    @test @inferred(quantile(d_fit, prevfloat(0.5))) === 1
    @test @inferred(quantile(d_fit, 0.5)) === 1
    @test @inferred(quantile(d_fit, nextfloat(0.5))) === 2
    @test @inferred(cquantile(d_fit, nextfloat(0.5))) === 1
    @test @inferred(cquantile(d_fit, 0.5)) === 1
    @test @inferred(cquantile(d_fit, prevfloat(0.5))) === 2
    lp_fit = logcdf(d_fit, 1)
    @test @inferred(invlogcdf(d_fit, log(0.5))) === 1
    @test @inferred(invlogcdf(d_fit, prevfloat(lp_fit))) === 1
    @test @inferred(invlogcdf(d_fit, lp_fit)) === 1
    @test @inferred(invlogcdf(d_fit, nextfloat(lp_fit))) === 2
    lq_fit = logccdf(d_fit, 1)
    @test @inferred(invlogccdf(d_fit, log(0.5))) === 1
    @test @inferred(invlogccdf(d_fit, nextfloat(lq_fit))) === 1
    @test @inferred(invlogccdf(d_fit, lq_fit)) === 1
    @test @inferred(invlogccdf(d_fit, prevfloat(lq_fit))) === 2

    # Float32: nextfloat(0.5f0) maps through log/exp back to 0.125f0, so checking in the
    # original coordinate is required to avoid undershooting to 1
    d_f32 = truncated(Categorical(Float32[1, 1, 6] ./ 8.0f0); upper=2)
    @test cdf(d_f32, 1) === 0.5f0
    @test ccdf(d_f32, 1) === 0.5f0
    @test @inferred(median(d_f32)) === 1
    @test @inferred(quantile(d_f32, prevfloat(0.5f0))) === 1
    @test @inferred(quantile(d_f32, 0.5f0)) === 1
    @test @inferred(quantile(d_f32, nextfloat(0.5f0))) === 2
    @test @inferred(cquantile(d_f32, nextfloat(0.5f0))) === 1
    @test @inferred(cquantile(d_f32, 0.5f0)) === 1
    @test @inferred(cquantile(d_f32, prevfloat(0.5f0))) === 2
    lp32 = logcdf(d_f32, 1)
    @test @inferred(invlogcdf(d_f32, prevfloat(lp32))) === 1
    @test @inferred(invlogcdf(d_f32, lp32)) === 1
    @test @inferred(invlogcdf(d_f32, nextfloat(lp32))) === 2
    lq32 = logccdf(d_f32, 1)
    @test @inferred(invlogccdf(d_f32, nextfloat(lq32))) === 1
    @test @inferred(invlogccdf(d_f32, lq32)) === 1
    @test @inferred(invlogccdf(d_f32, prevfloat(lq32))) === 2

    # Lower truncation above the median (upper-tail branch)
    d_lo = truncated(Categorical([0.75, 0.125, 0.125]); lower=2)
    @test cdf(d_lo, 2) === 0.5
    @test ccdf(d_lo, 2) === 0.5
    @test median(d_lo) === 2
    @test quantile(d_lo, prevfloat(0.5)) === 2
    @test quantile(d_lo, 0.5) === 2
    @test quantile(d_lo, nextfloat(0.5)) === 3
    @test cquantile(d_lo, nextfloat(0.5)) === 2
    @test cquantile(d_lo, 0.5) === 2
    @test cquantile(d_lo, prevfloat(0.5)) === 3
    lp_lo = logcdf(d_lo, 2)
    @test invlogcdf(d_lo, prevfloat(lp_lo)) === 2
    @test invlogcdf(d_lo, lp_lo) === 2
    @test invlogcdf(d_lo, nextfloat(lp_lo)) === 3
    lq_lo = logccdf(d_lo, 2)
    @test invlogccdf(d_lo, nextfloat(lq_lo)) === 2
    @test invlogccdf(d_lo, lq_lo) === 2
    @test invlogccdf(d_lo, prevfloat(lq_lo)) === 3

    # Dyadic grids in Float32 and Float64: preserve every exact tie and distinguish adjacent floats
    for T in (Float32, Float64)
        for N in (8, 16, 32, 64, 128), K in (2, 4, 8, 16, 32, 64)
            K < N || continue
            for i in 1:(K - 1)
                d = truncated(Categorical(T[i, K - i, N - K] ./ T(N)); upper=2)
                p_exact = T(i) / T(K)
                q_exact = one(T) - p_exact
                p1 = cdf(d, 1)
                q1 = ccdf(d, 1)
                lp1 = logcdf(d, 1)
                lq1 = logccdf(d, 1)
                if T === Float32 || (p1 == p_exact && q1 == q_exact)
                    @test quantile(d, prevfloat(p_exact)) === 1
                    @test quantile(d, p_exact) === 1
                    @test quantile(d, nextfloat(p_exact)) === 2
                    @test cquantile(d, nextfloat(q_exact)) === 1
                    @test cquantile(d, q_exact) === 1
                    @test cquantile(d, prevfloat(q_exact)) === 2
                end
                @test quantile(d, prevfloat(p1)) === 1
                @test quantile(d, p1) === 1
                @test quantile(d, nextfloat(p1)) === 2
                @test cquantile(d, nextfloat(q1)) === 1
                @test cquantile(d, q1) === 1
                @test cquantile(d, prevfloat(q1)) === 2
                @test invlogcdf(d, prevfloat(lp1)) === 1
                @test invlogcdf(d, lp1) === 1
                @test invlogcdf(d, nextfloat(lp1)) === 2
                @test invlogccdf(d, nextfloat(lq1)) === 1
                @test invlogccdf(d, lq1) === 1
                @test invlogccdf(d, prevfloat(lq1)) === 2
            end
        end
    end

    # Irregularly spaced discrete support, bounds between atoms, affine discrete, zero-mass atom
    d_irr_u = truncated(DiscreteNonParametric([0, 5, 10], [0.125, 0.125, 0.75]); upper=7)
    @test median(d_irr_u) === 0
    @test quantile(d_irr_u, prevfloat(0.5)) === 0
    @test quantile(d_irr_u, 0.5) === 0
    @test quantile(d_irr_u, nextfloat(0.5)) === 5
    @test cquantile(d_irr_u, 0.5) === 0
    @test cquantile(d_irr_u, prevfloat(0.5)) === 5
    @test invlogcdf(d_irr_u, logcdf(d_irr_u, 0)) === 0
    @test invlogcdf(d_irr_u, nextfloat(logcdf(d_irr_u, 0))) === 5
    @test invlogccdf(d_irr_u, logccdf(d_irr_u, 0)) === 0
    @test invlogccdf(d_irr_u, prevfloat(logccdf(d_irr_u, 0))) === 5

    d_irr_l = truncated(DiscreteNonParametric([0.0, 2.5, 10.0], [0.75, 0.125, 0.125]); lower=1.0)
    @test median(d_irr_l) === 2.5
    @test quantile(d_irr_l, 0.5) === 2.5
    @test quantile(d_irr_l, nextfloat(0.5)) === 10.0

    d_aff_pos = truncated(1.0 + 2.0 * Categorical([0.125, 0.125, 0.75]); upper=5.0)
    @test median(d_aff_pos) === 3.0
    @test quantile(d_aff_pos, 0.5) === 3.0
    @test quantile(d_aff_pos, nextfloat(0.5)) === 5.0

    d_aff_neg = truncated(10.0 + (-2.0) * Categorical([0.75, 0.125, 0.125]); upper=6.5)
    @test median(d_aff_neg) === 4.0
    @test quantile(d_aff_neg, 0.5) === 4.0
    @test quantile(d_aff_neg, nextfloat(0.5)) === 6.0

    d_zero_atom = truncated(Categorical([0.125, 0.0, 0.125, 0.75]); upper=3)
    @test median(d_zero_atom) === 1
    @test quantile(d_zero_atom, nextfloat(0.5)) === 3

    # Deep discrete tails: exact jump and adjacent floats in all four coordinates
    dp = truncated(Poisson(2.0); lower=100)
    p100 = cdf(dp, 100)
    @test quantile(dp, prevfloat(p100)) === 100
    @test quantile(dp, p100) === 100
    @test quantile(dp, nextfloat(p100)) === 101
    q100 = ccdf(dp, 100)
    @test cquantile(dp, nextfloat(q100)) === 100
    @test cquantile(dp, q100) === 100
    @test cquantile(dp, prevfloat(q100)) === 101
    lp100 = logcdf(dp, 100)
    @test invlogcdf(dp, prevfloat(lp100)) === 100
    @test invlogcdf(dp, lp100) === 100
    @test invlogcdf(dp, nextfloat(lp100)) === 101
    lq100 = logccdf(dp, 100)
    @test invlogccdf(dp, nextfloat(lq100)) === 100
    @test invlogccdf(dp, lq100) === 100
    @test invlogccdf(dp, prevfloat(lq100)) === 101

    dp_lo = truncated(Poisson(100.0); lower=100)
    p_lo = cdf(dp_lo, 100)
    @test p_lo < 0.5
    @test quantile(dp_lo, prevfloat(p_lo)) === 100
    @test quantile(dp_lo, p_lo) === 100
    @test quantile(dp_lo, nextfloat(p_lo)) === 101
    q_lo = ccdf(dp_lo, 100)
    @test cquantile(dp_lo, nextfloat(q_lo)) === 100
    @test cquantile(dp_lo, q_lo) === 100
    @test cquantile(dp_lo, prevfloat(q_lo)) === 101
    lp_lo2 = logcdf(dp_lo, 100)
    @test invlogcdf(dp_lo, prevfloat(lp_lo2)) === 100
    @test invlogcdf(dp_lo, lp_lo2) === 100
    @test invlogcdf(dp_lo, nextfloat(lp_lo2)) === 101
    lq_lo2 = logccdf(dp_lo, 100)
    @test invlogccdf(dp_lo, nextfloat(lq_lo2)) === 100
    @test invlogccdf(dp_lo, lq_lo2) === 100
    @test invlogccdf(dp_lo, prevfloat(lq_lo2)) === 101
end

@testset "upper endpoints and interior tail plateaus in discrete truncated inverses" begin
    # Preserve upper endpoint in all four coordinates even when cdf rounds to 1 or ccdf/logcdf
    # underflow to 0 on a long tail.
    for u in (10, 100, 10000)
        d = truncated(Geometric(0.5); upper=u)
        @test (quantile(d, 1.0), cquantile(d, 0.0), invlogcdf(d, 0.0), invlogccdf(d, -Inf)) ===
            (Float64(u), Float64(u), Float64(u), Float64(u))
        # Interior neighbors around the last jump and near 1/0
        lq_last = logccdf(d, u - 1)
        @test invlogccdf(d, lq_last) === Float64(u - 1)
        @test invlogccdf(d, prevfloat(lq_last)) === Float64(u)
    end
    d_geo100 = truncated(Geometric(0.5); upper=100)
    @test quantile(d_geo100, prevfloat(1.0)) === 52.0
    @test cquantile(d_geo100, nextfloat(0.0)) === 100.0
    @test invlogcdf(d_geo100, prevfloat(0.0)) === 100.0
    d_geo10k = truncated(Geometric(0.5); upper=10000)
    @test quantile(d_geo10k, prevfloat(1.0)) === 52.0
    @test cquantile(d_geo10k, nextfloat(0.0)) === 1073.0
    @test invlogcdf(d_geo10k, prevfloat(0.0)) === 1073.0

    # Other bounded tails whose cdf rounds to 1 before the upper endpoint
    d_pois100 = truncated(Poisson(2.0); upper=100)
    @test (quantile(d_pois100, 1.0), cquantile(d_pois100, 0.0), invlogcdf(d_pois100, 0.0), invlogccdf(d_pois100, -Inf)) ===
        (100, 100, 100, 100)
    d_geo_deep = truncated(Geometric(0.5), 1000, 10000)
    @test (quantile(d_geo_deep, 1.0), cquantile(d_geo_deep, 0.0), invlogcdf(d_geo_deep, 0.0), invlogccdf(d_geo_deep, -Inf)) ===
        (10000.0, 10000.0, 10000.0, 10000.0)
    @test quantile(d_geo_deep, prevfloat(1.0)) === 1052.0
    d_geo_uf = truncated(Geometric(0.5), 1500, 10000)
    @test (quantile(d_geo_uf, 1.0), cquantile(d_geo_uf, 0.0), invlogcdf(d_geo_uf, 0.0), invlogccdf(d_geo_uf, -Inf)) ===
        (10000.0, 10000.0, 10000.0, 10000.0)

    # Interior positive-mass plateaus near 1: cdf rounds multiple atoms to prevfloat(1.0, n)
    # while ccdf/logccdf retain real tail mass. Compare all four inverses to 256-bit survival.
    setprecision(BigFloat, 256) do
        for p in (0.25, 0.125, 0.0625, 0.015625, 0.001953125)
            u = Int(256 / p)
            d = truncated(Geometric(p); upper=u)
            b = 1 - big(p)
            z = b^(u + 1)
            for n in (1, 2, 4)
                t = prevfloat(1.0, n)
                q = 1 - t
                k = ceil(Int, log(z + big(q) * (1 - z)) / log(b)) - 1
                @test (b^(k + 1) - z) / (1 - z) < q < (b^k - z) / (1 - z)
                ks = (quantile(d, t), cquantile(d, q), invlogcdf(d, log(t)), invlogccdf(d, log(q)))
                @test all(==(k), ks)
                @test ccdf(d, ks[1]) <= q
            end
            # Mirror lower-tail plateau for cquantile/invlogccdf near 1/0
            d_neg = truncated(0.0 + (-1.0) * Geometric(p); lower=-Float64(u))
            for n in (1, 2, 4)
                q = prevfloat(1.0, n)
                pt = 1 - q
                m = floor(Int, log(z + big(pt) * (1 - z)) / log(b))
                k = -Float64(m)
                ks = (quantile(d_neg, pt), cquantile(d_neg, q), invlogcdf(d_neg, log(pt)), invlogccdf(d_neg, log(q)))
                @test all(==(k), ks)
            end
        end

        # Subnormal tail plateaus for cquantile(d, nextfloat(0.0, n)) and invlogcdf(d, prevfloat(0.0, n))
        d_sub = truncated(Geometric(0.125); upper=10000)
        b = 1 - big(0.125)
        z = b^10001
        for n in (1, 2, 4)
            q = nextfloat(0.0, n)
            lp = prevfloat(0.0, n)
            k = Float64(ceil(Int, log(z + big(q) * (1 - z)) / log(b)) - 1)
            @test cquantile(d_sub, q) === k
            @test invlogcdf(d_sub, lp) === k
            @test invlogccdf(d_sub, log(q)) === k
        end
    end

    # NegativeBinomial interior plateau across all four coordinates (including logcdf disambiguation)
    d_nb = truncated(NegativeBinomial(3, 0.2); upper=500)
    for (n, k) in ((1, 194), (2, 191), (4, 188))
        t = prevfloat(1.0, n)
        q = 1 - t
        @test (quantile(d_nb, t), cquantile(d_nb, q), invlogcdf(d_nb, log(t)), invlogccdf(d_nb, log(q))) ===
            (k, k, k, k)
    end

    # Width-1 extreme-tail rounding (Geometric(0.3)), mid-range positive-mass plateau far from 1
    # (Geometric(1e-16) at t=0.9), zero-interleaved positive rounding plateau, and exact 2-atom
    # tie at 1 - 2^-30 preserving adjacent floats in all four coordinates.
    setprecision(BigFloat, 256) do
        d_g3 = truncated(Geometric(0.3); upper=1024)
        b3 = 1 - big(0.3)
        z3 = b3^1025
        for n in (1, 2, 4, 8)
            t = prevfloat(1.0, n)
            q = 1 - t
            k = Float64(ceil(Int, log(z3 + big(q) * (1 - z3)) / log(b3)) - 1)
            @test (quantile(d_g3, t), cquantile(d_g3, q), invlogcdf(d_g3, log(t)), invlogccdf(d_g3, log(q))) ===
                (k, k, k, k)
        end
    end
    d_tiny = truncated(Geometric(1e-15); upper=10^16)
    @test quantile(d_tiny, 31 / 32) === cquantile(d_tiny, 1 / 32)
    @test ccdf(d_tiny, quantile(d_tiny, 31 / 32)) <= 1 / 32

    ps_zi = vcat(1.0 - 4e-16, zeros(500), 1e-16, zeros(500), 1e-16, zeros(500), 2e-16, 0.0)
    ps_zi ./= sum(ps_zi)
    d_zi = truncated(Categorical(ps_zi); upper=1504)
    @test quantile(d_zi, prevfloat(1.0)) === cquantile(d_zi, 1 - prevfloat(1.0))

    q30 = 2.0^-30
    p30 = 1.0 - q30
    d30 = truncated(Categorical([p30 / 2, q30 / 2, 0.5]); upper=2)
    lp30 = logcdf(d30, 1)
    lq30 = logccdf(d30, 1)
    @test quantile(d30, prevfloat(p30)) === 1
    @test quantile(d30, p30) === 1
    @test quantile(d30, nextfloat(p30)) === 2
    @test cquantile(d30, nextfloat(q30)) === 1
    @test cquantile(d30, q30) === 1
    @test cquantile(d30, prevfloat(q30)) === 2
    @test invlogcdf(d30, prevfloat(lp30)) === 1
    @test invlogcdf(d30, lp30) === 1
    @test invlogcdf(d30, nextfloat(lp30)) === 2
    @test invlogccdf(d30, nextfloat(lq30)) === 1
    @test invlogccdf(d30, lq30) === 1
    @test invlogccdf(d30, prevfloat(lq30)) === 2

    # Monotonicity and exact complement consistency across p = 0.5
    for d in (
        truncated(Categorical([0.125, 0.125, 0.75]); upper=2),
        truncated(Geometric(0.5); upper=53),
        truncated(Poisson(2.0); lower=1, upper=10),
        truncated(10.0 + (-2.0) * Categorical([0.75, 0.125, 0.125]); upper=6.5),
    )
        ps = vcat([prevfloat(0.5, k) for k in 4:-1:1], [0.5], [nextfloat(0.5, k) for k in 1:4])
        @test issorted([quantile(d, p) for p in ps])
        @test issorted([cquantile(d, 1 - p) for p in ps])
        for p in ps
            p == 0.5 && continue
            @test quantile(d, p) === cquantile(d, 1 - p)
        end
    end
end

@testset "search for the refined discrete quantile" begin
    # agrees with a linear scan in both directions, with a logarithmic number of evaluations
    for n in (0, 1, 2, 3, 7, 8, 100), k in 0:n, limit in (n, -n)
        calls = Ref(0)
        isbefore(i) = (calls[] += 1; abs(i) <= k)
        @test Distributions._last_true(isbefore, 0, limit) == sign(limit) * k
        @test calls[] <= 2 * log2(k + 1) + 1
    end

    # Every atom is the quantile of its own cdf, and the next larger probability belongs to the
    # next atom: for integers, reversed and scaled integers, irregular atoms, and nested
    # transformations or ones of a lower precision than the quantiles. Closer to one,
    # probabilities do not separate the atoms.
    xs = [-3.0, 0.5, 2.5, 7.0, 7.5]
    ps = [0.2, 0.3, 0.1, 0.3, 0.1]
    nested = Distributions.AffineDistribution{Float64}(1.0, 2.0, 3.0 + (-0.5) * Geometric(0.3))
    for (d, atoms) in (
        (truncated(Poisson(3.0); lower=1, upper=20), 1:20),
        (truncated(0 + (-1) * Poisson(3.0); lower=-20, upper=-1), -20:-1),
        (truncated(2 + (-3) * Binomial(12, 0.4); lower=-30, upper=0), -28:3:-1),
        (truncated(1.0 + 0.5 * Geometric(0.3); lower=2.0, upper=9.0), 2.0:0.5:9.0),
        (truncated(DiscreteNonParametric(xs, ps); lower=-1.0), xs[2:5]),
        (truncated(1.0 + (-2.0) * DiscreteNonParametric(xs, ps); upper=6.0), 1 .- 2 .* xs[5:-1:2]),
        (truncated(nested; lower=-9.0), -9.0:1.0:7.0),
        (truncated(0.0f0 + 0.3f0 * Geometric(0.2); upper=9.5), [0.3f0 * k for k in 0.0:31.0]),
    )
        @test sum(y -> pdf(d, y), atoms) ≈ 1
        for (y, y_next) in zip(atoms, atoms[2:end])
            p = cdf(d, y)
            1 - p > 1e-6 || break
            @test quantile(d, p) == y
            @test quantile(d, nextfloat(p)) == y_next
        end
    end
end

@testset "scalable discrete inverse refinement complexity" begin
    # Large zero-mass runs in Categorical: all four coordinates, tie & neighbor, backward & forward,
    # with deterministic O(log n) evaluation counts (never O(n) calls / O(n^2) work).
    for n in (1024, 4096)
        dc = truncated(Categorical(vcat(0.125, zeros(n), 0.125, 0.75)); upper=n + 2)
        p1 = cdf(dc, 1)
        q1 = ccdf(dc, 1)
        lp1 = logcdf(dc, 1)
        lq1 = logccdf(dc, 1)
        @test p1 === 0.5
        @test q1 === 0.5
        @test quantile(dc, p1) === 1
        @test quantile(dc, nextfloat(p1)) === n + 2
        @test cquantile(dc, q1) === 1
        @test cquantile(dc, prevfloat(q1)) === n + 2
        @test invlogcdf(dc, lp1) === 1
        @test invlogcdf(dc, nextfloat(lp1)) === n + 2
        @test invlogccdf(dc, lq1) === 1
        @test invlogccdf(dc, prevfloat(lq1)) === n + 2

        cap = 2 * ceil(Int, log2(n + 2)) + 4
        for (f, cmp, tgt, tgt_adj, x_fn) in (
            (cdf, >=, p1, nextfloat(p1), t -> Distributions._quantile(dc, log(t), log1p(-t))),
            (ccdf, <=, q1, prevfloat(q1), t -> Distributions._quantile(dc, log1p(-t), log(t))),
            (logcdf, >=, lp1, nextfloat(lp1), t -> Distributions._quantile(dc, t, Distributions.log1mexp(t))),
            (logccdf, <=, lq1, prevfloat(lq1), t -> Distributions._quantile(dc, Distributions.log1mexp(t), t)),
        )
            c_bwd = Ref(0)
            @test Distributions._refine_discrete_quantile(
                dc, x_fn(tgt), (dist, y) -> (c_bwd[] += 1; f(dist, y)), cmp, tgt
            ) === 1
            @test c_bwd[] <= cap

            # Adjacent float already starts at n + 2: cheap O(1) fast path (2 evaluations)
            c_adj = Ref(0)
            @test Distributions._refine_discrete_quantile(
                dc, x_fn(tgt_adj), (dist, y) -> (c_adj[] += 1; f(dist, y)), cmp, tgt_adj
            ) === n + 2
            @test c_adj[] <= 2

            # Forced forward search across the zero-mass run: also O(log n)
            c_fwd = Ref(0)
            @test Distributions._refine_discrete_quantile(
                dc, 1, (dist, y) -> (c_fwd[] += 1; f(dist, y)), cmp, tgt_adj
            ) === n + 2
            @test c_fwd[] <= cap
        end
    end

    # Upper-half zero-mass control (p = 0.75 / q = 0.25) and Float32 natural forward undershoot
    dc75 = truncated(Categorical(vcat(0.1875, zeros(4096), 0.0625, 0.75)); upper=4098)
    @test quantile(dc75, 0.75) === 1
    @test quantile(dc75, nextfloat(0.75)) === 4098
    @test cquantile(dc75, 0.25) === 1
    @test cquantile(dc75, prevfloat(0.25)) === 4098

    dc32 = truncated(Categorical(Float32[0.125f0; zeros(Float32, 4096); 0.125f0; 0.75f0]); upper=4098)
    @test quantile(dc32, 0.5f0) === 1
    @test quantile(dc32, nextfloat(0.5f0)) === 4098
    x0_32 = Distributions._quantile(dc32, log(nextfloat(0.5f0)), log1p(-nextfloat(0.5f0)))
    c32 = Ref(0)
    @test Distributions._refine_discrete_quantile(
        dc32, x0_32, (dist, y) -> (c32[] += 1; ccdf(dist, y)), <=, 1.0f0 - nextfloat(0.5f0)
    ) === 4098
    @test c32[] <= 30

    # Ordinary ±1 tie stays O(1)
    d_ord = truncated(Categorical([0.125, 0.125, 0.75]); upper=2)
    c_ord = Ref(0)
    @test Distributions._refine_discrete_quantile(
        d_ord, 2, (dist, y) -> (c_ord[] += 1; cdf(dist, y)), >=, 0.5
    ) === 1
    @test c_ord[] <= 3

    # Interior mid-plateau (4003 -> 2002 backward and 1 -> 2002 forward)
    d_mid = truncated(Categorical(vcat(0.0625, zeros(2000), 0.0625, zeros(2000), 0.125, 0.75)); upper=4003)
    c_mb = Ref(0)
    c_mf = Ref(0)
    @test Distributions._refine_discrete_quantile(
        d_mid, 4003, (dist, y) -> (c_mb[] += 1; cdf(dist, y)), >=, 0.5
    ) === 2002
    @test Distributions._refine_discrete_quantile(
        d_mid, 1, (dist, y) -> (c_mf[] += 1; cdf(dist, y)), >=, 0.5
    ) === 2002
    @test c_mb[] <= 30
    @test c_mf[] <= 30

    # Sparse irregular DiscreteNonParametric
    xs_sp = vcat(0.0, collect(1.5:0.5:2049.0), 5000.0, 9999.0)
    ps_sp = vcat(0.125, zeros(length(xs_sp) - 3), 0.125, 0.75)
    d_sp = truncated(DiscreteNonParametric(xs_sp, ps_sp); upper=7500.0)
    @test quantile(d_sp, 0.5) === 0.0
    @test quantile(d_sp, nextfloat(0.5)) === 5000.0
    c_sp_b = Ref(0)
    c_sp_f = Ref(0)
    @test Distributions._refine_discrete_quantile(
        d_sp, 5000.0, (dist, y) -> (c_sp_b[] += 1; cdf(dist, y)), >=, 0.5
    ) === 0.0
    @test Distributions._refine_discrete_quantile(
        d_sp, 0.0, (dist, y) -> (c_sp_f[] += 1; cdf(dist, y)), >=, nextfloat(0.5)
    ) === 5000.0
    @test c_sp_b[] <= 30
    @test c_sp_f[] <= 30

    # Positive and negative DiscreteAffineDistribution over large zero-mass Categorical
    d_ap = truncated(1.0 + 2.0 * Categorical(vcat(0.125, zeros(4096), 0.125, 0.75)); upper=2.0 * 4098 + 1.5)
    @test quantile(d_ap, 0.5) === 3.0
    @test quantile(d_ap, nextfloat(0.5)) === 2.0 * 4098 + 1.0
    c_ap_b = Ref(0)
    c_ap_f = Ref(0)
    @test Distributions._refine_discrete_quantile(
        d_ap, 2.0 * 4098 + 1.0, (dist, y) -> (c_ap_b[] += 1; cdf(dist, y)), >=, 0.5
    ) === 3.0
    @test Distributions._refine_discrete_quantile(
        d_ap, 3.0, (dist, y) -> (c_ap_f[] += 1; cdf(dist, y)), >=, nextfloat(0.5)
    ) === 2.0 * 4098 + 1.0
    @test c_ap_b[] <= 30
    @test c_ap_f[] <= 30

    d_an = truncated(10.0 + (-2.0) * Categorical(vcat(0.75, 0.125, zeros(4096), 0.125)); upper=6.5)
    lo_an = 10.0 - 2.0 * 4099
    @test quantile(d_an, 0.5) === lo_an
    @test quantile(d_an, nextfloat(0.5)) === 6.0
    c_an_b = Ref(0)
    c_an_f = Ref(0)
    @test Distributions._refine_discrete_quantile(
        d_an, 6.0, (dist, y) -> (c_an_b[] += 1; cdf(dist, y)), >=, 0.5
    ) === lo_an
    @test Distributions._refine_discrete_quantile(
        d_an, lo_an, (dist, y) -> (c_an_f[] += 1; cdf(dist, y)), >=, nextfloat(0.5)
    ) === 6.0
    @test c_an_b[] <= 30
    @test c_an_f[] <= 30

    # Integer-supported and affine-over-integer distributions (Geometric, Poisson, Skellam, Dirac)
    d_geo_big = truncated(Geometric(0.5); upper=10000)
    c_geo = Ref(0)
    @test Distributions._refine_discrete_quantile(
        d_geo_big, 10000.0, (dist, y) -> (c_geo[] += 1; cdf(dist, y)), >=, 0.5
    ) === 0.0
    @test c_geo[] <= 32

    d_ag_neg = truncated(10.0 + (-2.0) * Geometric(0.5); lower=-190.0, upper=6.5)
    p_ag = cdf(d_ag_neg, 2.0)
    @test quantile(d_ag_neg, p_ag) === 2.0
    @test quantile(d_ag_neg, nextfloat(p_ag)) === 4.0
    c_ag = Ref(0)
    @test Distributions._refine_discrete_quantile(
        d_ag_neg, -190.0, (dist, y) -> (c_ag[] += 1; cdf(dist, y)), >=, nextfloat(p_ag)
    ) === 4.0
    @test c_ag[] <= 24

    d_int_aff = truncated(1 + 2 * Poisson(2.0); lower=3, upper=51)
    p_ia3 = cdf(d_int_aff, 3)
    @test quantile(d_int_aff, p_ia3) === 3
    @test quantile(d_int_aff, nextfloat(p_ia3)) === 5
    p_ia7 = cdf(d_int_aff, 7)
    @test quantile(d_int_aff, p_ia7) === 7
    @test quantile(d_int_aff, nextfloat(p_ia7)) === 9
    q_ia7 = ccdf(d_int_aff, 7)
    @test cquantile(d_int_aff, q_ia7) === 7
    @test cquantile(d_int_aff, prevfloat(q_ia7)) === 9

    d_neg_int = truncated(-50 + Binomial(100, 0.5); lower=-40, upper=40)
    p_ni = cdf(d_neg_int, -3)
    @test quantile(d_neg_int, p_ni) === -3
    @test quantile(d_neg_int, nextfloat(p_ni)) === -2
    c_ni = Ref(0)
    @test Distributions._refine_discrete_quantile(
        d_neg_int, 40, (dist, y) -> (c_ni[] += 1; cdf(dist, y)), >=, p_ni
    ) === -3
    @test c_ni[] <= 20

    d_dirac = truncated(Dirac(3.0), 1.0, 5.0)
    @test (quantile(d_dirac, 0.5), cquantile(d_dirac, 0.5), invlogcdf(d_dirac, -1.0), invlogccdf(d_dirac, -1.0)) ===
        (3.0, 3.0, 3.0, 3.0)
end

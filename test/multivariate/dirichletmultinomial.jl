# Tests for DirichletMultinomial


using Distributions
using Test, Random, SpecialFunctions, StaticArrays

Random.seed!(123)

rng = MersenneTwister(123)

@testset "Testing DirichletMultinomial with $key" for (key, func) in
    Dict("rand(...)" => [rand, rand],
         "rand(rng, ...)" => [dist -> rand(rng, dist), (dist, n) -> rand(rng, dist, n)])

# Test Constructors
d = DirichletMultinomial(10, ones(5))
d2 = DirichletMultinomial(10, ones(Int, 5))
@test typeof(d) == typeof(d2)
@test d == deepcopy(d)

α = func[1](5)
d = DirichletMultinomial(10, α)

# test parameters
@test length(d) == 5
@test ntrials(d) == 10
@test params(d) == (10, α)
@test d.α == α
@test d.α0 == sum(α)
@test partype(d) == eltype(α)

# test statistics
@test mean(d) ≈ α * (d.n / d.α0)
p = d.α / d.α0
@test var(d)  ≈ d.n * (d.n + d.α0) / (1 + d.α0) .* p .* (1.0 .- p)
@test std(d) ≈ sqrt.(var(d))
x = func[2](d, 10_000)

# test statistics with mle fit
d = fit(DirichletMultinomial, x)
@test isapprox(mean(d), vec(mean(x, dims=2)), atol=.5)
@test isapprox(std(d) , vec(std(x, dims=2)) , atol=.5)
@test isapprox(var(d) , vec(var(x, dims=2)) , atol=.5)
@test isapprox(cov(d) , cov(x, dims=2)      , atol=.5)

# test Evaluation
@testset "Dirichlet evaluation and non-Vector arguments" begin
    αS = SVector(0.1, 0.7, 9.2, 3.7, 0.4)
    for (d, T) in (DirichletMultinomial(10, 5) => DirichletMultinomial{Float64,Vector{Float64}},
                   DirichletMultinomial(10, αS) => DirichletMultinomial{Float64,typeof(αS)})
        @test typeof(d) == T
        @test !insupport(d, func[1](5))
        @test insupport(d, [2, 2, 2, 2, 2])
        @test insupport(d, 2.0 * ones(5))
        @test !insupport(d, 3.0 * ones(5))

        for x in (2 * ones(5), [1, 2, 3, 4, 0], [3.0, 0.0, 3.0, 0.0, 4.0], [0, 0, 0, 0, 10])
            @test pdf(d, x) ≈
                factorial(d.n) * gamma(d.α0) / gamma(d.n + d.α0) * prod(gamma.(d.α .+ x) ./ (gamma.(x .+ 1) .* gamma.(d.α)))
            @test logpdf(d, x) ≈
                logfactorial(d.n) + loggamma(d.α0) - loggamma(d.n + d.α0) + sum(loggamma, d.α + x) - sum(loggamma, d.α) - sum(loggamma.(x .+ 1))
        end
    end
end

# test Sampling
x = func[1](d)
@test isa(x, Vector{Int})
@test sum(x) == d.n
@test length(x) == length(d)
@test insupport(d, x)

x = func[2](d, 50)
@test all(x -> (x >= 0), x)
@test size(x, 1) == length(d)
@test size(x, 2) == 50
@test all(sum(x, dims=1) .== ntrials(d))
@test all(insupport(d, x))

# test MLE
x = func[2](d, 10_000)
ss = suffstats(DirichletMultinomial, x)
@test size(ss.s, 1) == length(d)
@test size(ss.s, 2) == ntrials(d)
mle = fit(DirichletMultinomial, x)
@test isapprox(mle.α, d.α, atol=.2)
mle = fit(DirichletMultinomial{Float64}, x)
@test isapprox(mle.α, d.α, atol=.2)

# test MLE with weights
for w in (.1 * ones(10_000), ones(10_000), 10 * ones(10_000))
    mle2 = fit(DirichletMultinomial, x, w)
    @test mle.α ≈ mle2.α
end

end

@testset "DirichletMultinomial support in density evaluation" begin
    for S in (Float32, Float64, BigFloat), T in (Int, Float32, Float64)
        α = S[0.2, 0.5, 0.3]
        x = T[2, 3, 1]
        before = copy(x)
        d = DirichletMultinomial(6, α)
        valid = logpdf(d, x)
        @test isfinite(valid)
        @test pdf(d, x) ≈ exp(valid)
        for n in (5, 7)
            invalid = DirichletMultinomial(n, α)
            @test !insupport(invalid, x)
            @test logpdf(invalid, x) == -Inf
            @test pdf(invalid, x) == 0
            @test typeof(logpdf(invalid, x)) == typeof(valid)
            @test typeof(pdf(invalid, x)) == typeof(valid)
        end
        @test x == before
        @test α == S[0.2, 0.5, 0.3]
    end

    d = DirichletMultinomial(6, [1.2, 2.5, 0.7])
    for x in ([1.5, 3.5, 1], [-1, 6, 1], [NaN, 5, 1], [Inf, 5, 1])
        @test !insupport(d, x)
        @test logpdf(d, x) == -Inf
        @test pdf(d, x) == 0
    end
    for x in ([2, 3], [2, 3, 1, 0])
        @test !insupport(d, x)
        @test_throws DimensionMismatch logpdf(d, x)
        @test_throws DimensionMismatch pdf(d, x)
    end

    # Exact integer counts in Float32 / Float16 whose floating-point sum rounds away from n:
    # the density guard must accept valid exact totals (matching the unguarded formula) and
    # reject adjacent invalid totals, both single and batched, while preserving ordinary wrong-total rejection.
    function unguarded_dm_logpdf(d::DirichletMultinomial{S}, x::AbstractVector) where {S}
        c = loggamma(S(d.n + 1)) + loggamma(d.α0) - loggamma(d.n + d.α0)
        for j in eachindex(x)
            xj, αj = x[j], d.α[j]
            c += loggamma(xj + αj) - loggamma(xj + 1) - loggamma(αj)
        end
        return c
    end

    for (n, x) in (
        (16777217, Float32[8388608, 8388609]),
        (2049, Float16[1024, 1025]),
    )
        d_valid = DirichletMultinomial(n, ones(2))
        ref = unguarded_dm_logpdf(d_valid, x)
        lp = @inferred logpdf(d_valid, x)
        @test isfinite(lp)
        @test lp === ref
        @test insupport(d_valid, x)
        @test pdf(d_valid, x) === exp(ref)
        X = hcat(x, x)
        @test loglikelihood(d_valid, X) ≈ 2 * ref

        for n_bad in (n - 1, n + 1)
            d_bad = DirichletMultinomial(n_bad, ones(2))
            @test !insupport(d_bad, x)
            @test logpdf(d_bad, x) === -Inf
            @test pdf(d_bad, x) === 0.0
            @test loglikelihood(d_bad, X) === -Inf
        end
    end

    # Ordinary wrong totals, oversized counts without overflow, and special exact-integer inputs
    @test logpdf(DirichletMultinomial(4, ones(2)), [2, 3]) === -Inf
    @test pdf(DirichletMultinomial(4, ones(2)), [2, 3]) === 0.0
    @test logpdf(DirichletMultinomial(2, ones(2)), [1, 0]) === -Inf
    @test logpdf(DirichletMultinomial(typemax(Int), ones(2)), [typemax(Int), 1]) === -Inf
    @test logpdf(DirichletMultinomial(1, ones(2)), [Float64(typemax(Int)), 0.0]) === -Inf
    @test logpdf(DirichletMultinomial(1, ones(2)), [1e30, 0.0]) === -Inf
    lp_big = logpdf(DirichletMultinomial(1, ones(2)), BigInt[big(10)^30, 0])
    @test lp_big isa BigFloat && lp_big == -Inf
    @test isfinite(logpdf(DirichletMultinomial(3, ones(2)), [3.0, -0.0]))
    @test isfinite(logpdf(DirichletMultinomial(3, ones(2)), [1//1, 2//1]))
end

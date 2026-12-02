using Distributions
using Test

@testset "JointOrderStatistics density dimensions" begin
    for T in (Float32, Float64)
        dist = Uniform(zero(T), one(T))
        cases = (
            (JointOrderStatistics(dist, 3), T[0.2, 0.4, 0.7], T(6)),
            (JointOrderStatistics(dist, 3, (1, 3)), T[0.2, 0.7], T(3)),
            (JointOrderStatistics(dist, 3, (2,)), T[0.3], T(6) * T(0.3) * T(0.7)),
        )
        for (d, x, density) in cases
            before = copy(x)
            @test @inferred(logpdf(d, x)) ≈ log(density)
            @test @inferred(pdf(d, x)) ≈ density
            @test logpdf(d, x) isa T
            @test x == before

            for bad in (T[], x[1:(end - 1)], vcat(x, T(0.9)))
                original = copy(bad)
                @test !insupport(d, bad)
                @test_throws DimensionMismatch logpdf(d, bad)
                @test_throws DimensionMismatch pdf(d, bad)
                @test_throws DimensionMismatch loglikelihood(d, bad)
                @test bad == original
            end

            batch = hcat(x, x)
            @test logpdf(d, batch) ≈ fill(log(density), 2)
            @test logpdf(d, [x, x]) ≈ fill(log(density), 2)
            @test loglikelihood(d, batch) ≈ 2 * log(density)
            @test_throws DimensionMismatch logpdf(d, zeros(T, length(d) + 1, 2))
            @test batch == hcat(before, before)
            if length(d) > 1
                @test logpdf(d, reverse(x)) == -Inf
            end
        end
    end
end

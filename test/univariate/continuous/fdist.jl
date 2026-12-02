using Distributions, Test

@testset "FDist" begin
    @testset "kurtosis" begin
        d = FDist(30, 40)
        @test @inferred(kurtosis(d)) ≈ 2.2442906574394463
    end

    @testset "extreme tails" begin
        # F(2, 2) has survival function 1 / (1 + x). The forward transform
        # must preserve this representable tail even when 2x overflows.
        d = FDist(2.0, 2.0)
        for x in (1e155, 1e200, 1e308, floatmax(Float64))
            @test ccdf(d, x) ≈ inv(1 + x) rtol = 1e-12
            @test logccdf(d, x) ≈ -log1p(x) rtol = 1e-12
            @test logcdf(d, x) ≈ -log1p(inv(x)) rtol = 1e-12
        end
    end
end

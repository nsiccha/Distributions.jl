using Distributions
using ForwardDiff

using Test

@testset "TDist" begin
    @testset "Type stability of `rand` (#1614)" begin
        @inferred(rand(TDist(big"1.0")))
        @inferred(rand(TDist(ForwardDiff.Dual(1.0))))
    end

    for T in (Float32, Float64)
        @test @inferred(rand(TDist(T(1)))) isa T
    end

    @testset "extreme tails" begin
        # Student-t with one degree of freedom is Cauchy. Use atan(1/x)
        # rather than pi/2 - atan(x), which rounds to zero in these tails.
        d = TDist(1.0)
        for x in (1e155, 1e200, 1e308, floatmax(Float64))
            tail = atan(inv(x)) / pi
            logtail = log(atan(inv(x))) - log(pi)
            @test ccdf(d, x) ≈ tail rtol = 1e-12
            @test cdf(d, -x) ≈ tail rtol = 1e-12
            @test logccdf(d, x) ≈ logtail rtol = 1e-12
            @test logcdf(d, -x) ≈ logtail rtol = 1e-12
            @test logcdf(d, x) ≈ log1p(-tail) rtol = 1e-12
            @test logccdf(d, -x) ≈ log1p(-tail) rtol = 1e-12
        end
    end
end

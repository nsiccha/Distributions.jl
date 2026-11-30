using Test, Distributions, OffsetArrays
import SpecialFunctions

@testset "Gamma" begin
    test_cgf(Gamma(1, 1), (0.9, -1, -100.0f0, -1e6))
    test_cgf(Gamma(10, 1), (0.9, -1, -100.0f0, -1e6))
    test_cgf(Gamma(0.2, 10), (0.08, -1, -100.0f0, -1e6))

    @testset "Gamma suffstats and OffsetArrays" begin
        a = rand(Gamma(), 11)
        wa = 1.0:11.0

        resulta = @inferred(suffstats(Gamma, a))

        resultwa = @inferred(suffstats(Gamma, a, wa))

        b = OffsetArray(a, -5:5)
        wb = OffsetArray(wa, -5:5)

        resultb = @inferred(suffstats(Gamma, b))
        @test resulta == resultb

        resultwb = @inferred(suffstats(Gamma, b, wb))
        @test resultwa == resultwb

        @test_throws DimensionMismatch suffstats(Gamma, a, wb)
    end

    for T in (Float32, Float64)
        @test @inferred(rand(Gamma(T(1), T(1)))) isa T
        @test @inferred(rand(Gamma(1/T(2), T(1)))) isa T
        @test @inferred(rand(Gamma(T(2), T(1)))) isa T
    end

    @testset "far log tails" begin
        # Once the tail probability underflows, StatsFuns evaluates these log tails as
        # `loggamma(a, x) - loggamma(a)`. In SpecialFunctions releases up to and
        # including 2.9.2, `loggamma(a, x)` throws an `ArgumentError` for every shape
        # `a > 51` (JuliaMath/SpecialFunctions.jl#567). The fix is on the `dogfood`
        # branch of nsiccha/SpecialFunctions.jl, which `[sources]` in Project.toml
        # selects. Julia 1.10 ignores `[sources]` and resolves the registered release,
        # so the affected tests are broken exactly when the loaded SpecialFunctions
        # still throws.
        sf_fixed = try
            SpecialFunctions.loggamma(52.0, 1e3)
            true
        catch err
            err isa ArgumentError || rethrow()
            false
        end

        # Reference values are log Q(a, x) for the regularized upper incomplete gamma
        # function Q: each case has an integer shape `a`, for which
        # Q(a, x) = exp(-x) * sum(x^k / k! for k in 0:(a - 1)) was summed with
        # 1024-bit `BigFloat`s and rounded to `Float64`.
        @test logccdf(Gamma(100.0), 1e5) ≈ -99219.35359385707 rtol = 1e-12 broken = !sf_fixed
        @test logccdf(Gamma(60.0, 2.0), 3000.0) ≈ -1253.0137266041243 rtol = 1e-12 broken = !sf_fixed
        @test logccdf(Erlang(100, 1.0), 1e5) ≈ -99219.35359385707 rtol = 1e-12 broken = !sf_fixed
        @test logccdf(Chisq(200.0), 4000.0) ≈ -1606.5941221221888 rtol = 1e-12 broken = !sf_fixed
        @test logccdf(Chi(200.0), 70.0) ≈ -2036.5124889596375 rtol = 1e-12 broken = !sf_fixed
        @test logcdf(InverseGamma(100.0, 1.0), 1e-5) ≈ -99219.35359385707 rtol = 1e-12 broken = !sf_fixed
        @test logcdf(Poisson(1e5), 99) ≈ -99219.35359385707 rtol = 1e-12 broken = !sf_fixed

        # Controls that never reach the throwing branch: a shape of at most 51, and a
        # tail probability that does not underflow.
        @test logccdf(Gamma(51.0), 1e5) ≈ -99572.83099358322 rtol = 1e-12
        @test logccdf(Gamma(100.0), 150.0) ≈ -12.036407454461646 rtol = 1e-12
    end
end

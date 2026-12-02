using Distributions
using Test

@testset "Categorical fitting preserves sufficient statistics" begin
    x = [1, 2, 2, 3, 3, 3]
    w = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    for ss in (suffstats(Categorical, 4, x), suffstats(Categorical, 4, x, w))
        counts = copy(ss.h)
        expected = counts / sum(counts)

        first_fit = @inferred fit_mle(Categorical, ss)
        @test probs(first_fit) ≈ expected
        @test ss.h == counts
        @test probs(first_fit) !== ss.h
        @test ncategories(first_fit) == 4
        @test pdf(first_fit, 4) == 0

        second_fit = @inferred fit(Categorical, ss)
        @test probs(second_fit) ≈ expected
        @test ss.h == counts
        @test probs(second_fit) !== probs(first_fit)

        # Updating the counts for a later fit must not change earlier fits.
        ss.h[1] += 2
        @test probs(first_fit) ≈ expected
        @test probs(second_fit) ≈ expected
        @test probs(fit_mle(Categorical, ss)) ≈ ss.h / sum(ss.h)

        # Categorical exposes its probability buffer; it must belong to this fit.
        probs(first_fit)[1] = 0
        @test ss.h == counts + [2, 0, 0, 0]
        @test probs(second_fit) ≈ expected
    end

    # A rejected fit must leave the input statistics intact as well.
    ss = Distributions.CategoricalStats([0.0, 0.0])
    @test_throws DomainError fit_mle(Categorical, ss)
    @test ss.h == [0.0, 0.0]
end

@testset "Testing qnwnorm" begin

    # Mean and covariance of the discrete distribution with the given nodes
    # (one row per node) and weights. A Gauss-Hermite rule with at least 2
    # nodes along each dimension integrates polynomials of degree 2 exactly,
    # so these reproduce the parameters of the normal distribution up to
    # rounding.
    function mean_and_cov(nodes::AbstractMatrix, weights::AbstractVector)
        m = nodes' * weights
        dev = nodes .- m'
        return m, dev' * (weights .* dev)
    end
    mean_and_cov(nodes::AbstractVector, weights::AbstractVector) =
        mean_and_cov(reshape(nodes, :, 1), weights)

    @testset "non-diagonal covariance matrix" begin
        n = [7, 5, 9]
        mu = [1.0, 2.0, 2.5]
        sig2 = [1.0 0.1 0.0; 0.1 1.0 0.0; 0.0 0.0 1.2]

        nodes, weights = @inferred qnwnorm(n, mu, sig2)

        @test size(nodes) == (prod(n), 3)
        @test length(weights) == prod(n)
        @test sum(weights) ≈ 1

        m, S = mean_and_cov(nodes, weights)
        @test m ≈ mu
        @test S ≈ sig2

        # The nodes are the standard normal tensor grid right-multiplied by
        # the upper Cholesky factor of the covariance matrix and shifted by
        # the mean
        nodes_1d = [qnwnorm(k)[1] for k in n]
        @test nodes ≈ gridmake(nodes_1d...) * cholesky(sig2).U .+ mu'
    end

    @testset "scalar arguments" begin
        n, mu, sig2 = 7, 0.5, 2.0

        nodes, weights = @inferred qnwnorm(n, mu, sig2)

        @test nodes isa Vector{Float64}
        @test length(nodes) == length(weights) == n
        @test sum(weights) ≈ 1

        m, S = mean_and_cov(nodes, weights)
        @test m ≈ [mu]
        @test S ≈ fill(sig2, 1, 1)
    end

    @testset "default covariance matrix" begin
        # (n, mu, number of dimensions)
        cases = [
            ([3, 4], [0.5, -1.0], 2),
            ([3, 4], 0.5, 2),
            (3, [0.5, -1.0], 2),
        ]
        for (n, mu, d) in cases
            nodes, weights = qnwnorm(n, mu)
            nodes_ref, weights_ref = qnwnorm(n, mu, Matrix{Float64}(I, d, d))

            @test nodes ≈ nodes_ref
            @test weights ≈ weights_ref

            m, S = mean_and_cov(nodes, weights)
            @test m ≈ (mu isa Real ? fill(mu, d) : mu)
            @test S ≈ I(d)
        end

        # With scalar `n` and `mu`, 1d nodes are returned as a vector, as
        # with a scalar `sig2`
        nodes, weights = @inferred qnwnorm(3, 0.5)
        nodes_ref, weights_ref = qnwnorm(3, 0.5, 1.0)

        @test nodes isa Vector{Float64}
        @test nodes == nodes_ref
        @test weights == weights_ref
    end

    @testset "qnwlogn" begin
        n = [3, 4]
        mu = [0.5, -1.0]
        sig2 = [1.0 0.3; 0.3 2.0]

        nodes, weights = qnwnorm(n, mu, sig2)
        nodes_logn, weights_logn = qnwlogn(n, mu, sig2)

        @test nodes_logn == exp.(nodes)
        @test weights_logn == weights
    end

end  # @testset

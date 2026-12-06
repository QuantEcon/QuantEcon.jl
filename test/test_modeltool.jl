@testset "Testing modeltools.jl" begin

    @testset "Log Utility" begin
        # Test log utility
        u = LogUtility(2.0)

        # Test levels
        @test isapprox(u(1.0), 0.0)
        @test isapprox(2.0*log(2.5), u(2.5))
        @test isapprox(u.(ones(5)), zeros(5))
        @test u(2.0) > u(1.0)  # Ensure it is increasing

        # Test "extrapolation evaluations"
        @test isapprox(u(0.5e-10), u(1e-10) + derivative(u, 1e-10)*(0.5e-10 - 1e-10))
        @test u(-0.5) < u(-0.1)  # Make sure it doesn't fail with negative values

        # Test derivatives
        @test isapprox(derivative(u, 1.0), 2.0)
        @test isapprox(derivative(u, 2.0), 1.0)
        @test isapprox(derivative(u, 1.0), (u(1.0 + 1e-4) - u(1.0))/1e-4; atol=1e-3)

        # Test extrapolation derivatives
        @test isapprox(derivative(u, 0.0), u.ξ*1e10)

        # Test inverse of level
        @test isapprox(inv(u, 2.0), exp(1.0))
        @test isapprox(u(inv(u, 1.0)), 1.0)
        @test isapprox(u(inv(u, 2.0)), 2.0)
        @test isapprox(inv(u, u(1.7)), 1.7)

        # Test inverse of derivative
        @test isapprox(derivativeinv(u, 4.0), 0.5)
        @test isapprox(derivative(u, derivativeinv(u, 1.0)), 1.0)
        @test isapprox(derivative(u, derivativeinv(u, 2.0)), 2.0)
        @test isapprox(derivativeinv(u, derivative(u, 1.7)), 1.7)
        @test derivativeinv(u, 0.0) == Inf

        # The inverses are those of the functions without extrapolation
        @test isapprox(inv(u, 2.0*log(1e-12)), 1e-12)
        @test isapprox(derivativeinv(u, 2.0/1e-12), 1e-12)
        @test isapprox(derivativeinv(u, derivative(u, 1e-12)), 1e-10)

        @test isapprox(LogUtility().ξ, 1.0)  # Test default constructor
    end

    @testset "CRRA Utility" begin
        # Test CRRA utility
        u = CRRAUtility(2.0)

        # Test levels
        @test isapprox(u(1.0), 0.0)
        @test isapprox((2.5^(-1.0) - 1.0) / (-1.0), u(2.5))
        @test isapprox(u.(ones(5)), zeros(5))
        @test u(5.0) > u(3.0)  # Ensure it is increasing

        # Test "extrapolation evaluations"
        @test isapprox(u(0.5e-10), u(1e-10) + derivative(u, 1e-10)*(0.5e-10 - 1e-10))
        @test u(-0.5) < u(-0.1)  # Make sure it doesn't fail with negative values

        # Test derivatives
        @test isapprox(derivative(u, 1.0), 1.0)
        @test isapprox(derivative(u, 2.0), 0.25)

        # Test inverse of level
        @test isapprox(u(inv(u, 1.0)), 1.0)
        @test isapprox(u(inv(u, 0.5)), 0.5)

        # Test inverse of derivative
        @test isapprox(derivative(u, derivativeinv(u, 1.0)), 1.0)
        @test isapprox(derivative(u, derivativeinv(u, 2.0)), 2.0)

        # Test inverses with scaling parameter different from 1
        u = CRRAUtility(2.0, 3.0)
        @test isapprox(inv(u, 1.5), 2.0)
        @test isapprox(derivativeinv(u, 12.0), 0.5)

        u = CRRAUtility(0.5, 3.0)
        @test isapprox(inv(u, 6.0), 4.0)
        @test isapprox(derivativeinv(u, 6.0), 0.25)

        for u in (CRRAUtility(2.0, 3.0), CRRAUtility(0.5, 3.0))
            @test isapprox(u(inv(u, 0.5)), 0.5)
            @test isapprox(u(inv(u, -0.5)), -0.5)
            @test isapprox(inv(u, u(1.7)), 1.7)
            @test isapprox(derivative(u, derivativeinv(u, 2.0)), 2.0)
            @test isapprox(derivativeinv(u, derivative(u, 1.7)), 1.7)
            @test derivativeinv(u, 0.0) == Inf

            # The inverses are those of the functions without extrapolation
            @test isapprox(derivativeinv(u, derivative(u, 1e-12)), 1e-10)
        end

        @test_throws ErrorException CRRAUtility(1.0)  # Test error throwing at γ=1.0
    end

    @testset "CFE Utility" begin
        # Test CFE Utility
        v = CFEUtility(2.0)

        # Test levels
        @test isapprox(v(1.0), -2.0/3.0)
        @test isapprox(v(0.5), -v.ξ * 0.5^(1.0 + 1.0/v.ϕ) / (1.0 + 1.0/v.ϕ))
        @test v(0.5) > v(0.85)  # Ensure it is decreasing

        # Test "extrapolation evaluations"
        @test isapprox(v(0.5e-10), v(1e-10) + derivative(v, 1e-10)*(0.5e-10 - 1e-10))
        @test v(-0.5) > v(-0.1)  # Make sure it doesn't fail with negative values

        # Test derivatives
        @test isapprox(derivative(v, 0.25), -0.5)
        @test isapprox(derivative(v, 1.0), -1.0)

        # Test inverse of level
        @test isapprox(v(inv(v, -0.05)), -0.05)
        @test isapprox(v(inv(v, -0.25)), -0.25)

        # Test inverse of derivative
        @test isapprox(derivative(v, derivativeinv(v, -0.5)), -0.5)
        @test isapprox(derivative(v, derivativeinv(v, -0.25)), -0.25)

        # Test inverses with scaling parameter different from 1
        v = CFEUtility(2.0, 3.0)
        @test isapprox(inv(v, -16.0), 4.0)
        @test isapprox(derivativeinv(v, -6.0), 4.0)
        @test isapprox(v(inv(v, -0.25)), -0.25)
        @test isapprox(inv(v, v(0.7)), 0.7)
        @test isapprox(derivative(v, derivativeinv(v, -0.5)), -0.5)
        @test isapprox(derivativeinv(v, derivative(v, 0.7)), 0.7)
        @test inv(v, 0.0) == 0.0
        @test derivativeinv(v, 0.0) == 0.0

        # The inverses are those of the functions without extrapolation
        @test isapprox(derivativeinv(v, derivative(v, 1e-12)), 1e-10)

        # Test inverses with an elasticity for which the sign of the
        # argument matters
        v = CFEUtility(0.5, 3.0)
        @test isapprox(inv(v, -8.0), 2.0)
        @test isapprox(derivativeinv(v, -12.0), 2.0)
        @test isapprox(v(inv(v, -0.25)), -0.25)
        @test isapprox(inv(v, v(0.7)), 0.7)
        @test isapprox(derivative(v, derivativeinv(v, -0.5)), -0.5)
        @test isapprox(derivativeinv(v, derivative(v, 0.7)), 0.7)

        # Negating the smallest value of a signed integer type overflows
        @test derivativeinv(v, Int8(-128)) == derivativeinv(v, -128.0)
        @test inv(v, Int8(-128)) == inv(v, -128.0)

        @test_throws ErrorException CFEUtility(1.0)  # Test error throwing at ϕ=1.0
    end

    @testset "Elliptical Utility" begin
        # Test Elliptical Utility
        u = EllipticalUtility(1.0, 2.0)
        @test isapprox(u(sqrt(0.75)), 0.5)
        @test isapprox(u(sqrt(0.51)), 0.7)
        @test u(0.5) > u(0.95)  # Ensure it is decreasing
        @test isapprox(derivative(u, 0.0), 0.0)
        @test isapprox(derivative(u, sqrt(0.5)), -1.0)

        # Test default values
        @test isapprox(EllipticalUtility().b, 0.5223)
        @test isapprox(EllipticalUtility().μ, 2.2926)
    end

    @testset "Real arguments" begin
        us = (LogUtility(2.0), CRRAUtility(2.0, 3.0), CRRAUtility(0.5, 3.0),
              CFEUtility(2.0, 3.0), CFEUtility(0.5, 3.0),
              EllipticalUtility(1.0, 2.0))

        for u in us, T in (Int, Float32, BigFloat)
            TR = T == BigFloat ? BigFloat : Float64

            # Both sides of the threshold 1e-10
            for c in (zero(T), one(T))
                @test isapprox(@inferred(u(c)), u(Float64(c)))
                @test isapprox(@inferred(derivative(u, c)),
                               derivative(u, Float64(c)))
                @test u(c) isa TR
                @test derivative(u, c) isa TR
            end

            u isa EllipticalUtility && continue
            x = u isa CFEUtility ? -one(T) : one(T)
            @test isapprox(@inferred(inv(u, x)), inv(u, Float64(x)))
            @test isapprox(@inferred(derivativeinv(u, x)),
                           derivativeinv(u, Float64(x)))
        end
    end

end

module Test_at_def_sim
    using QuantEcon
    using Test

    @def_sim Simulation (T => Float64,) struct Observation{T<:Number}
        c::T
        k::T
        i_z::Int
    end
end

@testset "@def_sim" begin
    @test isdefined(Test_at_def_sim, :Observation)
    @test isdefined(Test_at_def_sim, :Simulation)
    @test hasmethod(Test_at_def_sim.Simulation, Tuple{Tuple{Vararg{Int}}})
    @test hasmethod(Base.length, Tuple{Test_at_def_sim.Simulation})
    @test hasmethod(Base.iterate, Tuple{Test_at_def_sim.Simulation})
    @test hasmethod(Base.getindex, Tuple{Test_at_def_sim.Simulation,Int})

    sim = Test_at_def_sim.Simulation([0.1, 0.2], [1.1, 1.2], [3, 4])
    @test isa(sim, Test_at_def_sim.Simulation{1,Float64})
    @test length(sim) == 2
    obs12 = [Test_at_def_sim.Observation(0.1, 1.1, 3), Test_at_def_sim.Observation(0.2, 1.2, 4)]

    for (i, have) in enumerate(sim)
        @test have == obs12[i]
        @test obs12[i] == @inferred sim[i]
    end

    sim10 = @inferred Test_at_def_sim.Simulation((2, 1, 2, 1, 2, 1, 2, 1, 2, 1))
    @test isa(sim10, Test_at_def_sim.Simulation{10,Float64})
    @test length(sim10) == 32

    sim4 = @inferred Test_at_def_sim.Simulation(rand(4, 4, 4, 4), rand(4, 4, 4, 4), rand(Int, 4, 4, 4, 4))
    @test isa(sim4, Test_at_def_sim.Simulation{4,Float64})
    @test length(sim4) == 4*4*4*4

    sim2 = @inferred Test_at_def_sim.Simulation(rand(Float16, 4, 4), rand(Float16, 4, 4), rand(Int, 4,4))
    @test isa(sim2, Test_at_def_sim.Simulation{2,Float16})
    @test length(sim2) == 4*4
end

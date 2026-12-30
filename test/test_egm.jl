@testset "Testing egm.jl" begin

    # Marginal utility and its inverse for log (gamma = 1) and CRRA utility
    u_pair_egm(gamma) = gamma == 1 ? (c -> 1 / c, x -> 1 / x) :
                                     (c -> c^(-gamma), x -> x^(-1 / gamma))

    # Utility type for log (gamma = 1) and CRRA utility
    u_type_egm(gamma) = gamma == 1 ? LogUtility() : CRRAUtility(gamma)

    # Income fluctuation problem: m' = R a + y(z'), a >= -b. With
    # utype=true, it is built from the utility type, otherwise from the
    # marginal utility and its inverse.
    function ifp_egm(; R=1.01, beta=0.96, gamma=1.5,
                     mc=MarkovChain([0.6 0.4; 0.05 0.95], [-10.0, log(2.0)]),
                     y=exp, b=0.0, a_grid=range(-b, 16.0, length=200),
                     utype=false)
        transition, transition_a = (a, z, e) -> R * a + y(z), (a, z, e) -> R
        utype && return EGMProblem(; u=u_type_egm(gamma), transition,
                                   transition_a, beta, a_grid, mc)
        u_prime, u_prime_inv = u_pair_egm(gamma)
        return EGMProblem(; u_prime, u_prime_inv, transition, transition_a,
                          beta, a_grid, mc)
    end

    # Consumption m - a(m, z_j)
    cons_egm(res, m, j) = m - res(m, j)

    @testset "interpolation" begin
        xs_egm, ys_egm = [0.0, 1.0, 2.0], [0.0, 1.0, 3.0]
        @test QuantEcon._egm_interp(xs_egm, ys_egm, 0.5) ≈ 0.5
        @test QuantEcon._egm_interp(xs_egm, ys_egm, 1.5) ≈ 2.0
        @test QuantEcon._egm_interp(xs_egm, ys_egm, 3.0) ≈ 5.0   # extrapolation
        @test QuantEcon._egm_interp(xs_egm, ys_egm, -1.0) ≈ 0.0
        @test QuantEcon._egm_interp([0.0, 0.0, 1.0], [0.0, 0.0, 2.0], 0.5) ≈ 1.0
    end

    @testset "power_grid" begin
        g_egm = QuantEcon.power_grid(5, 0.0, 16.0; k=2.0)
        @test g_egm ≈ [0.0, 1.0, 4.0, 9.0, 16.0]
        g2_egm = QuantEcon.power_grid(3, -1.0, 3.0; k=1.0)
        @test g2_egm ≈ [-1.0, 1.0, 3.0]
    end

    @testset "constructor checks" begin
        common_egm = (transition=(a, z, e) -> a, transition_a=(a, z, e) -> 1.0,
                      beta=0.9)
        u_egm = (u=LogUtility(),)
        up_egm = (u_prime=c -> 1 / c, u_prime_inv=x -> 1 / x)
        r_egm = (reward_m=(m, z, a) -> 1 / (m - a),
                 foc_inv=(x, z, a) -> a + 1 / x)

        # the same input checks for each way to give the reward
        for reward_egm in (u_egm, up_egm, r_egm)
            make_egm = (; kwargs...) -> EGMProblem(; common_egm..., reward_egm...,
                                                   kwargs...)
            @test make_egm(a_grid=[0.0, 1.0]) isa EGMProblem
            @test_throws ArgumentError make_egm(a_grid=[1.0, 0.5])
            @test_throws ArgumentError make_egm(a_grid=[0.0])
            @test_throws ArgumentError make_egm(a_grid=[0.0, 1.0],
                                                shocks=[1.0, 2.0],
                                                weights=[0.5, 0.6])
            @test_throws ArgumentError make_egm(a_grid=[0.0, 1.0],
                                                shocks=[1.0, 2.0],
                                                weights=[1.0])
            # a_grid is required
            @test_throws UndefKeywordError make_egm()
        end

        # the reward must be given in exactly one way
        for reward_egm in ((;), (u_prime=up_egm.u_prime,),
                           (u_prime_inv=up_egm.u_prime_inv,),
                           (reward_m=r_egm.reward_m,), (foc_inv=r_egm.foc_inv,),
                           (u_prime=up_egm.u_prime, foc_inv=r_egm.foc_inv),
                           (; u_egm..., reward_m=r_egm.reward_m),
                           (; u_egm..., u_prime=up_egm.u_prime),
                           (; u_egm..., up_egm...), (; u_egm..., r_egm...),
                           (; up_egm..., r_egm...),
                           (; u_egm..., up_egm..., r_egm...))
            @test_throws ArgumentError EGMProblem(; common_egm...,
                                                  a_grid=[0.0, 1.0],
                                                  reward_egm...)
        end
    end

    @testset "feasibility check" begin
        mc_loose_egm = MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0]))
        # The IFP of ifp_egm with a borrowing limit of 60, built from
        # reward_m and foc_inv, for which the constructor does not check the
        # consumption, so that the check in solve is tested
        function loose_egm(gamma)
            u_prime, u_prime_inv = u_pair_egm(gamma)
            return EGMProblem(; reward_m=(m, z, a) -> u_prime(m - a),
                              foc_inv=(x, z, a) -> a + u_prime_inv(x),
                              transition=(a, z, e) -> 1.01 * a + exp(z),
                              transition_a=(a, z, e) -> 1.01, beta=0.96,
                              a_grid=range(-60.0, 16.0, length=200),
                              mc=mc_loose_egm)
        end
        # income 0.5 cannot repay the interest on a debt of 60 at r = 0.01:
        # consumption is negative, so the marginal reward is negative (log)
        p_loose_egm = loose_egm(1.0)
        @test p_loose_egm.reward_m(
            p_loose_egm.transition(-60.0, log(0.5), 0.0), log(0.5), -60.0) < 0
        @test_throws ArgumentError solve(p_loose_egm)
        # ... or the marginal reward throws a DomainError (CRRA)
        p_loose_egm = loose_egm(1.5)
        @test_throws DomainError p_loose_egm.reward_m(
            p_loose_egm.transition(-60.0, log(0.5), 0.0), log(0.5), -60.0)
        @test_throws ArgumentError solve(p_loose_egm)
        # When u_prime is given, the constructor checks the consumption. For
        # gamma = 2 the marginal utility is positive also for negative
        # consumption, so the check in solve does not detect this: without
        # the check in the constructor, solve converges to a wrong solution
        # on the evenly spaced grid, and throws an error on an endogenous
        # grid that is not monotone on the power grid.
        @test u_pair_egm(2.0)[1](-0.1) > 0
        for gamma_egm in (1.0, 1.5, 2.0),
            grid_egm in (range(-60.0, 16.0, length=200),
                         QuantEcon.power_grid(200, -60.0, 16.0))
            @test_throws ArgumentError ifp_egm(; gamma=gamma_egm,
                                               mc=mc_loose_egm,
                                               a_grid=grid_egm)
        end
        # zero consumption next period gives an infinite marginal utility,
        # which is allowed
        p_cake_egm = ifp_egm(; R=1.0, gamma=1.0, y=z -> 0.0)
        @test p_cake_egm.reward_m(
            p_cake_egm.transition(0.0, 0.0, 0.0), 0.0, 0.0) == Inf
        @test QuantEcon._egm_check_feasible(p_cake_egm) === nothing
        # NaN is not allowed
        p_nan_egm = EGMProblem(; reward_m=(m, z, a) -> NaN,
                               foc_inv=(x, z, a) -> a + 1 / x,
                               transition=(a, z, e) -> a + 1.0,
                               transition_a=(a, z, e) -> 1.0,
                               beta=0.9, a_grid=[0.0, 1.0])
        @test_throws ArgumentError solve(p_nan_egm)
        # a debt of 40 can be repaid
        @test solve(ifp_egm(; gamma=1.0, b=40.0, mc=mc_loose_egm,
                            a_grid=QuantEcon.power_grid(200, -40.0, 16.0))).converged
        # errors other than a DomainError are not taken as infeasibility:
        # a reward_m with the wrong number of arguments throws a MethodError
        p_arity_egm = EGMProblem(; reward_m=(m, a) -> 1 / (m - a),
                                 foc_inv=(x, z, a) -> a + 1 / x,
                                 transition=(a, z, e) -> a + 1.0,
                                 transition_a=(a, z, e) -> 1.0,
                                 beta=0.9, a_grid=[0.0, 1.0])
        @test_throws MethodError solve(p_arity_egm)
    end

    @testset "fields" begin
        mc_f_egm = MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0]))
        p_egm = ifp_egm(; mc=mc_f_egm)
        @test p_egm.mc === mc_f_egm
        @test p_egm.beta == 0.96
        @test p_egm.a_grid == collect(range(0.0, 16.0, length=200))
        @test p_egm.shocks == [0.0]
        @test p_egm.weights == [1.0]
        @test p_egm.reward_m(3.0, 0.0, 2.0) ≈ 1.0                # u'(3 - 2)
        @test p_egm.foc_inv(8.0, 0.0, 2.0) ≈ 2.0 + 8.0^(-1 / 1.5)  # a + u'^{-1}(x)
        @test p_egm.transition(2.0, log(0.5), 0.0) ≈ 1.01 * 2.0 + 0.5
        @test p_egm.transition_a(2.0, log(0.5), 0.0) == 1.01
    end

    @testset "constructor from a utility type" begin
        mc_u_egm = MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0]))
        for gamma_egm in (1.0, 1.5)
            u_egm = u_type_egm(gamma_egm)
            p_egm = ifp_egm(; gamma=gamma_egm, mc=mc_u_egm, utype=true)
            @test p_egm.reward_m(3.0, 0.0, 2.5) == derivative(u_egm, 0.5)
            @test p_egm.foc_inv(2.0, 0.0, 1.0) == 1.0 + derivativeinv(u_egm, 2.0)
            @test p_egm.mc === mc_u_egm
            @test p_egm.shocks == [0.0]
            @test p_egm.weights == [1.0]
            # same result as from the marginal utility
            res_u_egm = solve(p_egm)
            res_f_egm = solve(ifp_egm(; gamma=gamma_egm, mc=mc_u_egm))
            @test res_u_egm.num_iter == res_f_egm.num_iter
            @test res_u_egm.m ≈ res_f_egm.m atol=1e-10
            @test res_u_egm.a_grid == res_f_egm.a_grid
        end
        # negative consumption next period at the lower bound: income 0.5
        # cannot repay the interest on a debt of 60 at r = 0.01. The utility
        # types extend u linearly, so the marginal utility stays positive and
        # the constructor has to catch this.
        @test derivative(LogUtility(), -0.1) > 0
        for gamma_egm in (1.0, 1.5)
            @test_throws ArgumentError ifp_egm(; gamma=gamma_egm, b=60.0,
                                               mc=mc_u_egm, utype=true)
        end
        # a debt of 40 can be repaid
        @test solve(ifp_egm(; gamma=1.0, b=40.0, mc=mc_u_egm, utype=true,
                            a_grid=QuantEcon.power_grid(200, -40.0, 16.0))).converged
        # zero consumption next period is allowed
        p_cake_egm = ifp_egm(; R=1.0, gamma=1.5, y=z -> 0.0, utype=true)
        @test solve(p_cake_egm).converged
    end

    @testset "result" begin
        p_egm = ifp_egm(; a_grid=QuantEcon.power_grid(200, 0.0, 16.0))
        res_egm = solve(p_egm)
        @test res_egm isa QuantEcon.EGMResult
        @test size(res_egm.m) == (200, 2)
        @test res_egm.a_grid == p_egm.a_grid
        @test res_egm.a_grid !== p_egm.a_grid    # a copy
        # the constraint binds below the endogenous grid
        @test res_egm(res_egm.m[1, 2] / 2, 2) == p_egm.a_grid[1]
        @test res_egm(res_egm.m[10, 1], 1) ≈ p_egm.a_grid[10]
        # egm_step maps the result to itself up to the tolerance
        m_egm = QuantEcon.egm_step(p_egm, res_egm.m)
        @test size(m_egm) == size(res_egm.m)
        @test maximum(abs.(m_egm .- res_egm.m)) < 1e-5
        # m_in must have one row for each point of a_grid and one column for
        # each exogenous state
        @test_throws DimensionMismatch QuantEcon.egm_step(
            p_egm, res_egm.m[1:end-1, :])
        @test_throws DimensionMismatch QuantEcon.egm_step(
            p_egm, res_egm.m[:, 1:1])
        # the iteration limit
        res_egm = @test_logs (:warn, r"max_iter attained") solve(p_egm; max_iter=3)
        @test !res_egm.converged
        @test res_egm.num_iter == 3
        @test_throws ArgumentError solve(p_egm; max_iter=0)
        # no warning when the iteration converges, also at max_iter
        res_egm = @test_logs solve(p_egm)
        @test res_egm.converged
        res2_egm = @test_logs solve(p_egm; max_iter=res_egm.num_iter)
        @test res2_egm.converged
        @test res2_egm.m == res_egm.m
    end

    @testset "endogenous grid check" begin
        @test QuantEcon._egm_check_grid([0.0 0.0; 1.0 2.0]) === nothing
        @test_throws ArgumentError QuantEcon._egm_check_grid([0.0 1.0; 1.0 0.0])
        # `issorted` does not detect a NaN at the end of a column
        m_nan_egm = [0.0 0.0; 1.0 NaN]
        @test all(issorted, eachcol(m_nan_egm))
        err_nan_egm = ArgumentError("endogenous grid contains NaN")
        @test_throws err_nan_egm QuantEcon._egm_check_grid(m_nan_egm)
        # with no income, a gross return of zero with positive probability
        # gives 0 * Inf in the expectation at every grid point
        up_egm, upi_egm = u_pair_egm(1.5)
        p_nan_egm = EGMProblem(; u_prime=up_egm, u_prime_inv=upi_egm,
                               transition=(a, z, e) -> e * a,
                               transition_a=(a, z, e) -> e, beta=0.96,
                               a_grid=range(0.0, 16.0, length=200),
                               shocks=[0.0, 1.0])
        @test_throws err_nan_egm solve(p_nan_egm)
    end

    @testset "first iteration" begin
        # the action tomorrow is a_grid[1] in every state
        mc_i_egm = MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0]))
        p_egm = ifp_egm(; gamma=1.0, b=1.0, mc=mc_i_egm)
        res_egm = @test_logs (:warn, r"max_iter attained") solve(p_egm; max_iter=1)
        @test !res_egm.converged
        @test res_egm.num_iter == 1
        m_egm = [a + 1 / (0.96 * 1.01 * sum(mc_i_egm.p[j, k] /
                          (1.01 * a + exp(mc_i_egm.state_values[k]) + 1.0)
                          for k in 1:2))
                 for a in p_egm.a_grid, j in 1:2]
        @test res_egm.m ≈ m_egm
    end

    @testset "zero probabilities" begin
        # With zero income, consumption next period is zero at a = 0 and the
        # marginal utility is infinite. Where this has zero probability, it
        # must not enter the expectation, as 0 * Inf is NaN.
        tol_egm = 1e-10
        # zero transition probabilities: with an identity transition matrix,
        # each state is a separate problem with constant income
        res_egm = solve(ifp_egm(; y=identity,
                                mc=MarkovChain([1.0 0.0; 0.0 1.0], [0.0, 1.0]));
                        tol=tol_egm)
        @test res_egm.converged
        for (j, y_egm) in enumerate((0.0, 1.0))
            res1_egm = solve(ifp_egm(; y=identity,
                                     mc=MarkovChain(ones(1, 1), [y_egm]));
                             tol=tol_egm)
            @test res1_egm.converged
            @test res_egm.m[:, j] ≈ res1_egm.m[:, 1] atol=1e-8
        end
        # zero weights: the result does not depend on such a node
        up_egm, upi_egm = u_pair_egm(1.5)
        solve_shocks_egm(shocks, weights) = solve(EGMProblem(;
            u_prime=up_egm, u_prime_inv=upi_egm,
            transition=(a, z, e) -> 1.01 * a + e,
            transition_a=(a, z, e) -> 1.01,
            beta=0.96, a_grid=range(0.0, 16.0, length=200), shocks, weights))
        res_w_egm = solve_shocks_egm([0.0, 1.0], [0.0, 1.0])
        res_e_egm = solve_shocks_egm([1.0], [1.0])
        @test res_w_egm.converged
        @test res_w_egm.m == res_e_egm.m
    end

    @testset "general reward: optimal growth with log utility" begin
        # reward log(m - a) given through reward_m and foc_inv directly
        alpha_egm, beta_egm = 0.4, 0.96
        shocks_egm = exp.(0.1 .* randn(MersenneTwister(1234), 250))
        p_egm = EGMProblem(;
            reward_m=(m, z, a) -> 1 / (m - a), foc_inv=(x, z, a) -> a + 1 / x,
            transition=(a, z, e) -> a^alpha_egm * e,
            transition_a=(a, z, e) -> alpha_egm * a^(alpha_egm - 1) * e,
            beta=beta_egm, a_grid=range(1e-4, 4.0, length=120),
            shocks=shocks_egm)
        res_egm = solve(p_egm)
        @test res_egm.converged
        c_egm = res_egm.m[:, 1] .- res_egm.a_grid
        # analytical solution c(m) = (1 - alpha beta) m
        @test maximum(abs.(c_egm .- (1 - alpha_egm * beta_egm) .* res_egm.m[:, 1])) < 1e-4
    end

    @testset "cake eating as a special case of the IFP" begin
        for gamma_egm in (1.0, 1.5)
            beta_egm = 0.94
            p_egm = ifp_egm(; R=1.0, beta=beta_egm, gamma=gamma_egm,
                            y=z -> 0.0)
            res_egm = solve(p_egm)
            @test res_egm.converged
            # analytical solution c = (1 - beta^(1/gamma)) m
            errs_egm = [abs(cons_egm(res_egm, m, 1) -
                            (1 - beta_egm^(1 / gamma_egm)) * m)
                        for m in range(0.1, 15.0, length=50)]
            @test maximum(errs_egm) < 1e-3
        end
    end

    @testset "Euler equation in the IFP" begin
        R_egm, gamma_egm = 1.01, 1.5
        p_egm = ifp_egm(; a_grid=QuantEcon.power_grid(200, 0.0, 16.0))
        res_egm = solve(p_egm)
        @test res_egm.converged
        P_egm, z_egm = p_egm.mc.p, p_egm.mc.state_values
        max_res_egm = 0.0
        ineq_ok_egm = true
        for j in 1:2, m in range(0.01, 15.0, length=400)
            c = cons_egm(res_egm, m, j)
            rhs = p_egm.beta * R_egm * sum(P_egm[j, k] *
                  cons_egm(res_egm, R_egm * (m - c) + exp(z_egm[k]), k)^(-gamma_egm)
                  for k in 1:2)
            if c < m - 1e-10
                max_res_egm = max(max_res_egm,
                                  abs(c^(-gamma_egm) - rhs) / c^(-gamma_egm))
            else
                ineq_ok_egm = ineq_ok_egm && (c^(-gamma_egm) >= rhs - 1e-9)
            end
        end
        @test max_res_egm < 5e-3     # equality at interior choices
        @test ineq_ok_egm            # inequality where the constraint binds
    end

    @testset "stochastic returns" begin
        zeta_egm = exp.(0.16 .* randn(MersenneTwister(0), 200))
        up_egm, upi_egm = u_pair_egm(1.5)
        p_egm = EGMProblem(; u_prime=up_egm, u_prime_inv=upi_egm,
                           transition=(a, z, e) -> e * a + exp(z),
                           transition_a=(a, z, e) -> e,
                           beta=0.9, a_grid=range(0.0, 30.0, length=200),
                           mc=MarkovChain([0.9 0.1; 0.1 0.9], [0.0, 0.5]),
                           shocks=zeta_egm)
        res_egm = solve(p_egm)
        @test res_egm.converged
        @test all(issorted(res_egm.m[:, j]) for j in 1:2)
    end

    # Largest relative Euler residual at interior choices, and whether the
    # Euler inequality holds where the constraint binds. For the reward
    # u(m - a), -r_a(m, z, a) equals reward_m(m, z, a).
    function euler_check_egm(p, res, ms)
        a_min = p.a_grid[1]
        z_vals, P = p.mc.state_values, p.mc.p
        worst, ineq_ok = 0.0, true
        for j in eachindex(z_vals), m in ms
            a = res(m, j)
            rhs = 0.0
            for k in eachindex(z_vals), l in eachindex(p.shocks)
                e = p.shocks[l]
                m_next = p.transition(a, z_vals[k], e)
                rhs += P[j, k] * p.weights[l] * p.transition_a(a, z_vals[k], e) *
                       p.reward_m(m_next, z_vals[k], res(m_next, k))
            end
            rhs *= p.beta
            lhs = p.reward_m(m, z_vals[j], a)
            if a > a_min + 1e-10
                worst = max(worst, abs(lhs - rhs) / lhs)
            else
                ineq_ok = ineq_ok && lhs >= rhs * (1 - 1e-9)
            end
        end
        return worst, ineq_ok
    end

    @testset "borrowing limit" begin
        for b_egm in (1.0, 3.0)
            mc_b_egm = MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0]))
            p_egm = ifp_egm(; gamma=1.0, mc=mc_b_egm, b=b_egm,
                            a_grid=QuantEcon.power_grid(200, -b_egm, 16.0))
            res_egm = solve(p_egm)
            @test res_egm.converged
            @test res_egm.a_grid[1] == -b_egm
            # spend down to the limit where the constraint binds
            m_low_egm = (-b_egm + res_egm.m[1, 1]) / 2
            @test res_egm(m_low_egm, 1) == -b_egm
            @test cons_egm(res_egm, m_low_egm, 1) ≈ m_low_egm + b_egm
            worst_egm, ineq_ok_egm = euler_check_egm(
                p_egm, res_egm, range(-b_egm + 0.05, 15.0, length=300))
            @test worst_egm < 1e-3
            @test ineq_ok_egm
        end
    end

    @testset "two IID shocks given as tuples" begin
        rng_egm = MersenneTwister(1234)
        zeta_egm = exp.(0.16 .* randn(rng_egm, 10))   # return shock
        eta_egm = randn(rng_egm, 10)                  # income shock
        pairs_egm = vec([(zeta, eta) for zeta in zeta_egm, eta in eta_egm])
        up_egm, upi_egm = u_pair_egm(1.5)
        p_egm = EGMProblem(;
            u_prime=up_egm, u_prime_inv=upi_egm,
            transition=(a, z, e) -> e[1] * a + exp(0.5 + 0.2 * e[2] + z),
            transition_a=(a, z, e) -> e[1],
            beta=0.9, a_grid=QuantEcon.power_grid(200, 0.0, 40.0),
            mc=MarkovChain([0.9 0.1; 0.1 0.9], [0.0, 0.5]), shocks=pairs_egm)
        res_egm = solve(p_egm)
        @test res_egm.converged
        worst_egm, ineq_ok_egm = euler_check_egm(
            p_egm, res_egm, range(0.1, 30.0, length=300))
        @test worst_egm < 1e-3
        @test ineq_ok_egm
    end

    @testset "general reward: labor supply" begin
        # Utility u(c - l^(1+phi)/(1+phi)) with the budget c + a = m + z l.
        # The optimal labor supply is l = z^(1/phi), so that the reward is
        # u(m + k(z) - a) with k(z) = phi/(1+phi) z^((1+phi)/phi), and the
        # problem is the IFP with income k(z) in the state m + k(z).
        phi_egm, R_egm, gamma_egm = 2.0, 1.01, 1.5
        k_egm = z -> phi_egm / (1 + phi_egm) * z^((1 + phi_egm) / phi_egm)
        up_egm, upi_egm = u_pair_egm(gamma_egm)
        mc_l_egm = MarkovChain([0.6 0.4; 0.05 0.95], [0.5, 1.0])  # wages
        grid_egm = QuantEcon.power_grid(200, 0.0, 16.0)
        p_egm = EGMProblem(;
            reward_m=(m, z, a) -> up_egm(m + k_egm(z) - a),
            foc_inv=(x, z, a) -> a - k_egm(z) + upi_egm(x),
            transition=(a, z, e) -> R_egm * a,
            transition_a=(a, z, e) -> R_egm,
            beta=0.96, a_grid=grid_egm, mc=mc_l_egm)
        res_egm = solve(p_egm)
        @test res_egm.converged
        res_ifp_egm = solve(ifp_egm(; R=R_egm, gamma=gamma_egm, mc=mc_l_egm,
                                    y=k_egm, a_grid=grid_egm))
        @test res_ifp_egm.converged
        z_l_egm = mc_l_egm.state_values
        for j in 1:2, m in range(0.0, 15.0, length=300)
            @test res_egm(m, j) ≈ res_ifp_egm(m + k_egm(z_l_egm[j]), j) atol=1e-10
        end
    end

    @testset "general reward: interest rate depending on borrowing" begin
        # Budget c + q(a) a = m with the price of the asset
        # q(a) = 1 / (1.03 + 0.02 (exp(-a) - 1)), so that the interest rate
        # rises with borrowing, and m' = a + z'. The reward is
        # u(m - q(a) a), so -r_a = u'(c) (q(a) a)' differs from r_m = u'(c).
        # (q(a) a)' is positive for a >= -1.
        gamma_egm = 1.5
        up_egm, upi_egm = u_pair_egm(gamma_egm)
        q_egm = a -> 1 / (1.03 + 0.02 * (exp(-a) - 1))
        dqa_egm = a -> (1.01 + 0.02 * exp(-a) * (1 + a)) /
                       (1.01 + 0.02 * exp(-a))^2               # (q(a) a)'
        a_min_egm = -1.0
        mc_q_egm = MarkovChain([0.6 0.4; 0.05 0.95], [0.5, 1.0])  # income
        p_egm = EGMProblem(;
            reward_m=(m, z, a) -> up_egm(m - q_egm(a) * a),
            foc_inv=(x, z, a) -> q_egm(a) * a + upi_egm(x / dqa_egm(a)),
            transition=(a, z, e) -> a + z,
            transition_a=(a, z, e) -> 1.0,
            beta=0.96, a_grid=QuantEcon.power_grid(200, a_min_egm, 16.0),
            mc=mc_q_egm)
        res_egm = solve(p_egm)
        @test res_egm.converged
        # -r_a differs from r_m: at c = 1 and a = 0, u'(1) = 1 and
        # (q(a) a)' = q(0) = 1 / 1.03
        @test dqa_egm(0.0) ≈ 1 / 1.03
        @test p_egm.reward_m(1.0, 0.5, 0.0) * dqa_egm(0.0) <
              p_egm.reward_m(1.0, 0.5, 0.0)

        z_q_egm, P_q_egm = mc_q_egm.state_values, mc_q_egm.p
        worst_egm, ineq_ok_egm, n_bind_egm = 0.0, true, 0
        for j in 1:2, m in range(-0.9, 15.0, length=300)
            a = res_egm(m, j)
            lhs = up_egm(m - q_egm(a) * a) * dqa_egm(a)       # -r_a
            rhs = p_egm.beta * sum(
                P_q_egm[j, k] *
                up_egm(a + z_q_egm[k] -
                       q_egm(res_egm(a + z_q_egm[k], k)) *
                       res_egm(a + z_q_egm[k], k))
                for k in 1:2)
            if a > a_min_egm + 1e-10
                worst_egm = max(worst_egm, abs(lhs - rhs) / lhs)
            else
                ineq_ok_egm = ineq_ok_egm && lhs >= rhs * (1 - 1e-9)
                n_bind_egm += 1
            end
        end
        @test worst_egm < 1e-3     # equality at interior choices
        @test ineq_ok_egm          # inequality where the constraint binds
        @test n_bind_egm > 0       # the constraint binds at some points
    end

    # Models from the QuantEcon lectures, built from the utility types. The
    # lectures use evenly spaced grids; except for the first model, the grids
    # here are `power_grid`
    @testset "lecture models" begin
        # Optimal Growth II (Julia lecture): log utility, f(k) = k^alpha
        alpha_lec, beta_lec = 0.65, 0.95
        shocks_lec = exp.(0.1 .* randn(MersenneTwister(42), 250))
        p_lec = EGMProblem(;
            u=LogUtility(), transition=(a, z, e) -> a^alpha_lec * e,
            transition_a=(a, z, e) -> alpha_lec * a^(alpha_lec - 1) * e,
            beta=beta_lec, a_grid=range(1e-6, 4.0, length=200),
            shocks=shocks_lec)
        res_lec = solve(p_lec)
        @test res_lec.converged
        errs_lec = [abs(cons_egm(res_lec, y, 1) - (1 - alpha_lec * beta_lec) * y)
                    for y in range(0.05, 4.0, length=100)]
        @test maximum(errs_lec) < 1e-4

        # IFP III (Python lecture): values from a NumPy implementation of the
        # same algorithm, on the same grid
        res_lec = solve(ifp_egm(; a_grid=QuantEcon.power_grid(200, 0.0, 16.0),
                                utype=true))
        @test res_lec.num_iter == 79
        ref_lec = [0.15296134945366843 0.3388851397592786;
                   0.2984629603484307 0.6310622198980002;
                   1.1888533426812482 1.6349370696860877;
                   1.8632328685900803 2.15840662211809]
        for (i, m) in enumerate((0.5, 1.0, 5.0, 10.0)), j in 1:2
            @test cons_egm(res_lec, m, j) ≈ ref_lec[i, j] atol=1e-6
        end

        # Optimal savings with log utility, income 0.5 and 1.0, and borrowing
        # limits b = 0 and b = 1 (the model of the Julia lecture "Optimal
        # Savings III" before its revision in December 2026)
        mc_lec = MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0]))
        ref0_lec = [0.0 0.0;
                    0.8013443751427481 0.9676182760316792;
                    1.409099042458198 1.4704807122997703;
                    1.8016858317673554 1.8448767536477857]
        ref1_lec = [0.7934444420888815 0.9594835204912067;
                    1.0312290908317863 1.1448885448963744;
                    1.4865142607860091 1.5415297549775842;
                    1.856071234825249 1.8975335816424832]
        for (b_lec, refb_lec) in ((0.0, ref0_lec), (1.0, ref1_lec))
            res_lec = solve(ifp_egm(; gamma=1.0, mc=mc_lec, b=b_lec,
                            a_grid=QuantEcon.power_grid(200, -b_lec, 16.0),
                            utype=true))
            @test res_lec.converged
            for (i, m) in enumerate((0.0, 1.0, 5.0, 10.0)), j in 1:2
                @test cons_egm(res_lec, m, j) ≈ refb_lec[i, j] atol=1e-6
            end
        end

        # IFP V (Python lecture): stochastic returns and income, with a
        # smaller number of shock draws than the lecture
        gamma_lec, ar_lec, br_lec, ay_lec, by_lec = 1.5, 0.16, 0.0, 0.2, 0.5
        rng_lec = MersenneTwister(1234)
        eta_lec, zeta_lec = randn(rng_lec, 20), randn(rng_lec, 20)
        p_lec = EGMProblem(; u=CRRAUtility(gamma_lec),
            transition=(a, z, e) -> exp(ar_lec * e[1] + br_lec) * a +
                                    exp(ay_lec * e[2] + z * by_lec),
            transition_a=(a, z, e) -> exp(ar_lec * e[1] + br_lec),
            beta=0.96, a_grid=QuantEcon.power_grid(200, 0.0, 100.0),
            mc=MarkovChain([0.9 0.1; 0.1 0.9], [0.0, 1.0]),
            shocks=vec([(zeta, eta) for zeta in zeta_lec, eta in eta_lec]))
        res_lec = solve(p_lec)
        @test res_lec.converged
        worst_lec, ineq_ok_lec = euler_check_egm(
            p_lec, res_lec, range(0.05, 60.0, length=200))
        @test worst_lec < 5e-3
        @test ineq_ok_lec
    end

end  # @testset

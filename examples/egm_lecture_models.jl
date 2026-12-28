# Solve four models from the QuantEcon lectures with the endogenous grid method.
#
#   1. Optimal Growth II: Time Iteration (Julia lecture)
#   2. The Income Fluctuation Problem III (Python lecture)
#   3. The Income Fluctuation Problem V (Python lecture)
#   4. Optimal savings with log utility and a borrowing limit (the model of the
#      Julia lecture "Optimal Savings III" before its revision in December 2026)
#
# The preference, technology and income parameters are those of the lectures.
# The shock draws differ. The lectures use evenly spaced grids; models 2 to 4
# are solved here on `QuantEcon.power_grid`, which has more points near the
# lower bound of the action, where the consumption function is most curved.
#
# Run from the repository root:
#     julia --project=. examples/egm_lecture_models.jl

using QuantEcon
using Printf
using Random

# Utility type for log (gamma = 1) and CRRA utility
utility(gamma) = gamma == 1 ? LogUtility() : CRRAUtility(gamma)

# Income fluctuation problem: m' = R a + y(z'), a >= -b, where m is cash on
# hand and a is saving
function ifp(; R=1.01, beta=0.96, gamma=1.5,
             mc=MarkovChain([0.6 0.4; 0.05 0.95], [-10.0, log(2.0)]),
             y=exp, b=0.0, a_grid=range(-b, 16.0, length=200))
    return EGMProblem(; u=utility(gamma), transition=(a, z, e) -> R * a + y(z),
                      transition_a=(a, z, e) -> R, beta, a_grid, mc)
end

# Consumption m - a(m, z_j)
cons(res, m, j) = m - res(m, j)

# Largest relative Euler residual at interior choices, and whether the Euler
# inequality holds where the constraint binds. For the reward u(m - a),
# -r_a(m, z, a) equals reward_m(m, z, a).
function euler_check(p, res, ms)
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

function report(name, res)
    @printf("%s\n  converged: %s, iterations: %d\n", name, res.converged,
            res.num_iter)
end

# Consumption on the endogenous states ms
function print_policy(res, ms, labels)
    @printf("  %8s", "m")
    for lab in labels
        @printf("  %12s", lab)
    end
    println()
    for m in ms
        @printf("  %8.2f", m)
        for j in eachindex(labels)
            @printf("  %12.4f", cons(res, m, j))
        end
        println()
    end
end

# == 1. Optimal Growth II =================================================
# m' = f(a) xi' with f(k) = k^alpha, log utility, lognormal shocks; the
# action a is the capital stock
let alpha = 0.65, beta = 0.95
    shocks = exp.(0.0 .+ 0.1 .* randn(MersenneTwister(42), 250))
    transition = (a, z, e) -> a^alpha * e
    transition_a = (a, z, e) -> alpha * a^(alpha - 1) * e
    a_grid = range(1e-6, 4.0, length=200)
    p = EGMProblem(; u=LogUtility(), transition, transition_a, beta, a_grid,
                   shocks)
    res = solve(p)
    report("1. Optimal Growth II (log utility)", res)
    err = maximum(abs(cons(res, y, 1) - (1 - alpha * beta) * y)
                  for y in range(0.05, 4.0, length=200))
    @printf("  max |c(y) - (1 - alpha beta) y| = %.2e\n", err)

    # exercise in the lecture: CRRA utility
    p = EGMProblem(; u=CRRAUtility(1.5), transition, transition_a, beta, a_grid,
                   shocks)
    res = solve(p)
    report("   Optimal Growth II (CRRA, gamma = 1.5)", res)
    worst, _ = euler_check(p, res, range(0.05, 3.5, length=100))
    @printf("  max Euler residual = %.2e\n", worst)
end

# == 2. Income Fluctuation Problem III ====================================
# m' = R (m - c) + y(z'), CRRA utility, two-state Markov income
let
    p = ifp(; a_grid=QuantEcon.power_grid(200, 0.0, 16.0))
    res = solve(p)
    report("2. Income Fluctuation Problem III", res)
    worst, ineq_ok = euler_check(p, res, range(0.01, 15.0, length=300))
    @printf("  max Euler residual = %.2e, inequality holds: %s\n", worst, ineq_ok)
    print_policy(res, (0.5, 1.0, 5.0, 10.0), ("bad state", "good state"))
end

# == 3. Income Fluctuation Problem V ======================================
# m' = R(zeta') (m - c) + Y(z', eta'), 100 x 100 shock draws as in the lecture
let gamma = 1.5, beta = 0.96, a_r = 0.16, b_r = 0.0, a_y = 0.2, b_y = 0.5
    rng = MersenneTwister(1234)
    eta_draws, zeta_draws = randn(rng, 100), randn(rng, 100)
    pairs = vec([(zeta, eta) for zeta in zeta_draws, eta in eta_draws])
    p = EGMProblem(; u=CRRAUtility(gamma),
                   transition=(a, z, e) -> exp(a_r * e[1] + b_r) * a +
                                           exp(a_y * e[2] + z * b_y),
                   transition_a=(a, z, e) -> exp(a_r * e[1] + b_r),
                   beta, a_grid=QuantEcon.power_grid(100, 0.0, 100.0),
                   mc=MarkovChain([0.9 0.1; 0.1 0.9], [0.0, 1.0]),
                   shocks=pairs)
    res = solve(p)
    report("3. Income Fluctuation Problem V", res)
    worst, ineq_ok = euler_check(p, res, range(0.05, 60.0, length=60))
    @printf("  max Euler residual = %.2e, inequality holds: %s\n", worst, ineq_ok)
    @printf("  constraint binds for m <= %.3f (z = 0), %.3f (z = 1)\n",
            res.m[1, 1], res.m[1, 2])
    print_policy(res, (1.0, 5.0, 20.0, 50.0), ("z = 0", "z = 1"))
end

# == 4. Optimal savings with a borrowing limit ============================
# In the timing of the lecture, c + a' <= R a + z and a' >= -b. With cash on
# hand m = R a + z this is a' = m - c >= -b and m' = R a' + z'.
let
    mc = MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0]))
    for (r, b) in ((0.01, 0.0), (0.03, 0.0), (0.01, 1.0), (0.01, 3.0))
        R = 1 + r
        p = ifp(; R=R, gamma=1.0, mc=mc, b=b,
                a_grid=QuantEcon.power_grid(200, -b, 16.0))
        res = solve(p)
        report(@sprintf("4. Optimal savings (r = %.2f, b = %.1f)", r, b), res)
        worst, ineq_ok = euler_check(p, res, range(-b + 0.05, 15.0, length=300))
        @printf("  max Euler residual = %.2e, inequality holds: %s\n", worst, ineq_ok)
        # consumption as a function of assets a in the timing of the lecture
        println("  consumption c(a, z) = R a + z - a'(R a + z, z):")
        @printf("  %8s  %12s  %12s\n", "a", "z = 0.5", "z = 1.0")
        for a in (-b, 0.0, 2.0, 5.0, 10.0)
            @printf("  %8.2f  %12.4f  %12.4f\n", a,
                    cons(res, R * a + 0.5, 1), cons(res, R * a + 1.0, 2))
        end
    end
end

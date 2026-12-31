# Consumption, saving and labor supply with the endogenous grid method: an
# example of a reward that is not of the form u(m - a).
#
# Given the assets m and the wage z, the agent chooses consumption c, labor l
# and saving a >= 0 to maximize the expected discounted sum of
#
#     u(c - l^(1+phi) / (1+phi)),    u(x) = x^(1-gamma) / (1-gamma),
#
# subject to c + a = m + z l and m' = R a. Labor does not affect the next
# period, and its first order condition is z = l^phi. With l = z^(1/phi), the
# reward is
#
#     r(m, z, a) = u(m + k(z) - a),    k(z) = phi / (1+phi) z^((1+phi)/phi),
#
# so that r_m = u'(m + k(z) - a), and -r_a = x gives
# m = a - k(z) + (u')^{-1}(x).
#
# Run from the repository root:
#     julia --project=. examples/egm_labor_supply.jl

using QuantEcon
using Printf

R, beta, gamma, phi = 1.01, 0.96, 1.5, 2.0
mc = MarkovChain([0.6 0.4; 0.05 0.95], [0.5, 1.0])   # wages

labor(z) = z^(1 / phi)
k(z) = phi / (1 + phi) * z^((1 + phi) / phi)

p = EGMProblem(; reward_m=(m, z, a) -> (m + k(z) - a)^(-gamma),
               foc_inv=(x, z, a) -> a - k(z) + x^(-1 / gamma),
               transition=(a, z, e) -> R * a,
               transition_a=(a, z, e) -> R,
               beta, a_grid=QuantEcon.power_grid(200, 0.0, 16.0), mc)
res = solve(p)
@printf("converged: %s, iterations: %d\n", res.converged, res.num_iter)

for (j, z) in enumerate(mc.state_values)
    l = labor(z)
    @printf("wage %.1f: labor %.3f\n", z, l)
    println("      m    consumption    saving")
    for m in (0.0, 1.0, 5.0, 10.0)
        a = res(m, j)
        @printf("  %5.1f     %7.3f      %7.3f\n", m, m + z * l - a, a)
    end
end

# Comparison of EGM and time iteration by root finding
#
# Solve the same income fluctuation problem  m' = R (m - c) + y(z')  in two
# ways, and print the difference between the policy functions and the run
# times. The state m is cash on hand.
#
# Run from the repository root:
#     julia --project=. examples/egm_vs_time_iteration.jl

using QuantEcon
using Printf

const R_cmp, beta_cmp, gamma_cmp = 1.01, 0.96, 1.5
const mc_cmp = MarkovChain([0.6 0.4; 0.05 0.95], [log(0.5), log(2.0)])

# --- EGM ---------------------------------------------------------------
# The action a = m - c is saving, with m' = R a + y(z')
p = EGMProblem(; u=CRRAUtility(gamma_cmp),
               transition=(a, z, e) -> R_cmp * a + exp(z),
               transition_a=(a, z, e) -> R_cmp,
               beta=beta_cmp, a_grid=QuantEcon.power_grid(200, 0.0, 16.0), mc=mc_cmp)

# --- Time iteration by root finding (on a fixed grid of m) ------------
function K_root(c::Matrix{Float64}, grid::Vector{Float64}, P, y_vals)
    n_m, n_z = size(c)
    out = zeros(n_m, n_z)
    for j in 1:n_z, i in 2:n_m          # i = 1 is m = 0, where c = 0
        m = grid[i]
        # Euler equation residual  u'(t) - beta R E[u'(sigma(R(m - t) + y', z'))]
        h = t -> begin
            acc = 0.0
            for k in 1:n_z
                c_next = QuantEcon._egm_interp(grid, view(c, :, k),
                                               R_cmp * (m - t) + y_vals[k])
                acc += P[j, k] * max(c_next, 1e-300)^(-gamma_cmp)
            end
            t^(-gamma_cmp) - beta_cmp * R_cmp * acc
        end
        # If lhs >= rhs even when everything is consumed, the borrowing
        # constraint binds and c = m
        out[i, j] = h(m) >= 0 ? m : brent(h, 1e-10, m)
    end
    return out
end

function solve_root(grid, P, y_vals; tol=1e-5, max_iter=1000)
    c = repeat(grid, 1, length(y_vals))  # start from consuming everything
    for it in 1:max_iter
        c_new = K_root(c, grid, P, y_vals)
        err = maximum(abs.(c_new .- c))
        c = c_new
        err < tol && return c, it
    end
    return c, max_iter
end

grid = QuantEcon.power_grid(200, 0.0, 20.0)
P, y_vals = mc_cmp.p, exp.(mc_cmp.state_values)

# The first run includes compilation, so time the second run
solve(p); solve_root(grid, P, y_vals)
t0 = time()
res = solve(p)
t_egm = time() - t0
t0 = time()
c_root, it_root = solve_root(grid, P, y_vals)
t_root = time() - t0

# --- Comparison --------------------------------------------------------
max_diff = 0.0
for j in 1:2, m in range(0.05, 15.0, length=300)
    global max_diff = max(max_diff,
        abs((m - res(m, j)) - QuantEcon._egm_interp(grid, view(c_root, :, j), m)))
end

@printf("EGM            : %3d iterations, %.4f seconds\n", res.num_iter, t_egm)
@printf("root finding   : %3d iterations, %.4f seconds\n", it_root, t_root)
@printf("speed ratio    : %.1f\n", t_root / t_egm)
@printf("max difference in consumption: %.2e\n", max_diff)
# The upper end of the range where the borrowing constraint binds is the
# first point of the endogenous grid
@printf("constraint binds for m <= %.3f (bad state), %.3f (good state)\n",
        res.m[1, 1], res.m[1, 2])

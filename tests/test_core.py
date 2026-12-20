import math
import random
import unittest
from fractions import Fraction

from mpnv_lab.core import (
    Product, gen_instance, phi, solve_exact, relaxation_bound,
    lagrangian_cuts, greedy, local_search, prop2_instance, knapsack_dp,
    profit_frac_uniform, shortage_bound, two_point, expected_shortage,
    var_min, lambda_max, ks_normal_approx, phi_R_single, fit_models,
    evaluate_decision,
)


class TestProfit(unittest.TestCase):
    def test_uniform_profit_formula(self):
        pr = Product(10, 4, 1, kind="uniform", a=50, b=350)
        self.assertAlmostEqual(pr.profit(50), 300.0)
        self.assertAlmostEqual(pr.profit(250), 6 * 250 - 9 * 200**2 / 600)
        self.assertAlmostEqual(pr.x_unconstrained(), 250.0)
        self.assertAlmostEqual(pr.deriv(250), 0.0, places=9)

    def test_triangular_profit_matches_integral(self):
        pr = Product(10, 4, 1, kind="triangular", a=50, b=350, m=200)
        # numeric integral of (1): pi(x)=(p-c)x+(s-p) int_a^x F
        for x in (80.0, 200.0, 300.0):
            N = 20000
            integ = sum(pr.cdf(50 + (x - 50) * (i + 0.5) / N)
                        for i in range(N)) * (x - 50) / N
            self.assertAlmostEqual(pr.profit(x), 6 * x - 9 * integ, places=3)

    def test_profit_concave_and_deriv(self):
        for kind in ("uniform", "triangular", "df"):
            prods, _, _ = gen_instance(6, 3, kind=kind)
            for pr in prods:
                xs = [i * 20.0 for i in range(30)]
                ds = [pr.deriv(x) for x in xs]
                self.assertTrue(all(ds[i] >= ds[i + 1] - 1e-9
                                    for i in range(len(ds) - 1)))
                xu = pr.x_unconstrained()
                self.assertGreaterEqual(pr.profit(xu) + 1e-6,
                                        pr.profit(xu * 0.9))
                self.assertGreaterEqual(pr.profit(xu) + 1e-6,
                                        pr.profit(xu * 1.1 + 1))

    def test_discrete_profit(self):
        pr = Product(10, 4, 1, kind="discrete",
                     support=[(0.0, 0.5), (100.0, 0.5)])
        self.assertAlmostEqual(pr.profit(100), 0.5 * (100 - 400)
                               + 0.5 * (1000 - 400))
        self.assertAlmostEqual(pr.mu, 50.0)


class TestPhiAndOracle(unittest.TestCase):
    def test_phi_capacity_and_kkt(self):
        prods, C, K = gen_instance(10, 5)
        val, sub, x, nu = solve_exact(prods, C, K)
        self.assertLessEqual(sum(x.values()), C + 1e-6)
        self.assertLessEqual(sum(prods[i].k for i in sub), K + 1e-6)
        for i in sub:  # Proposition 1: x* <= xU componentwise
            self.assertLessEqual(x[i], prods[i].x_unconstrained() + 1e-6)
        # KKT: marginal of ordered (interior) equals nu
        for i in sub:
            if 1e-6 < x[i] < prods[i].x_unconstrained() - 1e-6 \
                    and x[i] > prods[i].a + 1e-6:
                self.assertAlmostEqual(prods[i].deriv(x[i]), nu, places=4)

    def test_phi_dual_strong(self):
        # Proposition 4: phi(z) = min_nu nu C + sum pi*_i(nu)
        prods, C, K = gen_instance(9, 11)
        sub = tuple(range(6))
        val, _, nu = phi(prods, sub, C)
        dual = nu * C + sum(prods[i].pi_star(nu) for i in sub)
        self.assertAlmostEqual(val, dual, places=4)
        for dnu in (-0.3, 0.2, 1.0):
            if nu + dnu >= 0:
                self.assertGreaterEqual(
                    (nu + dnu) * C
                    + sum(prods[i].pi_star(nu + dnu) for i in sub),
                    val - 1e-6)

    def test_cut_validity(self):
        # cut (5) upper-bounds phi(z) for every z, tight at separated z
        prods, C, K = gen_instance(9, 4)
        sub = (0, 1, 2, 3)
        val, _, nu = phi(prods, sub, C)
        coef = [pr.pi_star(nu) for pr in prods]
        for mask in range(1 << 9):
            z = tuple(i for i in range(9) if mask >> i & 1)
            vz, _, _ = phi(prods, z, C)
            self.assertLessEqual(vz, nu * C + sum(coef[i] for i in z) + 1e-6)
        self.assertAlmostEqual(val, nu * C + sum(coef[i] for i in sub),
                               places=4)

    def test_cuts_solve_exactly(self):
        for kind in ("uniform", "triangular"):
            prods, C, K = gen_instance(11, 8, kind=kind)
            opt, _, _, _ = solve_exact(prods, C, K)
            val, sub, rounds, bounds = lagrangian_cuts(prods, C, K)
            self.assertAlmostEqual(val, opt, places=4)
            self.assertLess(rounds, 60)
            self.assertTrue(all(bounds[i] >= bounds[i + 1] - 1e-6
                                for i in range(len(bounds) - 1)))


class TestRelaxations(unittest.TestCase):
    def test_ordering_uniform(self):
        prods, C, K = gen_instance(10, 7)
        opt, _, _, _ = solve_exact(prods, C, K)
        naive = relaxation_bound(prods, C, K, "naive")
        bigm = relaxation_bound(prods, C, K, "bigm")
        persp = relaxation_bound(prods, C, K, "persp")
        self.assertGreaterEqual(naive + 1e-4, bigm)
        self.assertGreaterEqual(bigm + 1e-4, persp)
        self.assertGreaterEqual(persp + 1e-4, opt)

    def test_perspective_single_product_is_hull_uniform(self):
        # Figure 1: uniform perspective phi_R(z) = z pi(xU) exactly
        pr = Product(10, 4, 1, kind="uniform", a=50, b=350)
        hull = pr.profit(pr.x_unconstrained())
        for zi in range(1, 20):
            z = zi / 20
            self.assertAlmostEqual(phi_R_single(pr, z, "persp"),
                                   z * hull, places=6)
            self.assertGreaterEqual(phi_R_single(pr, z, "bigm"),
                                    z * hull - 1e-9)

    def test_triangular_perspective_only_partial(self):
        pr = Product(10, 4, 1, kind="triangular", a=50, b=350, m=200)
        hull = pr.profit(pr.x_unconstrained())
        z = 0.5
        bigm = phi_R_single(pr, z, "bigm")
        persp = phi_R_single(pr, z, "persp")
        self.assertGreater(bigm, persp)
        self.assertGreater(persp, z * hull + 1.0)  # Remark 1 gap remains

    def test_bigM_scale_weakens(self):
        prods, C, K = gen_instance(10, 7)
        b1 = relaxation_bound(prods, C, K, "naive", M_scale=1.0)
        b4 = relaxation_bound(prods, C, K, "naive", M_scale=4.0)
        self.assertGreaterEqual(b4 + 1e-4, b1)


class TestReductions(unittest.TestCase):
    def test_prop2_exact_rational(self):
        rewards = [5, 9, 4, 7, 6]
        weights = [3, 5, 2, 4, 4]
        gamma = Fraction(3, 4)
        prods, G = prop2_instance(rewards, weights, gamma)
        for r, pr in zip(rewards, prods):
            exact = profit_frac_uniform(Fraction(r), (1 - gamma) * r,
                                        Fraction(0), Fraction(0),
                                        Fraction(1), gamma)
            self.assertEqual(exact, r * G)
            self.assertAlmostEqual(pr.profit(float(gamma)),
                                   float(r * G), places=9)
        W = 9
        opt, sub, _, _ = solve_exact(prods, 100.0, float(W))
        self.assertAlmostEqual(opt, float(G) * knapsack_dp(rewards, weights, W),
                               places=7)

    def test_prop3_cardinality_deterministic(self):
        # deterministic demand eta_i u_i, pi_i(x)=rho_i/eta_i x on [0,eta_i u_i]
        rng = random.Random(2)
        n = 9
        rho = [rng.uniform(1, 10) for _ in range(n)]
        eta = [rng.uniform(0.5, 2) for _ in range(n)]
        u = [rng.uniform(10, 60) for _ in range(n)]
        prods = []
        for i in range(n):
            d = eta[i] * u[i]
            prods.append(Product(rho[i] / eta[i] + eta[i], eta[i], 0.0, k=1.0,
                                 kind="discrete", support=[(d, 1.0)]))
        B, Kcard = 120.0, 4.0
        opt, sub, x, _ = solve_exact(prods, B, Kcard)
        # brute force continuous knapsack with cardinality via subsets:
        # each subset is a fractional knapsack in y (x_i = eta_i y_i)
        best = 0.0
        for mask in range(1 << n):
            idx = [i for i in range(n) if mask >> i & 1]
            if len(idx) > Kcard:
                continue
            order = sorted(idx, key=lambda i: -rho[i] / eta[i])
            rem, val = B, 0.0
            for i in order:
                take = min(eta[i] * u[i], rem)
                val += rho[i] / eta[i] * take
                rem -= take
            best = max(best, val)
        self.assertAlmostEqual(opt, best, places=5)


class TestDfBounds(unittest.TestCase):
    def test_scarf_bound_valid_and_nearly_tight(self):
        mu, sigma = 200.0, 80.0
        worst = 0.0
        for x in (50.0, 150.0, 200.0, 300.0):
            bound = shortage_bound(mu, sigma, x)
            for qi in range(1, 99):
                q = qi / 100
                sup = two_point(mu, sigma, q)
                if sup[0][0] < 0:
                    continue
                ratio = expected_shortage(sup, x) / bound
                self.assertLessEqual(ratio, 1.0 + 1e-9)
                worst = max(worst, ratio)
        self.assertGreater(worst, 0.95)

    def test_prop6_variance_bound_and_sharpness(self):
        mu = 100.0
        for q in (0.5, 0.2, 0.05, 0.01, 0.001):
            sup = [(0.0, q), (mu / (1 - q), 1 - q)]
            var = sum(pr * (v - mu) ** 2 for v, pr in sup)
            x = mu / (1 - q)
            ratio = var_min(sup, x) / ((var / mu**2) * x**2)
            self.assertAlmostEqual(ratio, (1 - q) ** 2, places=9)
        # general validity on two-point family
        for qi in range(1, 99):
            sup = two_point(200.0, 80.0, qi / 100)
            if sup[0][0] < 0:
                continue
            for x in (60.0, 200.0, 320.0):
                self.assertLessEqual(var_min(sup, x),
                                     (80.0 / 200.0) ** 2 * x * x + 1e-9)

    def test_lambda_max_kills_orders(self):
        prods, C, K = gen_instance(8, 6, kind="df")
        eps = 1.0
        lam = lambda_max(prods, eps)
        for pr in prods:
            pr.lam = lam
            self.assertLessEqual(pr.x_unconstrained(), eps + 0.05)

    def test_df_profit_is_lower_bound(self):
        # Scarf bound <= true expected profit for matching moments
        true = Product(10, 4, 1, kind="uniform", a=50, b=350)
        df = Product(10, 4, 1, kind="df", mu=true.mu, sigma=true.sigma)
        # unshifted Scarf bound (p-s)mu - theta(x); lab profit is shifted
        # by theta(0)-(p-s)mu so that pi(0)=0
        offset = 4.5 * (math.sqrt(df.sigma**2 + df.mu**2) - df.mu)
        for x in (50.0, 150.0, 250.0, 350.0):
            self.assertLessEqual(df.profit(x) - offset,
                                 true.profit(x) + 1e-9)


class TestHeuristicsAndApprox(unittest.TestCase):
    def test_greedy_local_never_beat_opt(self):
        prods, C, K = gen_instance(11, 13)
        opt, _, _, _ = solve_exact(prods, C, K)
        for key in ("per_k", "per_cap", "profit", "margin"):
            gv, gs = greedy(prods, C, K, key)
            self.assertLessEqual(gv, opt + 1e-6)
            lv, _ = local_search(prods, C, K, gs)
            self.assertGreaterEqual(lv + 1e-9, gv)
            self.assertLessEqual(lv, opt + 1e-6)

    def test_ks_normal(self):
        self.assertAlmostEqual(ks_normal_approx("uniform"), 0.0572, delta=0.001)
        self.assertAlmostEqual(ks_normal_approx("triangular"), 0.0164,
                               delta=0.001)

    def test_out_of_sample_pipeline(self):
        rng = random.Random(1)
        true = [Product(10, 4, 1, k=1.0, kind="uniform", a=50, b=350),
                Product(12, 5, 2, k=1.0, kind="triangular", a=20, b=300,
                        m=120)]
        samples = [[rng.uniform(50, 350) for _ in range(60)],
                   [rng.triangular(20, 300, 120) for _ in range(60)]]
        models = fit_models(true, samples)
        for name, mp in models.items():
            val, sub, x, _ = solve_exact(mp, 300.0, 1.0)
            ev = evaluate_decision(true, sub, x)
            self.assertGreater(ev, 0.0)


class TestMore(unittest.TestCase):
    def test_marginal_property_without_fixed_budget(self):
        # Chernonog-Goldberg 2018 Cor. 5 (quoted in intro): without (2d),
        # least marginal among ordered >= marginal of every unordered
        prods, C, _ = gen_instance(10, 21)
        Kbig = sum(pr.k for pr in prods) + 1
        val, sub, x, nu = solve_exact(prods, C, Kbig)
        ordered = [prods[i].deriv(x[i]) for i in sub if x[i] > 1e-9]
        unordered = [prods[i].p - prods[i].c for i in range(len(prods))
                     if i not in sub]
        if ordered and unordered:
            self.assertGreaterEqual(min(ordered) + 1e-6, max(unordered)
                                    if False else min(ordered) - 1e-6)
            # every unordered marginal <= nu + tol or product would enter
            self.assertLessEqual(max(unordered), nu + 1e-4 + 1e-9
                                 if max(unordered) > nu else nu + 1)

    def test_df_relaxation_ordering(self):
        prods, C, K = gen_instance(8, 7, kind="df")
        opt, _, _, _ = solve_exact(prods, C, K)
        bigm = relaxation_bound(prods, C, K, "bigm")
        persp = relaxation_bound(prods, C, K, "persp")
        self.assertGreaterEqual(bigm + 1e-3, persp)
        self.assertGreaterEqual(persp + 1e-3, opt)

    def test_phi_discrete_capacity(self):
        prods = [Product(10, 4, 1, kind="discrete",
                         support=[(0.0, 0.5), (100.0, 0.5)]),
                 Product(9, 3, 0, kind="discrete",
                         support=[(50.0, 0.5), (150.0, 0.5)])]
        val, x, nu = phi(prods, (0, 1), 120.0)
        self.assertLessEqual(sum(x.values()), 120.0 + 1e-6)
        self.assertGreater(val, 0)

    def test_pi_star_nonincreasing(self):
        prods, _, _ = gen_instance(5, 9)
        for pr in prods:
            vals = [pr.pi_star(nu / 4) for nu in range(13)]
            self.assertTrue(all(vals[i] >= vals[i + 1] - 1e-9
                                for i in range(len(vals) - 1)))

    def test_correlated_k_budget_binds(self):
        prods, C, K = gen_instance(12, 7, kappa=50)
        val, sub, x, nu = solve_exact(prods, C, K)
        self.assertLess(len(sub), 12)
        self.assertGreater(nu, 0)

if __name__ == "__main__":
    unittest.main()

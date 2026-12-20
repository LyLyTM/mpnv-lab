"""Benchmark: 15 tables for mpnv-lab (arXiv:2612.28446 simulation).

Run: python3 benchmarks/bench_mpnv.py
Instances follow the paper's Section 6.1 generation (a~U[0,100],
b-a~U[100,500], c~U[0,10], p=c(1.1+U[0,1.4]), s~U[-0.9,0.9]c,
C=r3 sum xU, k_i=pi_i(xU)+eps, K=kappa/101 sum k) at n=8..16 where the
subset-enumeration oracle is exact.
"""
import math
import random
import statistics as st
import time
from fractions import Fraction

from mpnv_lab.core import (
    Product, gen_instance, phi, solve_exact, relaxation_bound,
    lagrangian_cuts, greedy, local_search, prop2_instance, knapsack_dp,
    profit_frac_uniform, shortage_bound, two_point, expected_shortage,
    var_min, lambda_max, ks_normal_approx, phi_R_single, fit_models,
    evaluate_decision,
)


def gap(bound, opt):
    return 100.0 * (bound - opt) / opt if opt > 0 else float("nan")


def t1_relaxation_gaps():
    print("== T1 relaxation gaps % (n=12, kappa=50, cap_frac=0.27) ==")
    for kind, seeds in (("uniform", range(1, 7)), ("triangular", range(1, 7)),
                        ("df", range(1, 4))):
        nn = 10 if kind == "df" else 12
        rows = {f: [] for f in ("naive", "bigm", "persp")}
        rounds = []
        for seed in seeds:
            prods, C, K = gen_instance(nn, seed, kind=kind)
            opt, _, _, _ = solve_exact(prods, C, K)
            for f in rows:
                rows[f].append(gap(relaxation_bound(prods, C, K, f), opt))
            rounds.append(lagrangian_cuts(prods, C, K)[2])
        print(kind, {f: (round(st.mean(v), 2), round(max(v), 2))
                      for f, v in rows.items()},
              "cut rounds mean/max", round(st.mean(rounds), 1), max(rounds))


def t2_kappa_sweep():
    print("== T2 kappa sweep (uniform n=12, seeds 1..5): gaps %, cuts, greedy ==")
    for kappa in (10, 25, 50, 75, 90):
        g = {f: [] for f in ("bigm", "persp")}
        rounds, gr, sel = [], [], []
        for seed in range(1, 6):
            prods, C, K = gen_instance(12, seed, kappa=kappa)
            opt, sub, _, _ = solve_exact(prods, C, K)
            for f in g:
                g[f].append(gap(relaxation_bound(prods, C, K, f), opt))
            rounds.append(lagrangian_cuts(prods, C, K)[2])
            gr.append(100 * greedy(prods, C, K, "per_k")[0] / opt)
            sel.append(len(sub))
        print("kappa", kappa, "bigm", round(st.mean(g["bigm"]), 2),
              "persp", round(st.mean(g["persp"]), 2),
              "rounds", round(st.mean(rounds), 1),
              "greedy%", round(st.mean(gr), 2), "sel", round(st.mean(sel), 1))


def t3_capacity_sweep():
    print("== T3 capacity fraction sweep (uniform n=12, seeds 1..5) ==")
    for cf in (0.1, 0.2, 0.27, 0.4, 0.7, 1.5):
        nus, persp, rounds, fill = [], [], [], []
        for seed in range(1, 6):
            prods, C, K = gen_instance(12, seed, cap_frac=cf)
            opt, sub, x, nu = solve_exact(prods, C, K)
            nus.append(nu)
            persp.append(gap(relaxation_bound(prods, C, K, "persp"), opt))
            rounds.append(lagrangian_cuts(prods, C, K)[2])
            fill.append(sum(x.values()) / C)
        print("cap_frac", cf, "nu", round(st.mean(nus), 3),
              "persp gap%", round(st.mean(persp), 2),
              "rounds", round(st.mean(rounds), 1),
              "fill", round(st.mean(fill), 3))


def t4_figure1():
    print("== T4 Figure 1 product [50,350] p=10 c=4 s=1: excess over hull ==")
    for name, pr in (("uniform", Product(10, 4, 1, kind="uniform", a=50, b=350)),
                     ("triangular", Product(10, 4, 1, kind="triangular",
                                            a=50, b=350, m=200))):
        xu = pr.x_unconstrained()
        hull = pr.profit(xu)
        for form in ("naive", "bigm", "persp"):
            exc = []
            for zi in range(21):
                z = zi / 20
                if form == "naive":
                    from mpnv_lab.core import _g_uniform
                    v = _g_uniform(pr, 0.0, z, "naive", M=xu)
                else:
                    v = phi_R_single(pr, z, form)
                exc.append((v - pr.profit(pr.a) * z)
                           - (hull - pr.profit(pr.a)) * z)
            print(name, form, "xU", round(xu, 1),
                  "max excess", round(max(exc), 2),
                  "scaled", round(max(exc) / (hull - pr.profit(pr.a)), 4),
                  "area", round(sum(exc) / 20, 2))


def t5_bigM_scale():
    print("== T5 naive big-M: budget vanishes in relaxation (seeds 1..5) ==")
    for seed in range(1, 6):
        prods, C, K = gen_instance(12, seed)
        opt, _, _, _ = solve_exact(prods, C, K)
        vall, xall, _ = phi(prods, tuple(range(12)), C)
        zneed = sum(prods[i].k * xall.get(i, 0.0)
                    / prods[i].x_unconstrained() for i in range(12))
        bounds = [relaxation_bound(prods, C, K, "naive", M_scale=s)
                  for s in (1.0, 4.0)]
        print("seed", seed, "opt", round(opt), "phi(all)", round(vall),
              "naive M=xU/4xU", [round(v) for v in bounds],
              "sum k z_need/K", round(zneed / K, 3))


def t6_cuts_scaling():
    print("== T6 Lagrangian cuts: rounds vs n (uniform, seeds 1..4) ==")
    for n in (8, 10, 12, 14, 16):
        rounds, tms = [], []
        for seed in range(1, 5):
            prods, C, K = gen_instance(n, seed)
            t0 = time.time()
            val, sub, r, bounds = lagrangian_cuts(prods, C, K)
            rounds.append(r)
            tms.append(1000 * (time.time() - t0))
        print("n", n, "rounds mean/max", round(st.mean(rounds), 1), max(rounds),
              "ms", round(st.mean(tms), 1), "2^n", 2 ** n)


def t7_heuristics():
    print("== T7 heuristics % of optimum (uniform n=12, seeds 1..10) ==")
    keys = ("per_k", "per_cap", "profit", "margin")
    res = {k: [] for k in keys}
    loc, loc_best = [], []
    for seed in range(1, 11):
        prods, C, K = gen_instance(12, seed)
        opt, _, _, _ = solve_exact(prods, C, K)
        starts = []
        for k in keys:
            gv, gs = greedy(prods, C, K, k)
            res[k].append(100 * gv / opt)
            starts.append(gs)
        loc.append(100 * local_search(prods, C, K, starts[0])[0] / opt)
        loc_best.append(100 * max(local_search(prods, C, K, s)[0]
                                  for s in starts) / opt)
    for k in keys:
        print(k, "mean", round(st.mean(res[k]), 2), "min", round(min(res[k]), 2))
    print("local(per_k)", round(st.mean(loc), 2), round(min(loc), 2),
          "local(best of 4)", round(st.mean(loc_best), 2),
          round(min(loc_best), 2))


def t8_prop2():
    print("== T8 Proposition 2 knapsack reduction (exact rationals) ==")
    rng = random.Random(0)
    for gamma in (Fraction(1, 2), Fraction(3, 4), Fraction(9, 10)):
        ok = 0
        ratios = []
        for trial in range(8):
            rewards = [rng.randint(1, 30) for _ in range(12)]
            weights = [rng.randint(1, 15) for _ in range(12)]
            W = sum(weights) // 2
            prods, G = prop2_instance(rewards, weights, gamma)
            opt, _, _, _ = solve_exact(prods, 100.0, float(W))
            exact = float(G) * knapsack_dp(rewards, weights, W)
            ok += abs(opt - exact) < 1e-6
            ratios.append(opt / exact if exact else 1.0)
        print("gamma", str(gamma), "G", str(gamma * gamma - gamma**2 / 2),
              "match", ok, "/8")


def t9_prop3():
    print("== T9 Proposition 3 cardinality deterministic equivalence ==")
    rng = random.Random(2)
    for n, B, Kc in ((9, 120.0, 4), (11, 200.0, 5), (11, 80.0, 3)):
        rho = [rng.uniform(1, 10) for _ in range(n)]
        eta = [rng.uniform(0.5, 2) for _ in range(n)]
        u = [rng.uniform(10, 60) for _ in range(n)]
        prods = [Product(rho[i] / eta[i] + eta[i], eta[i], 0.0, k=1.0,
                         kind="discrete", support=[(eta[i] * u[i], 1.0)])
                 for i in range(n)]
        opt, _, _, _ = solve_exact(prods, B, float(Kc))
        best = 0.0
        for mask in range(1 << n):
            idx = [i for i in range(n) if mask >> i & 1]
            if len(idx) > Kc:
                continue
            rem, val = B, 0.0
            for i in sorted(idx, key=lambda i: -rho[i] / eta[i]):
                take = min(eta[i] * u[i], rem)
                val += rho[i] / eta[i] * take
                rem -= take
            best = max(best, val)
        print("n", n, "B", B, "K", Kc, "opt", round(opt, 4),
              "knapsack", round(best, 4), "diff", abs(opt - best))


def t10_marginal_property():
    print("== T10 marginal-profit property: with vs without fixed budget ==")
    for label, kappa in (("no budget (K=inf)", None), ("kappa=50", 50)):
        viol, mag = 0, []
        for seed in range(1, 21):
            prods, C, K = gen_instance(12, seed, kappa=kappa or 50)
            if kappa is None:
                K = sum(pr.k for pr in prods) + 1
            val, sub, x, nu = solve_exact(prods, C, K)
            ordered = [prods[i].deriv(x[i]) for i in sub
                       if 1e-9 < x[i] < prods[i].x_unconstrained() - 1e-6]
            unordered = [prods[i].p - prods[i].c
                         for i in range(len(prods)) if i not in sub]
            if ordered and unordered and max(unordered) > min(ordered) + 1e-6:
                viol += 1
                mag.append(max(unordered) - min(ordered))
        print(label, "violations", viol, "/20",
              "mean excess", round(st.mean(mag), 3) if mag else 0.0)


def t11_scarf():
    print("== T11 Proposition 5 shortage bound tightness ==")
    for mu, sigma in ((200.0, 80.0), (200.0, 33.0), (100.0, 50.0)):
        for x in (0.5 * mu, mu, 1.5 * mu):
            bound = shortage_bound(mu, sigma, x)
            worst = 0.0
            for qi in range(1, 200):
                sup = two_point(mu, sigma, qi / 200)
                if sup[0][0] < 0:
                    continue
                worst = max(worst, expected_shortage(sup, x) / bound)
            # true uniform/triangular with same moments
            a = mu - math.sqrt(3) * sigma
            uni = Product(10, 4, 1, kind="uniform", a=max(a, 0.0),
                          b=mu + math.sqrt(3) * sigma)
            # shortage for uniform closed form
            aa, bb = uni.a, uni.b
            if x < aa:
                sh = mu - x
            elif x > bb:
                sh = 0.0
            else:
                sh = (bb - x) ** 2 / (2 * (bb - aa))
            print("mu", mu, "sigma", sigma, "x", x,
                  "worst two-point ratio", round(worst, 4),
                  "uniform ratio", round(sh / bound, 4))


def t12_prop6():
    print("== T12 Proposition 6 variance bound ==")
    mu = 100.0
    for q in (0.5, 0.2, 0.1, 0.05, 0.01, 0.001):
        sup = [(0.0, q), (mu / (1 - q), 1 - q)]
        var = sum(pr * (v - mu) ** 2 for v, pr in sup)
        x = mu / (1 - q)
        print("sharpness q", q, "ratio",
              round(var_min(sup, x) / ((var / mu**2) * x**2), 6),
              "(1-q)^2", round((1 - q) ** 2, 6))
    worst = 0.0
    for qi in range(1, 200):
        sup = two_point(200.0, 80.0, qi / 200)
        if sup[0][0] < 0:
            continue
        for xi in range(0, 41):
            x = xi * 10.0
            if x > 0:
                worst = max(worst, var_min(sup, x) / (0.16 * x * x))
    print("worst ratio two-point grid (mu=200,sigma=80)", round(worst, 4))


def t13_lambda():
    print("== T13 df variance penalty lambda sweep (n=10, seed 7) ==")
    base, C, K = gen_instance(10, 7, kind="df")
    # true law: two-point matching mu/sigma with q=0.3 (low atom >=0?)
    true = []
    for pr in base:
        sup = two_point(pr.mu, pr.sigma, 0.3)
        true.append(Product(pr.p, pr.c, pr.s, k=pr.k, kind="discrete",
                            support=sup))
    eps = C / len(base)
    print("lambda_max(eps=C/n)", lambda_max(base, eps))
    for lam in (0.0, 1e-5, 1e-4, 1e-3, 1e-2):
        prods, C2, K2 = gen_instance(10, 7, kind="df", lam=lam)
        val, sub, x, nu = solve_exact(prods, C, K)
        ev = evaluate_decision(true, sub, x)
        var_bound = sum((true[i].p - true[i].s) ** 2
                        * (true[i].sigma / true[i].mu) ** 2 * x.get(i, 0) ** 2
                        for i in sub)
        print("lam", lam, "model val", round(val, 1), "true E profit",
              round(ev, 1), "sum x", round(sum(x.values()), 1),
              "var bound", round(var_bound, 1), "sel", len(sub))


def t14_out_of_sample():
    print("== T14 out-of-sample: fitted models vs true discrete demand ==")
    rng = random.Random(42)
    n = 9
    true = []
    for i in range(n):
        # true demand: two-point / three-point mixtures (not uniform/tri)
        lo = rng.uniform(0, 80)
        hi = lo + rng.uniform(150, 450)
        q = rng.uniform(0.25, 0.6)
        c = rng.uniform(0.5, 10)
        p = c * (1.1 + rng.uniform(0, 1.4))
        s = rng.uniform(-0.9, 0.9) * c
        true.append(Product(p, c, s, kind="discrete",
                            support=[(lo, q), (hi, 1 - q)]))
    xU = [pr.x_unconstrained() for pr in true]
    C = 0.27 * sum(xU)
    for pr, xu in zip(true, xU):
        pr.k = pr.profit(xu) + 1e-9
    K = 0.5 * sum(pr.k for pr in true)
    opt_true, _, _, _ = solve_exact(true, C, K)
    for T in (10, 30, 100, 300):
        res = {}
        for rep in range(4):
            r2 = random.Random(1000 + rep)
            samples = []
            for pr in true:
                obs = []
                for _ in range(T):
                    u = r2.random()
                    acc = 0.0
                    for v, q in pr.support:
                        acc += q
                        if u <= acc:
                            obs.append(v + r2.uniform(-5, 5))
                            break
                samples.append(obs)
            models = fit_models(true, samples)
            for name, mp in models.items():
                val, sub, x, _ = solve_exact(mp, C, K)
                res.setdefault(name, []).append(
                    100 * evaluate_decision(true, sub, x) / opt_true)
        print("T", T, {k: round(st.mean(v), 2) for k, v in res.items()},
              "true opt", round(opt_true, 1))


def t15_normal_approx():
    print("== T15 normal approximation KS + profit loss ==")
    print("KS uniform", round(ks_normal_approx("uniform"), 4),
          "triangular", round(ks_normal_approx("triangular"), 4),
          "ratio", round(ks_normal_approx("uniform")
                         / ks_normal_approx("triangular"), 2))
    # true demand ~ N(mu,sigma) discretised by Gauss-Hermite-ish grid
    mu, sigma = 200.0, 60.0
    sup = []
    for i in range(-40, 41):
        t = i / 10.0
        w = math.exp(-t * t / 2)
        sup.append((mu + sigma * t, w))
    tot = sum(w for _, w in sup)
    sup = [(v, w / tot) for v, w in sup if v > 0]
    tot = sum(w for _, w in sup)
    sup = [(v, w / tot) for v, w in sup]
    true = Product(10, 4, 1, kind="discrete", support=sup)
    xu = true.x_unconstrained()
    print("true xU", round(xu, 2), "profit", round(true.profit(xu), 2))
    for name, pr in (("uniform", Product(10, 4, 1, kind="uniform",
                                         a=mu - math.sqrt(3) * sigma,
                                         b=mu + math.sqrt(3) * sigma)),
                     ("triangular", Product(10, 4, 1, kind="triangular",
                                            a=mu - math.sqrt(6) * sigma,
                                            b=mu + math.sqrt(6) * sigma,
                                            m=mu))):
        x = pr.x_unconstrained()
        print(name, "xU", round(x, 2), "true profit at x",
              round(true.profit(x), 2),
              "loss%", round(100 * (true.profit(xu) - true.profit(x))
                             / true.profit(xu), 4))


if __name__ == "__main__":
    t0 = time.time()
    for fn in (t1_relaxation_gaps, t2_kappa_sweep, t3_capacity_sweep,
               t4_figure1, t5_bigM_scale, t6_cuts_scaling, t7_heuristics,
               t8_prop2, t9_prop3, t10_marginal_property, t11_scarf,
               t12_prop6, t13_lambda, t14_out_of_sample, t15_normal_approx):
        fn()
    print("total seconds", round(time.time() - t0, 1))

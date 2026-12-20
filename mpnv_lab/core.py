"""Exact small-scale simulation of the multiproduct newsvendor problem
with a fixed-cost budget constraint (Chernonog & Goldberg, arXiv:2612.28446).

Model (2) of the paper: choose binary product selection z and order
quantities x >= 0 maximising sum_i pi_i(x_i) subject to sum x_i <= C
(shared capacity) and sum k_i z_i <= K (fixed-cost budget), x_i <= M_i z_i.

Everything here is computed exactly or to machine precision at small n:
subset enumeration over z (2^n) with an exact water-filling evaluation
phi(z) of the separable concave capacity problem, Lagrangian cuts (5)
separated at integer z, continuous relaxations of the naive big-M (2),
split big-M (8)/(13) and perspective (10)/(16) formulations solved
through their two-multiplier Lagrangian duals, the knapsack reductions
of Propositions 2-3 in exact rational arithmetic, the distribution-free
Scarf/Gallego-Moon bound (Proposition 5), the variance bound of
Proposition 6, and out-of-sample evaluation of the fitted models.

Standard library only.
"""
from __future__ import annotations

import math
import bisect
import random
from fractions import Fraction
from itertools import combinations


# ---------------------------------------------------------------- products
class Product:
    """One product. kind in {'uniform','triangular','df','discrete'}.

    uniform/triangular: demand on [a,b], triangular mode m.
    df: only mean mu and sd sigma known (distribution-free model (15)).
    discrete: support = [(value, prob), ...] exact demand law.
    p price, c unit cost, s salvage (p>c>s), k fixed-cost coefficient.
    lam: variance-penalty weight for the df model.
    """

    def __init__(self, p, c, s, k=1.0, kind="uniform", a=0.0, b=100.0,
                 m=None, mu=None, sigma=None, support=None, lam=0.0):
        self.p, self.c, self.s, self.k = float(p), float(c), float(s), float(k)
        self.kind = kind
        self.a, self.b = float(a), float(b)
        self.m = float(m) if m is not None else 0.5 * (self.a + self.b)
        self.mu = mu
        self.sigma = sigma
        self.support = support
        self.lam = float(lam)
        if kind == "uniform":
            self.mu = 0.5 * (self.a + self.b)
            self.sigma = (self.b - self.a) / math.sqrt(12.0)
        elif kind == "triangular":
            self.mu = (self.a + self.b + self.m) / 3.0
            var = (self.a**2 + self.b**2 + self.m**2
                   - self.a * self.b - self.a * self.m - self.b * self.m) / 18.0
            self.sigma = math.sqrt(max(var, 0.0))
        elif kind == "discrete":
            support = sorted(support)
            self.support = support
            self._sv = [v for v, _ in support]
            self._sp = []
            self._spv = []
            acc = accv = 0.0
            for v, q in support:
                acc += q
                accv += q * v
                self._sp.append(acc)
                self._spv.append(accv)
            self.mu = sum(v * q for v, q in support)
            self.sigma = math.sqrt(sum(q * (v - self.mu) ** 2 for v, q in support))
            self.a = min(v for v, _ in support)
            self.b = max(v for v, _ in support)

    # ---- CDF / profit -------------------------------------------------
    def cdf(self, x):
        if self.kind == "uniform":
            if x <= self.a:
                return 0.0
            if x >= self.b:
                return 1.0
            return (x - self.a) / (self.b - self.a)
        if self.kind == "triangular":
            a, b, m = self.a, self.b, self.m
            if x <= a:
                return 0.0
            if x >= b:
                return 1.0
            if x <= m:
                return (x - a) ** 2 / ((b - a) * (m - a))
            return 1.0 - (b - x) ** 2 / ((b - a) * (b - m))
        if self.kind == "discrete":
            i = bisect.bisect_right(self._sv, x)
            return self._sp[i - 1] if i else 0.0
        raise ValueError("df product has no CDF")

    def profit(self, x):
        """Expected profit pi_i(x), eq. (1)/(7)/(11); df: lower bound
        (p-s)mu - theta(x) - lam * variance-penalty term of (15)."""
        if x <= 0:
            return 0.0
        p, c, s = self.p, self.c, self.s
        if self.kind == "uniform":
            if x <= self.a:
                return (p - c) * x
            xx = min(x, self.b)
            return (p - c) * xx + (s - p) * (xx - self.a) ** 2 / (2 * (self.b - self.a))
        if self.kind == "triangular":
            a, b, m = self.a, self.b, self.m
            if x <= a:
                return (p - c) * x
            xx = min(x, b)
            if xx <= m:
                integ = (xx - a) ** 3 / (3 * (b - a) * (m - a))
            else:
                integ = ((m - a) ** 2 / (3 * (b - a))
                          + (xx - m) - ((b - m) ** 3 - (b - xx) ** 3)
                          / (3 * (b - a) * (b - m)))
            return (p - c) * xx + (s - p) * integ
        if self.kind == "discrete":
            i = bisect.bisect_right(self._sv, x)
            ple = self._sp[i - 1] if i else 0.0
            evle = self._spv[i - 1] if i else 0.0
            # E[p min(x,D) + s (x-D)+] - c x
            return (p * (evle + x * (1 - ple)) + s * (x * ple - evle)
                    - c * x)
        if self.kind == "df":
            # shifted so pi(0)=0 (paper's theta_i(0)-theta_i offset, Sec. 6.1)
            def theta(t):
                return ((c - s) * t + (p - s) / 2.0
                        * (math.sqrt(self.sigma**2 + (t - self.mu) ** 2)
                           - t + self.mu))
            pen = self.lam * (p - s) ** 2 * (self.sigma / self.mu) ** 2 * x * x
            return theta(0.0) - theta(x) - pen
        raise ValueError(self.kind)

    def deriv(self, x):
        """Right derivative pi_i'(x) (decreasing; constant p-c on [0,a])."""
        p, c, s = self.p, self.c, self.s
        if self.kind in ("uniform", "triangular"):
            if x < self.a:
                return p - c
            return (p - c) + (s - p) * self.cdf(x)
        if self.kind == "discrete":
            i = bisect.bisect_right(self._sv, x)
            ple = self._sp[i - 1] if i else 0.0
            return (1 - ple) * (p - c) + ple * (s - c)
        if self.kind == "df":
            r = math.sqrt(self.sigma**2 + (x - self.mu) ** 2)
            dtheta = (c - s) + (p - s) / 2.0 * ((x - self.mu) / r - 1.0)
            dpen = 2 * self.lam * (p - s) ** 2 * (self.sigma / self.mu) ** 2 * x
            return -dtheta - dpen
        raise ValueError(self.kind)

    def x_unconstrained(self):
        """x_i^U of Proposition 1 (largest unconstrained maximiser)."""
        if getattr(self, "_xu", None) is not None and self._xu[0] == self.lam:
            return self._xu[1]
        val = self._x_unconstrained()
        self._xu = (self.lam, val)
        return val

    def _x_unconstrained(self):
        lo, hi = 0.0, max(self.b, self.mu + 6 * (self.sigma or 1.0), 1.0)
        if self.kind == "uniform":
            q = (self.p - self.c) / (self.p - self.s)
            return self.a + (self.b - self.a) * q
        if self.kind == "triangular":
            q = (self.p - self.c) / (self.p - self.s)
            a, b, m = self.a, self.b, self.m
            fm = (m - a) / (b - a)
            if q <= fm:
                return a + math.sqrt(q * (b - a) * (m - a))
            return b - math.sqrt((1 - q) * (b - a) * (b - m))
        # bisection on derivative (discrete: largest atom with deriv>=0 left)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if self.deriv(mid) > 0:
                lo = mid
            else:
                hi = mid
        return lo

    def x_at_price(self, nu):
        """(x_lo, x_hi): smallest/largest argmax of pi_i(x) - nu x, x>=0.
        The interval is nontrivial exactly on flat marginal segments
        (the guaranteed segment [0,a] at nu=p-c, discrete atoms)."""
        p, c, s = self.p, self.c, self.s
        if nu >= p - c and self.kind in ("uniform", "triangular"):
            if nu == p - c:
                return 0.0, self.a
            return 0.0, 0.0
        if self.kind == "uniform":
            x = self.a + (self.b - self.a) * (p - c - nu) / (p - s)
            return x, x
        if self.kind == "triangular":
            q = (p - c - nu) / (p - s)
            a, b, m = self.a, self.b, self.m
            fm = (m - a) / (b - a)
            if q <= fm:
                x = a + math.sqrt(max(q, 0.0) * (b - a) * (m - a))
            else:
                x = b - math.sqrt(max(1 - q, 0.0) * (b - a) * (b - m))
            return x, x
        if self.kind == "discrete":
            # deriv(x) = (1-F(x))(p-c) + F(x)(s-c); argmax at quantile
            q = (p - c - nu) / (p - s)
            if q <= 0:
                return (0.0, self.a) if nu == p - c else (0.0, 0.0)
            if q >= 1:
                return self.b, self.b
            i = bisect.bisect_left(self._sp, q - 1e-15)
            if i >= len(self._sv):
                return self.b, self.b
            return self._sv[i], self._sv[i]
        if self.kind == "df":
            # deriv(x)=nu: (x-mu)/sqrt(sigma^2+(x-mu)^2) = t (+ lam Newton)
            t = 1.0 - 2.0 * (self.c - self.s + nu) / (self.p - self.s)
            if t <= -1.0:
                x = 0.0
            elif t >= 1.0:
                x = self.mu + 50 * self.sigma
            else:
                x = self.mu + self.sigma * t / math.sqrt(1 - t * t)
            x = max(x, 0.0)
            if self.lam > 0:
                for _ in range(7):
                    d = self.deriv(x) - nu
                    h = max(1e-6, 1e-6 * x)
                    dd = (self.deriv(x + h) - self.deriv(x - h)) / (2 * h)
                    if dd == 0:
                        break
                    step = d / dd
                    x = max(0.0, x - step)
                    if abs(step) < 1e-12:
                        break
            if self.deriv(0.0) <= nu:
                return 0.0, 0.0
            return x, x
        # generic bisection on derivative
        lo, hi = 0.0, max(self.b, self.mu + 8 * (self.sigma or 1.0), 1.0)
        if self.deriv(0.0) <= nu:
            # flat at 0 possibly
            if self.deriv(0.0) == nu:
                lo2, hi2 = 0.0, hi
                for _ in range(70):
                    mid = 0.5 * (lo2 + hi2)
                    if self.deriv(mid) >= nu:
                        lo2 = mid
                    else:
                        hi2 = mid
                return 0.0, lo2
            return 0.0, 0.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if self.deriv(mid) > nu:
                lo = mid
            else:
                hi = mid
        x = 0.5 * (lo + hi)
        return x, x

    def pi_star(self, nu):
        """pi_i^*(nu) = max_x pi_i(x) - nu x, eq. (3)."""
        _, xhi = self.x_at_price(nu)
        return self.profit(xhi) - nu * xhi


# ---------------------------------------------------------------- instances
def gen_instance(n, seed, kind="uniform", cap_frac=0.27, kappa=50,
                 correlated_k=True, lam=1e-4):
    """Paper Section 6.1 generation scheme (scaled identically)."""
    rng = random.Random(seed)
    prods = []
    for _ in range(n):
        if kind == "uniform":
            a = rng.uniform(0, 100)
            b = a + rng.uniform(100, 500)
            kw = dict(a=a, b=b)
        elif kind == "triangular":
            a = rng.uniform(0, 100)
            b = a + rng.uniform(100, 500)
            kw = dict(a=a, b=b, m=rng.uniform(a, b))
        elif kind == "df":
            mu = rng.uniform(100, 500)
            kw = dict(mu=mu, sigma=rng.uniform(mu / 6, mu / 2), lam=lam)
        else:
            raise ValueError(kind)
        c = rng.uniform(0.5, 10)
        p = c * (1.1 + rng.uniform(0, 1.4))
        s = rng.uniform(-0.9, 0.9) * c
        prods.append(Product(p, c, s, kind=kind, **kw))
    xU = [pr.x_unconstrained() for pr in prods]
    C = cap_frac * sum(xU)
    if correlated_k:
        for pr, xu in zip(prods, xU):
            pr.k = pr.profit(xu) + 1e-9
        K = sum(pr.k for pr in prods) * kappa / 101.0
    else:
        for pr in prods:
            pr.k = rng.uniform(0.2, 1.0)
        K = 0.5 * sum(pr.k for pr in prods)
    return prods, C, K


# ---------------------------------------------------------------- phi(z)
def phi(prods, subset, C):
    """Exact value phi(z) of the capacity problem for fixed selection,
    plus optimal x (dict) and shadow price nu. Water-filling on nu with
    tie intervals for flat marginal segments."""
    idx = list(subset)
    if not idx or C <= 0:
        return 0.0, {i: 0.0 for i in idx}, max((prods[i].p - prods[i].c
                                                for i in idx), default=0.0)
    def totals(nu):
        lo = hi = 0.0
        for i in idx:
            a, b = prods[i].x_at_price(nu)
            lo += a
            hi += b
        return lo, hi
    _, hi0 = totals(0.0)
    if hi0 <= C:
        x = {i: prods[i].x_at_price(0.0)[1] for i in idx}
        return sum(prods[i].profit(x[i]) for i in idx), x, 0.0
    lo_nu, hi_nu = 0.0, max(prods[i].p - prods[i].c for i in idx)
    for _ in range(46):
        mid = 0.5 * (lo_nu + hi_nu)
        tlo, thi = totals(mid)
        if thi < C:
            hi_nu = mid
        elif tlo > C:
            lo_nu = mid
        else:
            lo_nu = hi_nu = mid
            break
    nu = 0.5 * (lo_nu + hi_nu)
    x = {}
    used = 0.0
    for i in idx:
        a, _ = prods[i].x_at_price(nu)
        x[i] = a
        used += a
    # distribute remaining capacity inside tie intervals (marginal = nu)
    rem = C - used
    for i in idx:
        if rem <= 1e-12:
            break
        a, b = prods[i].x_at_price(nu)
        add = min(b - a, rem)
        x[i] += add
        rem -= add
    while rem > 1e-9:
        # leftover capacity at a flat-marginal jump (nu ~ p_i-c_i or a
        # discrete atom): fill only flat segments whose marginal is nu
        cand = []
        for i in idx:
            pr = prods[i]
            if x[i] >= pr.x_unconstrained() - 1e-12:
                continue
            if pr.deriv(x[i]) < nu - 1e-6:
                continue
            if pr.kind == "discrete":
                nxt = [v for v, _ in pr.support if v > x[i] + 1e-12]
                step = (min(nxt) - x[i]) if nxt else 0.0
            elif pr.kind in ("uniform", "triangular"):
                step = max(pr.a - x[i], 0.0)
            else:
                step = 0.0
            if step > 1e-12:
                cand.append((i, step))
        if not cand:
            break
        i, step = max(cand, key=lambda t: prods[t[0]].deriv(x[t[0]]))
        add = min(rem, step, prods[i].x_unconstrained() - x[i])
        if add <= 1e-12:
            break
        x[i] += add
        rem -= add
    if rem < -1e-9:
        # nu sits just below a flat-segment jump: trim the excess from
        # the lowest-marginal units so x is exactly feasible
        excess = -rem
        for i in sorted(idx, key=lambda i: prods[i].deriv(max(x[i] - 1e-7, 0.0))):
            if excess <= 1e-12:
                break
            cut = min(x[i], excess)
            x[i] -= cut
            excess -= cut
    return sum(prods[i].profit(x[i]) for i in idx), x, nu


def feasible_subsets(prods, K):
    n = len(prods)
    out = []
    for mask in range(1 << n):
        if sum(prods[i].k for i in range(n) if mask >> i & 1) <= K + 1e-9:
            out.append(tuple(i for i in range(n) if mask >> i & 1))
    return out


def solve_exact(prods, C, K):
    """Oracle: enumerate feasible z, evaluate phi(z) exactly."""
    best = (0.0, (), {}, 0.0)
    for sub in feasible_subsets(prods, K):
        val, x, nu = phi(prods, sub, C)
        if val > best[0]:
            best = (val, sub, x, nu)
    return best  # value, subset, x dict, nu


# ---------------------------------------------------------------- relaxations
def _ternary_max(f, lo=0.0, hi=1.0, iters=60):
    for _ in range(iters):
        m1 = lo + (hi - lo) / 3
        m2 = hi - (hi - lo) / 3
        if f(m1) < f(m2):
            lo = m1
        else:
            hi = m2
    x = 0.5 * (lo + hi)
    return max(f(lo), f(x), f(hi))


def _g_uniform(pr, nu, z, form, M=None):
    """max over xbar<=a z, xhat<=H z of split profit - nu(xbar+xhat),
    H=xU-a. form: 'bigm' u=xhat^2, 'persp' u=xhat^2/z, 'naive' x<=M z
    with the true profit (formulation (2) relaxation)."""
    if z <= 0:
        return 0.0
    L = pr.p - pr.c - nu
    if form == "naive":
        cap = (M if M is not None else pr.x_unconstrained()) * z
        # maximise pi(x)-nu x on [0,cap]: unconstrained argmax clipped
        _, xhi = pr.x_at_price(nu)
        x = min(xhi, cap)
        if L > 0:
            x = max(x, min(pr.a, cap))  # flat segment endpoint
        return pr.profit(x) - nu * x
    H = pr.x_unconstrained() - pr.a
    xbar = pr.a * z if L > 0 else 0.0
    A = (pr.s - pr.p) / (2 * (pr.b - pr.a))  # <0
    if form == "bigm":
        xhat = min(max(-L / (2 * A), 0.0), H * z)
        u = xhat * xhat
    elif form == "persp":
        xhat = min(max(-L * z / (2 * A), 0.0), H * z)
        u = xhat * xhat / z
    else:
        raise ValueError(form)
    return L * (xbar + xhat) + A * u


def _g_df(pr, nu, z, form):
    """df model: profit bound minus nu x, x<=xU z; perspective replaces
    lam*coef*x^2 by lam*coef*u, u>=x^2/z (16); big-M keeps x^2 (15).
    Maximised by Newton on the derivative with lam_eff=lam (bigm) or
    lam/z (persp), starting from the lam=0 closed form."""
    if z <= 0:
        return 0.0
    cap = pr.x_unconstrained() * z
    coef = pr.lam * (pr.p - pr.s) ** 2 * (pr.sigma / pr.mu) ** 2
    lam_eff = pr.lam if form == "bigm" else pr.lam / z
    def deriv(x):
        r = math.sqrt(pr.sigma**2 + (x - pr.mu) ** 2)
        dtheta = (pr.c - pr.s) + (pr.p - pr.s) / 2.0 * ((x - pr.mu) / r - 1.0)
        return -dtheta - 2 * lam_eff * (pr.p - pr.s) ** 2 \
            * (pr.sigma / pr.mu) ** 2 * x
    if deriv(0.0) <= nu:
        x = 0.0
    else:
        t = 1.0 - 2.0 * (pr.c - pr.s + nu) / (pr.p - pr.s)
        if t <= -1.0:
            x = 0.0
        elif t >= 1.0:
            x = pr.mu + 20 * pr.sigma
        else:
            x = max(pr.mu + pr.sigma * t / math.sqrt(1 - t * t), 0.0)
        for _ in range(10):
            d = deriv(x) - nu
            h = max(1e-6, 1e-6 * x)
            dd = (deriv(x + h) - deriv(x - h)) / (2 * h)
            if dd == 0:
                break
            step = d / dd
            x = max(0.0, x - step)
            if abs(step) < 1e-11:
                break
        x = min(x, cap)
    base = pr.profit(x) + coef * x * x
    pen = coef * x * x if form == "bigm" else coef * x * x / z
    return base - pen - nu * x


def _g_triangular(pr, nu, z, form):
    """Triangular (13): segments xbar<=a z, xhat<=(min(xU,m)-a) z,
    xtilde<=(b-m) z with y=b-m-xtilde>=... profit (12); perspective
    replaces xhat^3 term by xhat^3/z (Remark 1: only this segment)."""
    if z <= 0:
        return 0.0
    a, b, m = pr.a, pr.b, pr.m
    xU = pr.x_unconstrained()
    cap_hat = max(min(xU, m) - a, 0.0) * z
    cap_til = max(xU - m, 0.0) * z
    L = pr.p - pr.c - nu
    xbar = a * z if L > 0 else 0.0
    base = L * xbar
    # seg is separable in xhat / xtil; both pieces maximised analytically
    def seg_hat(xhat):
        cube = xhat**3 if form == "bigm" else xhat**3 / z
        return L * xhat + (pr.s - pr.p) / (3 * (b - a)) * cube / (m - a)
    def seg_til(xtil):
        return (L * xtil + (pr.s - pr.p) * (m - a) / (b - a) * xtil
                + (pr.s - pr.p) / (b - a) * xtil * xtil
                - (pr.s - pr.p) / (3 * (b - a)) * xtil**3 / (b - m))
    if L > 0:
        xh = math.sqrt(L * (b - a) * (m - a) / (pr.p - pr.s))
        if form == "persp":
            xh *= math.sqrt(z)
        xh = min(xh, cap_hat)
    else:
        xh = 0.0
    # seg_til' quadratic: A2 t^2 + A1 t + A0, A2>0 (convex derivative roots)
    A2 = (pr.p - pr.s) / ((b - a) * (b - m))
    A1 = 2 * (pr.s - pr.p) / (b - a)
    A0 = L + (pr.s - pr.p) * (m - a) / (b - a)
    cand = [0.0, cap_til]
    disc = A1 * A1 - 4 * A2 * A0
    if disc >= 0:
        for sgn in (1, -1):
            t = (-A1 + sgn * math.sqrt(disc)) / (2 * A2)
            if 0.0 <= t <= cap_til:
                cand.append(t)
    return base + seg_hat(xh) + max(seg_til(t) for t in cand)


def _argmax1(f, lo, hi, iters=45):
    if hi <= lo:
        return lo
    for _ in range(iters):
        m1 = lo + (hi - lo) / 3
        m2 = hi - (hi - lo) / 3
        if f(m1) < f(m2):
            lo = m1
        else:
            hi = m2
    return 0.5 * (lo + hi)


def relaxation_bound(prods, C, K, form, M_scale=1.0):
    """Continuous-relaxation value via its Lagrangian dual:
    min_{nu,mu>=0} nu C + mu K + sum_i max_{z_i in [0,1]}
        [g_i(nu,z_i) - mu k_i z_i].  Nelder-Mead on (nu,mu)."""
    def g_i(pr, nu, z):
        if pr.kind == "uniform":
            M = M_scale * pr.x_unconstrained() if form == "naive" else None
            return _g_uniform(pr, nu, z, form, M=M)
        if pr.kind == "triangular":
            if form == "naive":
                return _g_uniform(pr, nu, z, "naive",
                                  M=M_scale * pr.x_unconstrained())
            return _g_triangular(pr, nu, z, form)
        if pr.kind == "df":
            if form == "naive":
                if z <= 0:
                    return 0.0
                cap = M_scale * pr.x_unconstrained() * z
                _, xhi = pr.x_at_price(nu)
                x = min(xhi, cap)
                return pr.profit(x) - nu * x
            return _g_df(pr, nu, z, form)
        raise ValueError(pr.kind)
    def dual(nu, mu):
        if nu < 0 or mu < 0:
            return 1e18
        tot = nu * C + mu * K
        for pr in prods:
            tot += _ternary_max(lambda z: g_i(pr, nu, z) - mu * pr.k * z,
                                0.0, 1.0, iters=27)
        return tot
    # Nelder-Mead
    pts = [(0.0, 0.0), (1.0, 0.0), (0.0, 0.02)]
    vals = [dual(*p) for p in pts]
    for _ in range(105):
        order = sorted(range(3), key=lambda i: vals[i])
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[2] - vals[0]) < 1e-9 * max(1.0, abs(vals[0])):
            break
        cx = 0.5 * (pts[0][0] + pts[1][0])
        cy = 0.5 * (pts[0][1] + pts[1][1])
        rx, ry = cx + (cx - pts[2][0]), cy + (cy - pts[2][1])
        rv = dual(rx, ry)
        if rv < vals[0]:
            ex, ey = cx + 2 * (cx - pts[2][0]), cy + 2 * (cy - pts[2][1])
            ev = dual(ex, ey)
            pts[2], vals[2] = ((ex, ey), ev) if ev < rv else ((rx, ry), rv)
        elif rv < vals[1]:
            pts[2], vals[2] = (rx, ry), rv
        else:
            kx, ky = cx + 0.5 * (pts[2][0] - cx), cy + 0.5 * (pts[2][1] - cy)
            kv = dual(kx, ky)
            if kv < vals[2]:
                pts[2], vals[2] = (kx, ky), kv
            else:
                for i in (1, 2):
                    pts[i] = (0.5 * (pts[i][0] + pts[0][0]),
                              0.5 * (pts[i][1] + pts[0][1]))
                    vals[i] = dual(*pts[i])
    return min(vals)


def phi_R_single(pr, z, form):
    """Figure 1: single-product relaxation value at relaxed indicator z
    (no capacity/budget coupling), minus guaranteed segment pi(a) z."""
    if pr.kind == "uniform":
        return _g_uniform(pr, 0.0, z, form)
    if pr.kind == "triangular":
        return _g_triangular(pr, 0.0, z, form)
    raise ValueError(pr.kind)


# ---------------------------------------------------------------- cuts
def lagrangian_cuts(prods, C, K, max_rounds=200, tol=1e-7):
    """Master (6) solved by subset enumeration; cuts (5) separated at
    integer candidates. Returns (value, subset, rounds, root bounds)."""
    subs = feasible_subsets(prods, K)
    # incremental master bounds: bound[j] = min(initial, cuts so far)
    bounds_sub = [sum(prods[i].profit(prods[i].x_unconstrained())
                      for i in sub) for sub in subs]
    bounds = []
    best_val, best_sub = 0.0, ()
    for rnd in range(max_rounds):
        j = max(range(len(subs)), key=lambda j: bounds_sub[j])
        cand, cand_bound = subs[j], bounds_sub[j]
        bounds.append(cand_bound)
        val, _, nu = phi(prods, cand, C)
        if val > best_val:
            best_val, best_sub = val, cand
        if cand_bound - best_val <= tol * max(1.0, abs(best_val)):
            return best_val, best_sub, rnd + 1, bounds
        coef = [pr.pi_star(nu) for pr in prods]
        base = nu * C
        for j, sub in enumerate(subs):
            b = base + sum(coef[i] for i in sub)
            if b < bounds_sub[j]:
                bounds_sub[j] = b
    return best_val, best_sub, max_rounds, bounds


# ---------------------------------------------------------------- heuristics
def greedy(prods, C, K, key="per_k"):
    """Profitability-ranking greedy: add products in key order while the
    fixed-cost budget allows, evaluate phi at the end (and prefixes)."""
    xu = [pr.x_unconstrained() for pr in prods]
    prof = [pr.profit(x) for pr, x in zip(prods, xu)]
    if key == "per_k":
        score = [prof[i] / prods[i].k for i in range(len(prods))]
    elif key == "per_cap":
        score = [prof[i] / max(xu[i], 1e-9) for i in range(len(prods))]
    elif key == "profit":
        score = prof[:]
    elif key == "margin":
        score = [pr.p - pr.c for pr in prods]
    order = sorted(range(len(prods)), key=lambda i: -score[i])
    chosen, spent, best = [], 0.0, (0.0, ())
    for i in order:
        if spent + prods[i].k <= K + 1e-9:
            chosen.append(i)
            spent += prods[i].k
            val, _, _ = phi(prods, tuple(sorted(chosen)), C)
            if val > best[0]:
                best = (val, tuple(sorted(chosen)))
    return best


def local_search(prods, C, K, start):
    """Add/drop/swap local search on the selection, phi-evaluated."""
    cur = set(start)
    cur_val, _, _ = phi(prods, tuple(sorted(cur)), C)
    improved = True
    while improved:
        improved = False
        cands = []
        for i in range(len(prods)):
            if i not in cur:
                cands.append(cur | {i})
            else:
                cands.append(cur - {i})
                for j in range(len(prods)):
                    if j not in cur:
                        cands.append((cur - {i}) | {j})
        for cand in cands:
            if sum(prods[i].k for i in cand) > K + 1e-9:
                continue
            val, _, _ = phi(prods, tuple(sorted(cand)), C)
            if val > cur_val + 1e-9:
                cur, cur_val, improved = cand, val, True
                break
    return cur_val, tuple(sorted(cur))


# ---------------------------------------------------------------- reductions
def prop2_instance(rewards, weights, gamma=Fraction(3, 4)):
    """Proposition 2 reduction with uniform[0,1] demand: p_i=r_i,
    c_i=(1-gamma) r_i, s_i=0, k_i=w_i. Returns products (float) and the
    exact rational G = gamma x* - int_0^x* F, x*=gamma."""
    prods = []
    for r, w in zip(rewards, weights):
        prods.append(Product(float(r), float((1 - gamma) * r), 0.0,
                             k=float(w), kind="uniform", a=0.0, b=1.0))
    xstar = gamma
    G = gamma * xstar - xstar**2 / 2
    return prods, G


def knapsack_dp(rewards, weights, W):
    dp = [0] * (W + 1)
    for r, w in zip(rewards, weights):
        for cap in range(W, w - 1, -1):
            dp[cap] = max(dp[cap], dp[cap - w] + r)
    return dp[W]


def profit_frac_uniform(p, c, s, a, b, x):
    """Exact rational uniform profit (7)."""
    if x <= a:
        return (p - c) * x
    return (p - c) * x + (s - p) * (x - a) ** 2 / (2 * (b - a))


# ---------------------------------------------------------------- df bounds
def shortage_bound(mu, sigma, x):
    """Proposition 5 (Gallego-Moon) bound on E[(D-x)+]."""
    return 0.5 * (math.sqrt(sigma**2 + (x - mu) ** 2) - x + mu)


def two_point(mu, sigma, q):
    """Two-point law with mean mu, sd sigma, P(low)=q (needs low>=0)."""
    lo = mu - sigma * math.sqrt((1 - q) / q)
    hi = mu + sigma * math.sqrt(q / (1 - q))
    return [(lo, q), (hi, 1 - q)]


def expected_shortage(support, x):
    return sum(q * max(v - x, 0.0) for v, q in support)


def var_min(support, x):
    vals = [(min(v, x), q) for v, q in support]
    mean = sum(v * q for v, q in vals)
    return sum(q * (v - mean) ** 2 for v, q in vals)


def lambda_max(prods, eps):
    """Paper's data-dependent penalty range upper bound (Section 5.4)."""
    best = 0.0
    for pr in prods:
        if not pr.sigma:
            continue
        term = ((pr.p - pr.s) / 2 * (1 + (pr.mu - eps)
                / math.sqrt(pr.sigma**2 + (eps - pr.mu) ** 2))
                - (pr.c - pr.s))
        val = max(term, 0.0) * pr.mu**2 / (2 * (pr.p - pr.s) ** 2
                                            * pr.sigma**2 * eps)
        best = max(best, val)
    return best


# ---------------------------------------------------------------- normal approx
def ks_normal_approx(kind):
    """KS distance to standard normal of moment-matched uniform /
    triangular approximations (Section 5.3: 0.0572 vs 0.0164)."""
    if kind == "uniform":
        half = math.sqrt(3.0)
        cdf = lambda t: min(max((t + half) / (2 * half), 0.0), 1.0)
    else:
        half = math.sqrt(6.0)
        def cdf(t):
            if t <= -half:
                return 0.0
            if t >= half:
                return 1.0
            if t <= 0:
                return (t + half) ** 2 / (2 * half * half)
            return 1 - (half - t) ** 2 / (2 * half * half)
    best = 0.0
    for i in range(-4000, 4001):
        t = i / 1000.0
        phi_t = 0.5 * (1 + math.erf(t / math.sqrt(2)))
        best = max(best, abs(cdf(t) - phi_t))
    return best


# ---------------------------------------------------------------- out-of-sample
def fit_models(true_prods, samples):
    """Build uniform/triangular/df/empirical product lists from samples
    (list per product of observed demands), same p,c,s,k."""
    out = {"uniform": [], "triangular": [], "df": [], "df_var": [],
           "empirical": []}
    for pr, obs in zip(true_prods, samples):
        lo, hi = min(obs), max(obs)
        mu = sum(obs) / len(obs)
        var = sum((v - mu) ** 2 for v in obs) / len(obs)
        sd = math.sqrt(var)
        out["uniform"].append(Product(pr.p, pr.c, pr.s, k=pr.k,
                                      kind="uniform", a=lo, b=max(hi, lo + 1e-6)))
        out["triangular"].append(Product(pr.p, pr.c, pr.s, k=pr.k,
                                         kind="triangular", a=lo,
                                         b=max(hi, lo + 1e-6), m=mu))
        out["df"].append(Product(pr.p, pr.c, pr.s, k=pr.k, kind="df",
                                 mu=mu, sigma=sd, lam=0.0))
        out["df_var"].append(Product(pr.p, pr.c, pr.s, k=pr.k, kind="df",
                                     mu=mu, sigma=sd, lam=1e-4))
        sup = [(v, 1.0 / len(obs)) for v in obs]
        out["empirical"].append(Product(pr.p, pr.c, pr.s, k=pr.k,
                                        kind="discrete", support=sup))
    return out


def evaluate_decision(true_prods, subset, x):
    return sum(true_prods[i].profit(x.get(i, 0.0)) for i in subset)

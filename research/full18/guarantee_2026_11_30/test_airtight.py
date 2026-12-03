"""Checks of airtight.py against 50-digit arithmetic (mpmath) and exact fractions.

Each check takes a statement that a NO relies on and tests it at sampled points with arithmetic
that shares no code with the solver:

  1  class constants: not below the 50-digit values of the same sums, and close to them
  2  kernel tables: |K_p(x)| at random x does not exceed the table; the extent rule holds
  3  spectral sums, moments and Lipschitz constants: enclosures contain the 50-digit values
  4  one box: for a class setting x inside it,  |(M t)_r - R_r - (F_r(x) - y_r)| <= s,  G t <= h,
     the (g, d) cut keeps x, the lower bound does not exceed the error of x, and a round of
     tightening at a tolerance that x meets keeps x
  5  dual bounds: against the same expressions in exact fractions

    python -B test_airtight.py [COUNT]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from fractions import Fraction
import sys

import mpmath as mp
import numpy as np

import airtight
import bounds
import certified
import chart
import rigor
from test_rigor import mp_trace

mp.mp.dps = 50
CLS = certified.BENCH
INDEX = mp.mpf(151509) / 100000


def M(x):
    return mp.mpf(float(x))


def mp_chart(th, half):
    """chart.from_native in 50 digits; th and half are doubles."""
    f, p, r = [M(v) for v in th[0:3]], [M(v) for v in th[3:6]], [M(v) for v in th[6:9]]
    t = mp.mpc(M(th[9]), M(th[10]))
    b = mp.mpc(M(th[11]), M(th[12]))
    g, d = M(th[13]), M(th[14])
    q = t / mp.sqrt(1 + abs(t) ** 2)
    zeta0, h0 = mp.sqrt(1 - abs(q) ** 2), mp.sqrt(INDEX ** 2 - abs(q) ** 2)
    c = b + q * ((6 + 2 * g + d) / zeta0 + 9 / h0)
    a = [(INDEX - 1) * r[j] * (d + k * (g + 3 / INDEX)) * mp.expj(p[j]) for j, k in enumerate((2, 1, 0))]
    w = [2 * mp.pi * f[j] * M(half) for j in range(3)]
    return w + [v.real for v in a] + [v.imag for v in a] + [c.real, c.imag, q.real, q.imag, g, d]


def draw_class(rng):
    return np.r_[rng.uniform(-2, 2, 3), rng.uniform(-np.pi, np.pi, 3), rng.uniform(CLS["r_lo"], CLS["r_hi"], 3),
                 rng.uniform(-CLS["t_max"], CLS["t_max"], 2), rng.uniform(-CLS["b_max"], CLS["b_max"], 2),
                 rng.uniform(CLS["g_lo"], CLS["g_hi"]), rng.uniform(CLS["d_lo"], CLS["d_hi"])]


def check_constants():
    bad = 0
    con = airtight.class_constants(CLS)
    ex = certified.expansion()
    rows = [t for t in bounds._load(bounds.ORDER) if t[0] >= 2]
    r, q, c, g, d = M(CLS["r_hi"]), M(con["qmax"]), M(con["cmax"]), M(CLS["g_hi"]), M(CLS["d_hi"])
    sums = dict(tone=mp.mpf(0), const=mp.mpf(0), line0=mp.mpf(0), line1=mp.mpf(0), line2=mp.mpf(0))
    for deg, k, e, coef in rows:
        size = abs(mp.mpf(coef.numerator) / coef.denominator) * r ** (sum(e[0:6])) * q ** (e[6] + e[7]) * c ** (e[8] + e[9]) * g ** e[10] * d ** e[11]
        key = "const" if k == (0, 0, 0) else {(1, 0, 0): "line0", (0, 1, 0): "line1", (0, 0, 1): "line2"}.get(k, "tone")
        sums[key] += size
    tail = M(ex.tail)
    pairs = [("rho", con["rho"], sums["tone"] + tail), ("const", con["const"], sums["const"] + tail)]
    pairs += [("gamma%d" % j, con["gamma"][j], sums["line%d" % j] + tail) for j in range(3)]
    root2 = mp.sqrt(2)
    qmax = root2 * M(CLS["t_max"])
    pairs.append(("qmax", con["qmax"], qmax))
    reach = (6 + 2 * g + d) / mp.sqrt(1 - q * q) + 9 / mp.sqrt(INDEX ** 2 - q * q)
    pairs.append(("cmax", con["cmax"], root2 * M(CLS["b_max"]) + q * reach))
    for j, k in enumerate((2, 1, 0)):
        top = M(CLS["r_hi"]) * (INDEX - 1) * (d + k * (g + 3 / INDEX)) + M(con["gamma"][j])
        low = M(CLS["r_lo"]) * (INDEX - 1) * (M(CLS["d_lo"]) + k * (M(CLS["g_lo"]) + 3 / INDEX)) - M(con["gamma"][j])
        pairs.append(("a_hi%d" % j, con["a_hi"][j], top))
        ok = M(con["a_lo"][j]) <= low and low - M(con["a_lo"][j]) < 1e-10
        bad += not ok
    worst = 0.0
    for name, got, exact in pairs:
        ok = M(got) >= exact
        worst = max(worst, float((M(got) - exact) / exact))
        bad += not ok
        if not ok:
            print("  constant below its exact value:", name, got, mp.nstr(exact, 20))
    print("1  class constants: %d upper bounds and 3 lower bounds checked, failures %d, largest relative excess %.1e" % (len(pairs), bad, worst))
    return bad


def check_windows(rng):
    bad = 0
    n = 48
    t = rng.uniform(0.001, 0.499) + np.arange(n) / 16 + np.r_[0, rng.integers(-2400, 2401, n - 1) * 1e-6]
    clock = certified.Clock(t)
    tau = rigor.exact_tau(clock.t, clock.tc, clock.half)
    wins = airtight.build_windows(clock, tau, 20.0)
    tau_mp = [(M(v) - M(clock.tc)) / M(clock.half) for v in clock.t]
    z = rng.normal(size=n) * 5 + 1j * rng.normal(size=n) * 5 + (3 - 2j)
    tight = 0.0
    for power, win in zip((1, 2), wins):
        base = airtight.weights(clock, power)
        total = mp.fsum(M(v) for v in base)
        w = [M(v) / total for v in base]

        def kern(p, x):
            return mp.fsum(w[j] * tau_mp[j] ** p * mp.expj(x * tau_mp[j]) for j in range(n))
        # moments
        for p in range(4):
            exact = mp.fsum(w[j] * abs(tau_mp[j]) ** p for j in range(n))
            bad += not M(win.m[p]) >= exact
        mu1 = mp.fsum(w[j] * tau_mp[j] for j in range(n))
        bad += not (M(win.mu1.lo) <= mu1 <= M(win.mu1.hi))
        # table
        xs = np.r_[rng.uniform(0, win.x_max, 150), win.grid[rng.integers(0, len(win.grid), 30)]]
        for x in xs:
            cell = int(np.searchsorted(win.grid, x, side="right") - 1)
            for p in range(3):
                exact = abs(kern(p, M(x)))
                ok = exact <= M(win.upper[p][cell]) and exact <= M(win.sup(p, x))
                bad += not ok
                if x == win.grid[cell]:
                    tight = max(tight, float(M(win.upper[p][cell]) - exact - M(win.m[p + 1]) * M(airtight.STEP)))
        # extent
        for _ in range(20):
            level, limit = float(rng.uniform(0.02, 0.9)), float(rng.uniform(1, 19))
            reach = win.extent(level, limit)
            for x in rng.uniform(reach, limit, 8):
                if x > reach:
                    bad += not abs(kern(0, M(x))) < M(level)
        # data sums
        win.load(z.real, z.imag)
        mean = mp.fsum(w[j] * mp.mpc(M(z[j].real), M(z[j].imag)) for j in range(n))
        bad += not (M(win.mean[0].lo) <= mean.real <= M(win.mean[0].hi) and M(win.mean[1].lo) <= mean.imag <= M(win.mean[1].hi))
        zc = [mp.mpc(M(z[j].real), M(z[j].imag)) - mean for j in range(n)]
        for p in (0, 1):
            exact = mp.fsum(w[j] * abs(tau_mp[j]) ** (p + 1) * abs(zc[j]) for j in range(n))
            bad += not M(win.lip[p]) >= exact
        nus = rng.uniform(-20, 20, 40)
        cos, sin = airtight.phases(tau, nus)
        for p in (0, 1):
            re, im = win.spectrum(p, cos, sin)
            for i, nu in enumerate(nus):
                exact = mp.fsum(w[j] * tau_mp[j] ** p * zc[j] * mp.expj(-M(nu) * tau_mp[j]) for j in range(n))
                ok = M(re.lo[i]) <= exact.real <= M(re.hi[i]) and M(im.lo[i]) <= exact.imag <= M(im.hi[i])
                bad += not ok
                tight = max(tight, float(re.hi[i] - re.lo[i]), float(im.hi[i] - im.lo[i]))
        for p in range(3):
            re, im = win.kernel(p, cos, sin)
            for i, nu in enumerate(nus):
                exact = kern(p, M(nu))
                bad += not (M(re.lo[i]) <= exact.real <= M(re.hi[i]) and M(im.lo[i]) <= exact.imag <= M(im.hi[i]))
    print("2, 3  windows: kernel tables, extent rule, moments, means, spectral sums: failures %d; widest enclosure %.1e" % (bad, tight))
    return bad


def check_boxes(rng, count):
    bad, used, slack_s, low_gap = 0, 0, [], []
    n = 12
    for trial in range(count):
        t = np.sort(rng.uniform(0, 19, n))
        clock = certified.Clock(t)
        tau = rigor.exact_tau(clock.t, clock.tc, clock.half)
        tau_mp = [(M(v) - M(clock.tc)) / M(clock.half) for v in clock.t]
        th = draw_class(rng)
        x = mp_chart(th, clock.half)
        xf = np.array([float(v) for v in x])
        width = np.r_[rng.uniform(0.001, 0.08, 3), rng.uniform(0.005, 0.15, 6), rng.uniform(0.005, 0.15, 2),
                      rng.uniform(1e-4, 0.002, 2), rng.uniform(0.01, 0.5), rng.uniform(0.05, 2)]
        if trial % 4 == 3:
            width = width * 0.02
        lo, hi = xf - width * rng.uniform(0.05, 1, 15), xf + width * rng.uniform(0.05, 1, 15)
        region = certified.Region(lo, hi)
        exact_f = [mp_trace(x, tj) for tj in tau_mp]
        y = np.array([[float(a), float(b)] for a, b in exact_f]) + rng.integers(-5, 6, (n, 2)) / 1000
        err = max(max(abs(a - M(y[j, 0])), abs(b - M(y[j, 1]))) for j, (a, b) in enumerate(exact_f))
        try:
            cut = airtight.propagate(region, CLS)
            if cut is None:
                bad += 1
                print("  the (g, d) cut emptied a box that holds a class setting")
                continue
            if not (M(cut.lo[13]) <= x[13] <= M(cut.hi[13]) and M(cut.lo[14]) <= x[14] <= M(cut.hi[14])):
                bad += 1
                print("  the (g, d) cut lost a class setting")
                continue
            sysm = airtight.system(cut, tau, y, CLS)
        except ArithmeticError:
            continue                                   # outside the range where the model bounds hold
        used += 1
        tm = [(x[k] - M(sysm.xc[k])) / M(sysm.scale[pos]) for pos, k in enumerate(sysm.free)]
        ok = all(abs(v) <= 1 for v in tm)
        flat = [v for pair in exact_f for v in pair]
        worst = mp.mpf(0)
        for r in range(2 * n):
            lin = mp.fsum(M(sysm.M[r, pos]) * tm[pos] for pos in range(len(tm)))
            worst = max(worst, abs(lin - M(sysm.R[r]) - (flat[r] - M(y.ravel()[r]))))
        ok &= worst <= M(sysm.s)
        slack_s.append(float(worst / M(sysm.s)))
        for r in range(len(sysm.h)):
            ok &= mp.fsum(M(sysm.G[r, pos]) * tm[pos] for pos in range(len(tm))) <= M(sysm.h[r])
        low, _ = airtight.lower_bound(sysm)
        ok &= M(low) <= err
        low_gap.append(float(err - M(low)))
        new, _ = airtight.tighten(region, tau, y, float(err) * 1.0001 + 1e-9, CLS)
        if new is None:
            ok = False
            print("  tightening emptied a box that holds a fit")
        else:
            ok &= all(M(new.lo[k]) <= x[k] <= M(new.hi[k]) for k in range(15))
        bad += not ok
        if not ok:
            print("  box check failed at trial", trial)
    print("4  boxes: %d boxes with a class setting inside, failures %d; largest (model error)/s %.3f; lower bound below the true error by %.2e to %.2e mm"
          % (used, bad, max(slack_s), min(low_gap), max(low_gap)))
    return bad


def check_dual(rng, count):
    bad, gap = 0, 0.0
    for trial in range(count):
        m, n = int(rng.integers(20, 200)), int(rng.integers(3, 17))
        a = rng.normal(size=(m, n)) * 10.0 ** rng.integers(-6, 4, (m, n))
        b = rng.normal(size=m) * 10.0 ** rng.integers(-6, 4, m)
        lam = np.where(rng.uniform(size=m) < 0.2, abs(rng.normal(size=m)) * 10.0 ** rng.integers(-8, 3, m), 0.0)
        cost = rng.normal(size=n)
        lower, upper = -abs(rng.normal(size=n)), abs(rng.normal(size=n)) * 3
        fa = [[Fraction(float(v)) for v in row] for row in a]
        fl, fb, fc = [Fraction(float(v)) for v in lam], [Fraction(float(v)) for v in b], [Fraction(float(v)) for v in cost]
        atl = [sum(fa[r][k] * fl[r] for r in range(m)) for k in range(n)]
        lb = sum(x * y for x, y in zip(fl, fb))
        d = [fc[k] + atl[k] for k in range(n)]
        exact_low = -lb + sum(min(d[k] * Fraction(float(lower[k])), d[k] * Fraction(float(upper[k]))) for k in range(n))
        d = [fc[k] - atl[k] for k in range(n)]
        exact_up = lb + sum(max(d[k] * Fraction(float(lower[k])), d[k] * Fraction(float(upper[k]))) for k in range(n))
        got_low = airtight.dual_lower(cost, a, b, lower, upper, lam)
        got_up = airtight.dual_upper(cost, a, b, lower, upper, lam)
        ok = Fraction(got_low) <= exact_low and Fraction(got_up) >= exact_up
        bad += not ok
        scale = float(abs(exact_low)) + float(abs(exact_up)) + 1.0
        gap = max(gap, float(exact_low - Fraction(got_low)) / scale, float(Fraction(got_up) - exact_up) / scale)
    print("5  dual bounds: %d random programs against exact fractions, failures %d; largest relative gap %.1e" % (count, bad, gap))
    return bad


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = np.random.default_rng(20261141)
    total = check_constants()
    total += check_windows(rng)
    total += check_boxes(rng, count)
    total += check_dual(rng, count)
    print("FAILURES:", total)

"""Checks of rigor.py against 50-digit arithmetic (mpmath). Every check is containment: the
interval computed with outward rounding must contain the high-precision value.

    python -B test_rigor.py [COUNT]
"""
import sys

import mpmath as mp
import numpy as np

import bounds
import certified
import chart
import rigor
from rigor import Iv

mp.mp.dps = 50


def inside(iv, exact):
    """All entries of the mpmath array exact lie in the interval array iv."""
    lo, hi = np.ravel(iv.lo), np.ravel(iv.hi)
    return all(mp.mpf(float(a)) <= e <= mp.mpf(float(b)) for a, b, e in zip(lo, hi, exact))


def mp_trace(point, tau):
    """chart.trace in mpmath for one sample; point and tau are mpmath numbers (complex allowed)."""
    w, ar, ai = point[0:3], point[3:6], point[6:9]
    cx, cy, qx, qy, g, d = point[9:15]
    n = mp.mpf(151509) / 100000
    n2 = n * n
    qq = qx * qx + qy * qy
    zeta0, h0 = mp.sqrt(1 - qq), mp.sqrt(n2 - qq)
    reach = (2 * g + d) / zeta0 + 9 / h0
    x, y = cx - qx * reach, cy - qy * reach
    for j, k in enumerate((2, 1, 0)):
        cs, sn = mp.cos(w[j] * tau), mp.sin(w[j] * tau)
        ell = (n - 1) * (d + k * (g + 3 / n))
        ux, uy = (ar[j] * cs - ai[j] * sn) / ell, (ar[j] * sn + ai[j] * cs) / ell
        uu = (ar[j] * ar[j] + ai[j] * ai[j]) / (ell * ell)
        h = mp.sqrt(n2 - qx * qx - qy * qy)
        inc = h - ux * qx - uy * qy
        kick = (n2 - 1) / (inc + mp.sqrt(inc * inc - (1 + uu) * (n2 - 1)))
        zout = h - kick
        glass = (3 + ux * x + uy * y) / inc
        x, y = x + glass * qx, y + glass * qy
        air = ((d if j == 2 else g) - ux * x - uy * y) / zout
        qx, qy = qx + kick * ux, qy + kick * uy
        x, y = x + air * qx, y + air * qy
    return x, y


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rng = np.random.default_rng(20261140)
    bad = 0
    # pi/2 between the two doubles
    ok = mp.mpf(float(rigor.PIO2.lo)) < mp.pi / 2 < mp.mpf(float(rigor.PIO2.hi))
    print("pi/2 bracket:", ok)
    bad += not ok
    # cosine and sine
    theta = np.r_[rng.uniform(-300, 300, 4000), rng.uniform(-1e-3, 1e-3, 500), np.arange(-40, 41) * (np.pi / 4),
                  np.arange(-40, 41) * (np.pi / 2), 0.0, 1e-300, -1e-300]
    c, s = rigor.cis(Iv(theta))
    ok = inside(c, [mp.cos(mp.mpf(float(t))) for t in theta]) and inside(s, [mp.sin(mp.mpf(float(t))) for t in theta])
    print("cos, sin: %d arguments contained: %s; widest interval %.1e" % (len(theta), ok, float(max((c.hi - c.lo).max(), (s.hi - s.lo).max()))))
    bad += not ok
    # exponential
    x = np.r_[rng.uniform(0, 4.5, 2000), 0.0, 1e-12, 4.5]
    e = rigor.exp(Iv(x))
    ok = inside(e, [mp.exp(mp.mpf(float(t))) for t in x])
    print("exp: %d arguments contained: %s; widest relative %.1e" % (len(x), ok, float(((e.hi - e.lo) / e.lo).max())))
    bad += not ok
    # sums
    v = rng.normal(size=5000) * 10.0 ** rng.integers(-8, 8, 5000)
    total = Iv(v).sum()
    exact = mp.fsum([mp.mpf(float(t)) for t in v])
    ok = mp.mpf(float(total.lo)) <= exact <= mp.mpf(float(total.hi))
    print("sum of 5000 numbers of mixed size contained:", ok)
    bad += not ok
    # the model and its Jacobian
    cls = certified.BENCH
    worst_f, worst_j, miss = 0.0, 0.0, 0
    for trial in range(count):
        t = np.sort(rng.uniform(0, 19, 6))
        th = np.r_[rng.uniform(-2, 2, 3), rng.uniform(-np.pi, np.pi, 3), rng.uniform(cls["r_lo"], cls["r_hi"], 3),
                   rng.uniform(-cls["t_max"], cls["t_max"], 2), rng.uniform(-cls["b_max"], cls["b_max"], 2),
                   rng.uniform(cls["g_lo"], cls["g_hi"]), rng.uniform(cls["d_lo"], cls["d_hi"])]
        clock = certified.Clock(t)
        point = chart.from_native(th, clock.half)
        tau = rigor.exact_tau(t, clock.tc, clock.half)
        f, jac = rigor.enclose(point, tau)
        fm, fr = f.split()
        jm, jr = jac.split()
        worst_f, worst_j = max(worst_f, float(fr.max())), max(worst_j, float(jr.max()))
        base = [mp.mpf(float(v)) for v in point]
        for j in range(len(t)):
            tj = (mp.mpf(float(t[j])) - mp.mpf(float(clock.tc))) / mp.mpf(float(clock.half))
            x, y = mp_trace(base, tj)
            miss += not inside(f[j], [x, y])
            for k in range(15):
                bumped = list(base)
                bumped[k] = mp.mpc(base[k], mp.mpf(10) ** -30)
                dx, dy = mp_trace(bumped, tj)
                miss += not inside(jac[j, :, k], [dx.imag * mp.mpf(10) ** 30, dy.imag * mp.mpf(10) ** 30])
    print("model and Jacobian at %d settings x 6 times: values outside their intervals: %d; largest radius %.1e mm (values), %.1e (Jacobian)"
          % (count, miss, worst_f, worst_j))
    bad += miss
    # the linearization error against the floating point version
    ex = certified.expansion()
    ratio = []
    for trial in range(count):
        th = np.r_[rng.uniform(-2, 2, 3), rng.uniform(-np.pi, np.pi, 3), rng.uniform(cls["r_lo"], cls["r_hi"], 3),
                   rng.uniform(-cls["t_max"], cls["t_max"], 2), rng.uniform(-cls["b_max"], cls["b_max"], 2),
                   rng.uniform(cls["g_lo"], cls["g_hi"]), rng.uniform(cls["d_lo"], cls["d_hi"])]
        centre = chart.from_native(th, 9.0)
        half = np.r_[rng.uniform(0, 0.1, 3), rng.uniform(0, 0.2, 6), rng.uniform(0, 0.2, 2), rng.uniform(0, 0.002, 2), rng.uniform(0, 0.5), rng.uniform(0, 2)]
        region = certified.Region(centre - half, centre + half)
        c0, h0 = rigor.box_of(region.lo, region.hi)
        try:
            plain = ex.bounds(region.box())["remainder"]
        except ArithmeticError:
            continue                              # the box leaves the range where the bounds hold
        safe = rigor.remainder(ex, c0, h0)
        ratio.append(safe / plain)
        if safe < plain * (1 - 1e-9):
            bad += 1
            print("remainder below the floating point value:", safe, plain)
    print("linearization error, %d boxes: interval value over floating point value between %.12f and %.12f" % (len(ratio), min(ratio), max(ratio)))
    print("FAILURES:", bad)

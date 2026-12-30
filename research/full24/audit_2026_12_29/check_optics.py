"""Audit checks of the optical model. Run from anywhere with Python 3.11.

1. The six-surface trace reproduces Eqs. (1)-(5) of the manuscript in the FFF order.
2. Figure 1 intercept.
3. Dilation of all lengths and the change of reference of Section 4.2.
4. The plane-of-incidence identity (28)-(29).
5. The affine dependence on (b, g, d) of Eq. (7) and its analogue in every orientation.
"""
import itertools
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stack
from stack import spot, manuscript_spot, manuscript_stage, Unphysical

random.seed(20261229)
ORIENTS = ["".join(p) for p in itertools.product("FT", repeat=3)]


def draw(wide=False):
    """A scanner inside Table 2 (wide=False) or with long distances (wide=True)."""
    return ([random.uniform(-3.4, 3.4) for _ in range(3)]
            + [math.radians(random.uniform(1, 17.9)) for _ in range(3)]
            + [random.uniform(0, 2 * math.pi) for _ in range(3)]
            + [random.uniform(1.3, 1.8) for _ in range(3)]
            + [random.uniform(20, 200) * (40 if wide else 1), random.uniform(0.5, 15)]
            + [math.radians(random.uniform(-5, 5)) for _ in range(2)]
            + [random.uniform(-3, 3) for _ in range(2)])


def physical(par, times, orient, h=(3, 3, 3), L0=6):
    try:
        for t in times:
            spot(par, t, orient, h, L0)
        return True
    except Unphysical:
        return False


times = [k / 20 for k in range(17)]

# 1. agreement with the manuscript recursion
worst = 0.0
count = 0
while count < 2000:
    par = draw()
    if not physical(par, times, "FFF"):
        continue
    count += 1
    for t in times:
        a = spot(par, t, "FFF")
        b = manuscript_spot(par, t)
        worst = max(worst, abs(a[0] - b[0]), abs(a[1] - b[1]))
print("1. FFF trace against Eqs. (1)-(5), 2000 scanners x 17 times, largest difference (mm)", worst)
assert worst < 1e-10

# 2. Figure 1
fig1 = [0, 0, 0, math.atan(0.30), math.atan(0.23), math.atan(0.10), 0, math.pi, 0,
        1.50, 1.52, 1.50, 20, 5, 0.030, 0, -2, 0]
p = spot(fig1, 0, "FFF")
print("2. Figure 1 intercept (mm)", p, "printed 2.496")
assert abs(p[0] - 2.495573) < 1e-6 and abs(p[1]) < 1e-15

# 3. dilation and the Section 4.2 change of reference
worst_dil = 0.0
worst_ref = 0.0
for orient in ORIENTS:
    done = 0
    while done < 200:
        par = draw()
        hh = random.uniform(0.5, 12)
        L0 = random.uniform(0, 30)
        if not physical(par, times, orient, (hh, hh, hh), L0):
            continue
        done += 1
        c = random.uniform(0.05, 40)
        scaled = list(par)
        for i in (12, 13, 16, 17):
            scaled[i] = c * par[i]
        for t in times[:3]:
            a = spot(par, t, orient, (hh, hh, hh), L0)
            b = spot(scaled, t, orient, (c * hh, c * hh, c * hh), c * L0)
            worst_dil = max(worst_dil, abs(b[0] - c * a[0]) / c, abs(b[1] - c * a[1]) / c)
        # reference geometry h = 3, L0 = 6
        cr = 3 / hh
        s0 = (math.tan(par[14]), math.tan(par[15]))
        ref = list(par)
        ref[12] = cr * par[12]
        ref[13] = cr * par[13]
        ref[16] = cr * (par[16] + (L0 - 2 * hh) * s0[0])
        ref[17] = cr * (par[17] + (L0 - 2 * hh) * s0[1])
        for t in times[:3]:
            a = spot(par, t, orient, (hh, hh, hh), L0)
            b = spot(ref, t, orient, (3, 3, 3), 6)
            worst_ref = max(worst_ref, abs(b[0] - cr * a[0]), abs(b[1] - cr * a[1]))
print("3. dilation covariance, 8 orientations x 200 scanners, largest relative defect", worst_dil)
print("   Section 4.2 change of reference, largest defect in reference mm", worst_ref)
assert worst_dil < 1e-9 and worst_ref < 1e-9

# 4. plane-of-incidence identity, Eqs. (28)-(29)
worst = 0.0
for _ in range(2000):
    n = random.uniform(1.2, 1.8)
    q = (random.uniform(-.2, .2), random.uniform(-.2, .2))
    pp = (random.uniform(-3, 3), random.uniform(-3, 3))
    a = random.uniform(0.02, 0.3)
    th = random.uniform(0, 2 * math.pi)
    u = (a * math.cos(th), a * math.sin(th))
    hh = random.uniform(1, 5)
    ell = random.uniform(5, 100)
    y, Q, tests = manuscript_stage(pp, q, u, n, hh, ell)
    if min(tests.values()) <= 0:
        continue
    H = tests["H"]
    Z = tests["Z"]
    r = (q[0] / H, q[1] / H)
    c = (pp[0] + (hh + ell) * r[0], pp[1] + (hh + ell) * r[1])
    B = (ell - (u[0] * c[0] + u[1] * c[1])) / (1 - (u[0] * r[0] + u[1] * r[1]))
    yy = (c[0] + B * (H / Z - 1) * (r[0] + u[0]), c[1] + B * (H / Z - 1) * (r[1] + u[1]))
    worst = max(worst, abs(y[0] - yy[0]), abs(y[1] - yy[1]))
print("4. Eq. (28) second form against Eq. (5), largest difference (mm)", worst)
assert worst < 1e-10

# 5. affine dependence on (bx, by, g, d) at fixed directions, every orientation
worst = 0.0
for orient in ORIENTS:
    done = 0
    while done < 100:
        par = draw()
        if not physical(par, times, orient):
            continue
        done += 1
        base = list(par)
        lam = random.uniform(0.2, 0.8)
        other = list(par)
        for i in (12, 13, 16, 17):
            other[i] = par[i] * random.uniform(0.7, 1.3) + random.uniform(-0.3, 0.3)
        mid = [lam * x + (1 - lam) * y for x, y in zip(base, other)]
        for t in times[:4]:
            a = spot(base, t, orient, check=False)
            b = spot(other, t, orient, check=False)
            m = spot(mid, t, orient, check=False)
            worst = max(worst, abs(m[0] - lam * a[0] - (1 - lam) * b[0]),
                        abs(m[1] - lam * a[1] - (1 - lam) * b[1]))
print("5. affine in (b, g, d) at fixed directions, 8 orientations, largest defect (mm)", worst)
assert worst < 1e-9
print("All optical checks passed.")

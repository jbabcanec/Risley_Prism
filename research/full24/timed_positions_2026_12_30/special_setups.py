"""Rank of the derivative at special setups, and two checks of aliasing. 60 digits, no intervals.

    python -B special_setups.py rank 2|3      ranks at unequal times and at consecutive exposures
    python -B special_setups.py alias         whole extra turns between exposures

Full rank means that no other setup close by gives the same positions. It says nothing about a distant
setup. Used in Section 8 of timed_positions.md and in the paper.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import sys

import mpmath as mp
import numpy as np

import jets
from setups import TURNS, reference

mp.mp.dps = 60


def positive(v, where):
    if not v > 0:
        raise ValueError(where)


NUM = jets.Numbers(object, mp.sqrt, mp.cos, mp.sin, positive)


def number(q):
    return mp.mpf(q.numerator) / q.denominator


def base(m):
    x = [number(q) for q in reference(m, TURNS)]
    x[:m] = [2 * mp.pi * r for r in x[:m]]
    return x


def rank(x, m, times):
    n = 6 * m + 6
    rows = [s[0, 1:] for t in times for s in jets.path(x, m, 1, NUM, t0=t)]
    A = mp.matrix(len(rows), n)
    for j in range(n):
        size = mp.sqrt(sum(r[j] ** 2 for r in rows))
        for i, r in enumerate(rows):
            A[i, j] = r[j] / size if size > mp.mpf(10) ** -40 else 0
    s = sorted((abs(v) for v in mp.svd_r(A, compute_uv=False)), reverse=True)
    k = sum(1 for v in s if v > s[0] * mp.mpf(10) ** -30)
    return "%2d of %d   (smallest kept %s, largest dropped %s)" % (k, n, mp.nstr(s[k - 1] / s[0], 3), mp.nstr(s[k] / s[0], 3) if k < n else "none")


def turns(x, m, rates):
    x = list(x)
    x[:m] = [2 * mp.pi * mp.mpf(r) for r in rates]
    return x


def catalogue(m, faces):
    """Identical wedges of 3 degrees 53 minutes and one glass. faces: for each prism which face is tilted."""
    x = base(m)
    w = mp.tan(mp.radians(mp.mpf(3) + mp.mpf(53) / 60))
    phase = [mp.radians(p) for p in (10, 200, 75)]
    for j in range(m):
        slope = (w * mp.cos(phase[j]), w * mp.sin(phase[j]))
        a, b = ((0, 0), slope) if faces[j] == "b" else (slope, (0, 0))
        x[m + 2 * j:m + 2 * j + 2] = [mp.mpf(v) for v in a]
        x[3 * m + 2 * j:3 * m + 2 * j + 2] = [mp.mpf(v) for v in b]
        x[5 * m + j] = mp.mpf("1.515")
    return x


def on_axis(x, m):
    x = list(x)
    x[5 * m + m + 2:] = [mp.mpf(0)] * 4
    return x


def ranks(m):
    full = [mp.mpf(r) for r in TURNS[:m]]
    x = base(m)
    cases = [("reference", x),
             ("beam on the axis", on_axis(x, m)),
             ("first rotor at rest", turns(x, m, [0] + full[1:])),
             ("second rotor at rest", turns(x, m, [full[0], 0] + full[2:])),
             ("equal rates", turns(x, m, [full[0]] * m)),
             ("rates in the ratios 1, -2, 3", turns(x, m, [mp.mpf("0.05"), mp.mpf("-0.10"), mp.mpf("0.15")][:m])),
             ("identical catalogue wedges, tilted faces toward the screen", catalogue(m, "bbb")),
             ("the same, first wedge turned round", catalogue(m, "abb")),
             ("the same, beam on the axis", on_axis(catalogue(m, "bbb"), m))]
    if m == 3:
        cases.insert(4, ("third rotor at rest", turns(x, m, full[:2] + [0])))
    count = {2: 17, 3: 23}[m]
    even = [mp.mpf(k) for k in range(count)]
    uneven = [k + mp.sin(mp.mpf(7 * k) / 3) / 3 for k in even]
    print(f"{m} prisms, {count} exposures. Rank of the derivative of the positions in the {6 * m + 6} unknowns")
    for name, y in cases:
        print("  %-60s consecutive: %s" % (name, rank(y, m, even)), flush=True)
        print("  %-60s unequal:     %s" % ("", rank(y, m, uneven)), flush=True)


def spot(x, m, t):
    return [s[0, 0] for s in jets.path(x, m, 1, NUM, t0=t)]


def turned(x, m, angle):
    """Slopes at time zero turned by the given angle, the same for every prism."""
    y = list(x)
    c, s = mp.cos(angle), mp.sin(angle)
    for k in range(m, 5 * m, 2):
        y[k], y[k + 1] = c * x[k] - s * x[k + 1], s * x[k] + c * x[k + 1]
    return y


def gap(x, y, m, times):
    return max(abs(a - b) for t in times for a, b in zip(spot(x, m, t), spot(y, m, t)))


def alias():
    m, x = 3, base(3)
    faster = [v + 2 * mp.pi for v in x[:m]] + x[m:]
    grid = [mp.mpf(k) for k in range(13)]
    shifted = [t + mp.mpf(1) / 2 for t in grid]
    print("one extra turn per exposure for every rotor, exposures 0 to 12: largest difference %s" % mp.nstr(gap(x, faster, m, grid), 3))
    print("   exposures 0.5 to 12.5, same slopes at time zero:            %s" % mp.nstr(gap(x, faster, m, shifted), 3))
    print("   exposures 0.5 to 12.5, slopes at time zero turned by -pi:   %s" % mp.nstr(gap(x, turned(faster, m, -mp.pi), m, shifted), 3))
    for p, q in ((3, 10), (1, 2), (217, 1000)):
        many = [v + 2 * mp.pi * q for v in x[:m]] + x[m:]
        print("twelve exposures 0 to 11 and one at 12 + %d/%d, %d extra turns per exposure: %s" % (p, q, q, mp.nstr(gap(x, many, m, grid[:12] + [12 + mp.mpf(p) / q]), 3)))


if __name__ == "__main__":
    alias() if sys.argv[1] == "alias" else ranks(int(sys.argv[2]))

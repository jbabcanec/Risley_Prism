"""Interval checks for the proof in unknown_times.md, at the reference setup x_0.

    python -B check_times.py spot      the only new computed step that the proof uses
    python -B check_times.py 23        not used by the proof: a consequence tested at 23 unequal times
    python -B check_times.py 22        not used by the proof: the same matrix at 22 unequal times

spot   At the configuration of time 0 the 2 x 3 matrix of derivatives of the spot in the three
       prism angles has rank two.

23,22  Unknown times. Fix the clock by holding the first rate and the first time. Then 23 numbers
       of the setup and m - 1 times are free, 22 + m in all, against 2m readings. The script
       certifies that the 2m x (22 + m) matrix of derivatives has full column rank.

Everything is interval arithmetic at 300 bits, with the forward derivatives of certify_rank.py in
audit_2026_12_29. Lengths are in thicknesses, times in units in which the rates of x_0 are 0.065,
-0.095 and 0.035 turns. The coordinates of x_0 and the times are read as exact numbers.
"""
import sys
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "audit_2026_12_29"))
sys.path.insert(0, str(HERE.parent / "units_2026_12_30"))

import mpmath as mp                                       # noqa: E402
from mpmath import iv                                     # noqa: E402

import certify_rank as c                                  # noqa: E402
from certificates import SETUP, number                    # noqa: E402

# whole numbers plus unequal dyadic offsets, so that they are exact in binary
OFFSET = [0, 19, 45, 7, 58, 31, 12, 50, 26, 61, 3, 38, 22, 55, 14, 41, 29, 9, 47, 35, 17, 60, 24]
TIMES = [k + Q(o, 128) for k, o in enumerate(OFFSET)]


def variable(i):
    g = [c.ZERO] * c.NP
    g[i] = iv.mpf(1)
    return c.D(number(SETUP[i]), g)


def prepare():
    c.H, c.L0, c.S = [1, 1, 1], 2, 1
    return [variable(i) for i in range(c.NP)]


def turn(x, g, j):
    """Derivative in the angle of prism j: both slope vectors of that prism turn together."""
    total = c.ZERO
    for base in (3 + 2 * j, 9 + 2 * j):
        total = total - x[base + 1].v * g[base] + x[base].v * g[base + 1]
    return total


def lower(a):
    lo, hi = mp.mpf(a.a), mp.mpf(a.b)
    return lo if lo > 0 else (-hi if hi < 0 else mp.mpf(0))


def spot():
    x = prepare()
    y = c.spot(x, 0)
    A = [[turn(x, y[r].g, j) for j in range(3)] for r in range(2)]
    best = mp.mpf(0)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        low = lower(A[0][a] * A[1][b] - A[0][b] * A[1][a])
        best = max(best, low)
        print(f"   prisms {a + 1} and {b + 1}: 2 x 2 determinant at least {mp.nstr(low, 5)} in absolute value")
    if best <= 0:
        raise SystemExit("FAIL: no determinant is certified nonzero")
    print("PASS: the spot moves in two independent directions with the prism angles at the configuration of time 0.")


def full_rank(m):
    x = prepare()
    times = TIMES[:m]
    rows = []
    for i, t in enumerate(times):
        y = c.spot(x, float(t))                           # the float is exact, see TIMES
        assert Q(float(t)) == t
        for r in range(2):
            g = y[r].g
            speed = c.ZERO
            for j in range(3):
                speed = speed + 2 * iv.pi * x[j].v * turn(x, g, j)
            # setup columns without the first rate, then one column for each time but the first
            rows.append(g[1:] + [speed if k == i else c.ZERO for k in range(1, m)])
    n = len(rows[0])
    print(f"   {m} unequal times: " + ", ".join(str(float(t)) for t in times))
    print(f"   all strict ray tests certified at these times; matrix {len(rows)} x {n}")
    Am = mp.matrix([[c.mid(e) for e in row] for row in rows])
    scale = [mp.sqrt(sum(Am[i, j] ** 2 for i in range(Am.rows))) for j in range(n)]
    for i in range(Am.rows):
        for j in range(n):
            Am[i, j] /= scale[j]
    U, sv, _ = mp.svd_r(Am, full_matrices=True)
    sv = sorted((abs(v) for v in sv), reverse=True)
    print(f"   columns scaled to length one: largest singular value {mp.nstr(sv[0], 4)}, smallest {mp.nstr(sv[n - 1], 4)}")
    keep = list(range(Am.rows))
    while len(keep) > n:                                  # leave out the row that matters least
        weight = [sum(abs(U[i, k]) ** 2 for k in range(n, Am.rows)) for i in keep]
        keep.pop(max(range(len(keep)), key=lambda i: weight[i]))
    A = mp.matrix([[Am[i, j] for j in range(n)] for i in keep])
    R = mp.inverse(A)
    worst = mp.mpf(0)
    for i in range(n):
        Ri = [iv.mpf(R[i, k]) for k in range(n)]
        total = iv.mpf(0)
        for j in range(n):
            acc = iv.mpf(1 if i == j else 0)
            for k in range(n):
                acc = acc - Ri[k] * (rows[keep[k]][j] / iv.mpf(scale[j]))
            total = total + abs(acc)
        worst = max(worst, mp.mpf(total.b))
    print(f"   certified bound on ||I - R A||_inf: {mp.nstr(worst, 4)}")
    if worst >= 1:
        raise SystemExit("FAIL: bound not below one")
    print(f"PASS: rank {n} = 22 + {m} with unknown times at x_0.")


if __name__ == "__main__":
    what = sys.argv[1]
    print(f"check_times.py {what}: interval arithmetic, 300 bits")
    spot() if what == "spot" else full_rank(int(what))

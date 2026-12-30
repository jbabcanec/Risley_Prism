"""Target I: independent exact cross-check of the violating measure.

A second, independent algorithm for mu(Kmax, K) = measure of
{N in [-7/2, 7/2]^2 : dist(d . N, 20 Z) <= 20/K for some 0 < |d|_1 <= 2 Kmax}.

Method: vertical slab integration on the FULL box (no symmetry reduction,
no polygon clipping).  In y = K N / 20 coordinates the strips are
|d . y - K j| <= 1 and the box is [-R, R]^2, R = 7K/40.  For fixed y1 the
bad set in y2 is a finite union of intervals whose endpoints are affine in
y1.  Between two consecutive event abscissae (pairwise crossings of all
endpoint lines, crossings with y2 = +-R, vertical band edges, +-R) the
order of all clipped endpoints is fixed, so the union length is affine in
y1 and its integral over the slab is (width) x (length at the midpoint).
All arithmetic is exact (Fraction).  Feasible for small Kmax only.
"""
from fractions import Fraction
from itertools import combinations
import sys


def dirs(kmax):
    out = []
    for d1 in range(-2 * kmax, 2 * kmax + 1):
        for d2 in range(-2 * kmax, 2 * kmax + 1):
            if 0 < abs(d1) + abs(d2) <= 2 * kmax and (d1 > 0 or (d1 == 0 and d2 > 0)):
                out.append((d1, d2))
    return out


def strips(kmax, K):
    R = Fraction(7 * K, 40)
    S = []
    for d1, d2 in dirs(kmax):
        umax = (abs(d1) + abs(d2)) * R
        j = 0
        js = [jj for jj in range(-int(umax // K) - 2, int(umax // K) + 3)
              if K * jj - 1 <= umax and K * jj + 1 >= -umax]
        for jj in js:
            S.append((d1, d2, K * jj - 1, K * jj + 1))   # lo <= d.y <= hi
    return S, R


def mu(kmax, K):
    S, R = strips(kmax, K)
    # endpoint lines y2 = (c - d1 y1)/d2 for d2 != 0, as (slope, intercept)
    lines = [(Fraction(0), R), (Fraction(0), -R)]
    events = {-R, R}
    for d1, d2, lo, hi in S:
        if d2 == 0:
            for c in (lo, hi):
                x = Fraction(c, d1)
                if -R < x < R:
                    events.add(x)
        else:
            for c in (lo, hi):
                lines.append((Fraction(-d1, d2), Fraction(c, d2)))
    lines = list(set(lines))
    for (m1, b1), (m2, b2) in combinations(lines, 2):
        if m1 != m2:
            x = (b2 - b1) / (m1 - m2)
            if -R < x < R:
                y = m1 * x + b1
                if -R <= y <= R:
                    events.add(x)
    ev = sorted(events)
    total = Fraction(0)
    for a, b in zip(ev[:-1], ev[1:]):
        x = (a + b) / 2
        ivs = []
        full = False
        for d1, d2, lo, hi in S:
            if d2 == 0:
                if lo <= d1 * x <= hi:
                    full = True
                    break
            else:
                e1 = (lo - d1 * x) / d2
                e2 = (hi - d1 * x) / d2
                l, h = min(e1, e2), max(e1, e2)
                l, h = max(l, -R), min(h, R)
                if l < h:
                    ivs.append((l, h))
        if full:
            length = 2 * R
        else:
            ivs.sort()
            length = Fraction(0)
            cur_l = cur_h = None
            for l, h in ivs:
                if cur_h is None or l > cur_h:
                    if cur_h is not None:
                        length += cur_h - cur_l
                    cur_l, cur_h = l, h
                else:
                    cur_h = max(cur_h, h)
            if cur_h is not None:
                length += cur_h - cur_l
        total += (b - a) * length
    return total * Fraction(20, K) ** 2


if __name__ == "__main__":
    cases = [(1, 200), (2, 200), (3, 200), (1, 400), (2, 400), (2, 1600), (3, 400)]
    if len(sys.argv) > 1:
        cases = [tuple(int(v) for v in c.split(":")) for c in sys.argv[1:]]
    for km, K in cases:
        m = mu(km, K)
        print(f"Kmax={km} K={K}: mu_bad = {m}  (~{float(m):.9f})", flush=True)

"""Target I: exact measure of the speed pairs that violate NR(Kmax, delta).

NR(Kmax, delta):  dist(d . N, 20 Z) > delta  for every d in Z^2 with
0 < |d|_1 <= 2 Kmax  (Proposition 2 of B_large_sieve_coefficients.md).
Prior box: N in [-7/2, 7/2]^2.  Standard delta = f_s / K = 20 / K Hz.

Everything below is exact integer / rational arithmetic.  No floating point
number enters any decision or any reported value.

Change of variables y = s N with s the least positive integer making
7s/2, 20s and delta*s integers.  Then the bad strips are |d . y - P j| <= H
with P = 20 s, H = delta s (integers) and the box is [-R, R]^2, R = 7s/2.
Areas scale by 1/s^2.

The good set G = {N in box : NR holds} is invariant under the eight signed
permutations of the coordinates (the set of d is), so
    area(G) = 8 area(G cap T0),  T0 = {0 <= y2 <= y1 <= R}.
G cap T0 is computed exactly as a finite union of disjoint convex polygons:
start from T0 and, for every d, intersect each current polygon with the
open gaps P j + H < d . y < P (j + 1) - H between consecutive strips.
A polygon is stored as the cyclic list of its edge lines (a1, a2, c),
meaning the half plane a1 y1 + a2 y2 <= c, all integers; vertices are
intersections of consecutive lines, kept as homogeneous integer triples
(X, Y, W) with W > 0.  Boundaries have measure zero, so open / closed does
not matter for the measure.

Output: mu(Kmax, delta) = 49 - area_N(G), the exact Lebesgue measure (in
Hz^2) of the violating set inside the prior box, as a fraction, and its
decimal expansion truncated exactly (integer arithmetic) to 6 places.

Usage:  python I_nonresonance_measure.py K 200,400,800,1600 1,2,...,10
        python I_nonresonance_measure.py delta 1/10,1/5,1/4,1/2 1,2,...,9
"""
from fractions import Fraction
from math import gcd
import sys
import time


def directions(kmax):
    """One representative d of each pair +-d with 0 < |d|_1 <= 2 kmax,
    ordered by |d|_1 (small orders remove most area first)."""
    out = []
    for s in range(1, 2 * kmax + 1):
        for d1 in range(0, s + 1):
            d2 = s - d1
            for dd in {(d1, d2), (d1, -d2)}:
                a, b = dd
                if a > 0 or (a == 0 and b > 0):
                    out.append(dd)
    return out


def meet(l1, l2):
    """Intersection of lines a.y = c; homogeneous integers, W > 0."""
    a1, a2, c = l1
    b1, b2, e = l2
    w = a1 * b2 - a2 * b1
    if w == 0:
        return None
    x = c * b2 - a2 * e
    y = a1 * e - c * b1
    if w < 0:
        w, x, y = -w, -x, -y
    g = gcd(gcd(abs(x), abs(y)), w)
    return (x // g, y // g, w // g)


def verts(lines):
    n = len(lines)
    vs = []
    for i in range(n):
        v = meet(lines[i - 1], lines[i])
        if v is None:
            return None
        vs.append(v)
    return vs


def norm(line):
    a1, a2, c = line
    g = gcd(gcd(abs(a1), abs(a2)), abs(c))
    return (a1 // g, a2 // g, c // g)


def clean(lines):
    """Remove consecutive duplicate lines (cyclically)."""
    out = []
    for l in lines:
        if out and norm(out[-1]) == norm(l):
            continue
        out.append(l)
    while len(out) > 1 and norm(out[0]) == norm(out[-1]):
        out.pop()
    return out


def area2(vs):
    """Twice the signed area, exact Fraction."""
    s = Fraction(0)
    n = len(vs)
    for i in range(n):
        x0, y0, w0 = vs[i]
        x1, y1, w1 = vs[(i + 1) % n]
        s += Fraction(x0 * y1 - x1 * y0, w0 * w1)
    return s


def clip(lines, h):
    """Intersect convex polygon (edge lines, CCW) with half plane h."""
    vs = verts(lines)
    if vs is None:
        return None
    a1, a2, c = h
    val = [a1 * x + a2 * y - c * w for (x, y, w) in vs]
    if all(v <= 0 for v in val):
        return lines
    if all(v >= 0 for v in val):
        return None
    n = len(lines)
    out = []
    # edge i runs from vertex i (= L[i-1] ^ L[i]) to vertex i+1 (= L[i] ^ L[i+1])
    for i in range(n):
        vin = val[i] <= 0
        vout_next = val[(i + 1) % n] <= 0
        if vin and vout_next:
            out.append(lines[i])
        elif vin and not vout_next:
            out.append(lines[i])
            out.append(h)
        elif (not vin) and vout_next:
            out.append(lines[i])
        # both outside: drop the edge
    out = clean(out)
    if len(out) < 3:
        return None
    vs2 = verts(out)
    if vs2 is None:
        return None
    if area2(vs2) <= 0:
        return None
    return out


def refine(polys, d, P, H):
    """Keep the parts of each polygon in the open gaps between the strips
    |d.y - P j| <= H (P = period, H = half width, integers)."""
    d1, d2 = d
    new = []
    for lines in polys:
        vs = verts(lines)
        # strips j meeting the polygon: P j - H <= u_max and P j + H >= u_min
        f = [((d1 * x + d2 * y) + H * w) // (P * w) for (x, y, w) in vs]
        cc = [-((H * w - (d1 * x + d2 * y)) // (P * w)) for (x, y, w) in vs]
        jlo, jhi = min(cc), max(f)
        if jlo > jhi:
            new.append(lines)          # polygon inside one gap
            continue
        for j in range(jlo - 1, jhi + 1):
            # gap between strip j and strip j+1: P j + H <= d.y <= P (j+1) - H
            p = clip(lines, (-d1, -d2, -(P * j + H)))
            if p is None:
                continue
            p = clip(p, (d1, d2, P * (j + 1) - H))
            if p is None:
                continue
            new.append(p)
    return new


def scale(delta):
    """Smallest s > 0 with 7s/2, 20s, delta*s integers."""
    delta = Fraction(delta)
    q = delta.denominator
    s = 2 * q // gcd(2, q)
    return s


def good_area_T0_delta(kmax, delta):
    delta = Fraction(delta)
    assert 0 < delta < 10
    s = scale(delta)
    R, P, H = Fraction(7 * s, 2), 20 * s, delta * s
    assert R.denominator == 1 and H.denominator == 1
    R, H = int(R), int(H)
    T0 = [(0, -1, 0), (1, 0, R), (-1, 1, 0)]   # y2 >= 0, y1 <= R, y2 <= y1
    polys = [T0]
    for d in directions(kmax):
        polys = refine(polys, d, P, H)
        if not polys:
            break
    a = sum((area2(verts(p)) for p in polys), Fraction(0)) / 2
    return a / (s * s), len(polys)


def mu_delta(kmax, delta):
    a_N, ncell = good_area_T0_delta(kmax, delta)
    good = 8 * a_N
    return 49 - good, good, ncell


def mu(kmax, K):
    return mu_delta(kmax, Fraction(20, K))


def self_checks():
    # Kmax = 1 closed form: mu = 56 delta - 16 delta^2 (proved in the note)
    for K in (200, 400, 800, 1600):
        dl = Fraction(20, K)
        m, _, _ = mu(1, K)
        assert m == 56 * dl - 16 * dl * dl, (K, m)
    # instance of note B: N = (2.3, -1.7): delta = 1/2 at Kmax 3, 1/10 at Kmax 4
    N = (Fraction(23, 10), Fraction(-17, 10))
    def sep(kmax):
        best = None
        for d in directions(kmax):
            u = d[0] * N[0] + d[1] * N[1]
            r = u - 20 * round(u / 20)
            r = abs(r)
            best = r if best is None else min(best, r)
        return best
    assert sep(3) == Fraction(1, 2) and sep(4) == Fraction(1, 10)
    print("self checks passed: Kmax=1 closed form at K=200,400,800,1600;"
          " instance N=(2.3,-1.7) separations 1/2 (Kmax 3), 1/10 (Kmax 4)")


def dec(x, places=6):
    """Exact decimal truncation of a nonnegative Fraction (no floats)."""
    x = Fraction(x)
    n = (x.numerator * 10 ** places) // x.denominator
    ip, fp = divmod(n, 10 ** places)
    return f"{ip}.{fp:0{places}d}"


if __name__ == "__main__":
    self_checks()
    mode = sys.argv[1] if len(sys.argv) > 1 else "K"
    vals = sys.argv[2].split(",") if len(sys.argv) > 2 else ["200"]
    kms = [int(a) for a in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(1, 11))
    for v in vals:
        delta = Fraction(20, int(v)) if mode == "K" else Fraction(v)
        for km in kms:
            t0 = time.time()
            m, good, ncell = mu_delta(km, delta)
            tag = f"K={int(v):5d} " if mode == "K" else ""
            print(f"{tag}Kmax={km:2d} delta={delta} Hz  mu_bad={m}  "
                  f"~ {dec(m)} Hz^2  ({dec(100 * m / 49, 3)}% of 49)  "
                  f"cells(T0)={ncell}  [{time.time() - t0:.1f}s]", flush=True)

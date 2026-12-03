"""Target I: exact first-order coefficient and two-sided bounds for the
violating measure mu(Kmax, delta), delta = 20/K, prior box [-7/2, 7/2]^2.

Exact rational arithmetic only.

For a primitive direction d0 = (a, b) (one of +-d0) the violating set of
the multiples k d0, 1 <= k <= kmax(d0) = floor(2 Kmax / |d0|_1), is
{N : d0 . N in W}, W = union over k, j of [20j/k - delta/k, 20j/k + delta/k].
Reduced centres c = 20 j / k (j/k in lowest terms) carry half width
delta / k (the nested wider copies with the same centre are contained).
The area density of u = d0 . N on the box is the trapezoid
    l(u) = |[-A, A] cap [u - B, u + B]| / (|a| |b|),  A = 7|a|/2, B = 7|b|/2
(and 7/|b| on |u| <= 7|b|/2 if a = 0).  Then
    U(delta)  = sum_{d0} integral_W l(u) du          (exact; mu <= U),
    c1        = sum_{d0} sum_{centres c} (2/k) l(c)  (U = c1 delta + O(delta^2)),
    P2        = sum over pairs of reduced strips of different directions
                whose overlap parallelogram can meet the box of
                4 / (k k' |det(d0, d0')|),
and for delta < 5/Kmax:  U - P2 delta^2 <= mu <= U  (Bonferroni).
"""
from fractions import Fraction
from math import gcd, floor
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("meas", os.path.join(HERE, "I_nonresonance_measure.py"))
meas = importlib.util.module_from_spec(spec)
spec.loader.exec_module(meas)

R = Fraction(7, 2)


def prim_dirs(kmax):
    out = []
    for d in meas.directions(kmax):
        if gcd(abs(d[0]), abs(d[1])) == 1:
            out.append(d)
    return out


def density(d0):
    a, b = abs(d0[0]), abs(d0[1])
    if a == 0 or b == 0:
        m = a + b
        h = 2 * R / m
        top = R * m
        return lambda u: h if abs(u) <= top else Fraction(0)
    A, B = R * a, R * b
    lo, hi = min(A, B), max(A, B)

    def l(u):
        u = abs(u)
        if u <= hi - lo:
            v = 2 * lo
        elif u <= hi + lo:
            v = hi + lo - u
        else:
            v = Fraction(0)
        return v / (a * b)
    return l


def kinks(d0):
    a, b = abs(d0[0]), abs(d0[1])
    A, B = R * a, R * b
    ks = {A + B, -(A + B), abs(A - B), -abs(A - B), Fraction(0)}
    return sorted(ks)


def integrate(l, lo, hi, kk):
    """Exact integral of the piecewise linear l on [lo, hi]; kk = kinks."""
    pts = [lo] + [k for k in kk if lo < k < hi] + [hi]
    s = Fraction(0)
    for x0, x1 in zip(pts[:-1], pts[1:]):
        s += (x1 - x0) * (l(x0) + l(x1)) / 2
    return s


def centres(d0, kmax):
    km = (2 * kmax) // (abs(d0[0]) + abs(d0[1]))
    top = R * (abs(d0[0]) + abs(d0[1]))
    out = {}
    for k in range(1, km + 1):
        jmax = int(floor(top * k / 20)) + 1
        for j in range(-jmax, jmax + 1):
            if gcd(abs(j), k) != 1 and not (j == 0 and k == 1):
                continue
            if j == 0 and k != 1:
                continue
            c = Fraction(20 * j, k)
            if abs(c) <= top + 1:
                out[c] = k
    return out   # centre -> reduced denominator


def U_and_c1(kmax, delta):
    U = Fraction(0)
    c1 = Fraction(0)
    for d0 in prim_dirs(kmax):
        l = density(d0)
        kk = kinks(d0)
        cs = centres(d0, kmax)
        # exact 1-D union of the intervals
        ivs = sorted((c - delta / k, c + delta / k) for c, k in cs.items())
        merged = []
        for lo, hi in ivs:
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        top = R * (abs(d0[0]) + abs(d0[1]))
        for lo, hi in merged:
            lo, hi = max(lo, -top), min(hi, top)
            if lo < hi:
                U += integrate(l, lo, hi, kk)
        for c, k in cs.items():
            c1 += Fraction(2, k) * l(c)
    return U, c1


def P2(kmax, delta_max):
    strips = []
    for d0 in prim_dirs(kmax):
        for c, k in centres(d0, kmax).items():
            strips.append((d0, c, k))
    tot = Fraction(0)
    n = len(strips)
    for i in range(n):
        d, c, k = strips[i]
        for i2 in range(i + 1, n):
            e, c2, k2 = strips[i2]
            det = d[0] * e[1] - d[1] * e[0]
            if det == 0:
                continue
            # centre-line intersection p: d.p = c, e.p = c2
            p1 = Fraction(c * e[1] - d[1] * c2, det)
            p2 = Fraction(d[0] * c2 - c * e[0], det)
            h, h2 = delta_max / k, delta_max / k2
            rho = (h * max(abs(e[0]), abs(e[1])) + h2 * max(abs(d[0]), abs(d[1]))) / abs(det)
            if max(abs(p1), abs(p2)) <= R + rho:
                tot += Fraction(4, k * k2 * abs(det))
    return tot


def c1_nonaliased(kmax):
    """j = 0 part of c1: 14 * sum over primitive d0 (mod +-) of 1/|d0|_inf."""
    return sum((Fraction(14, max(abs(d[0]), abs(d[1]))) for d in prim_dirs(kmax)), Fraction(0))


if __name__ == "__main__":
    print("c1(Kmax) exact, with its non-aliased part 14 sum 1/|d0|_inf:")
    for km in range(1, 11):
        _, c1 = U_and_c1(km, Fraction(1, 10**9))
        c10 = c1_nonaliased(km)
        print(f"  Kmax={km:2d}: c1 = {c1}  (~{meas.dec(c1, 4)});  non-aliased part {c10} (~{meas.dec(c10, 4)})")
    kms = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(1, 7))
    Ks = [200, 400, 800, 1600, 3200, 6400]
    for km in kms:
        _, c1 = U_and_c1(km, Fraction(1, 10**9))
        p2 = P2(km, Fraction(1, 10))
        print(f"Kmax={km}: c1 = {c1};  P2(delta<=1/10) = {p2} (~{meas.dec(p2, 4)})")
        for K in Ks:
            dl = Fraction(20, K)
            U, _ = U_and_c1(km, dl)
            # identity U = c1 delta - 2 delta^2 for delta < min(1/2, 5/Kmax)
            assert U == c1 * dl - 2 * dl * dl, (km, K)
            m, _, _ = meas.mu(km, K)
            lower = U - p2 * dl * dl
            assert lower <= m <= U
            print(f"   K={K:5d} delta={str(dl):6s} mu={meas.dec(m)}  c1*delta-2delta^2={meas.dec(U)}  "
                  f"lower={meas.dec(lower) if lower >= 0 else '-' + meas.dec(-lower)}  mu/delta={meas.dec(m / dl, 4)}")
    # Kmax = 1, 2: exact quadratics mu = c1 delta - c2 delta^2 (proved in the note)
    for km, c1x, c2x, dls in ((1, Fraction(56), Fraction(16), (Fraction(7, 4), Fraction(1), Fraction(1, 2))),
                              (2, Fraction(308, 3), Fraction(56), (Fraction(7, 12), Fraction(1, 2), Fraction(1, 4)))):
        _, c1 = U_and_c1(km, Fraction(1, 10**9))
        assert c1 == c1x == c1_nonaliased(km), (km, c1)
        for dl in list(dls) + [Fraction(20, K) for K in (200, 400, 800, 1600, 3200, 6400)]:
            m, _, _ = meas.mu_delta(km, dl)
            assert m == c1x * dl - c2x * dl * dl, (km, dl, m)
    print("exact quadratics confirmed: Kmax=1: 56 d - 16 d^2 (d <= 7/4 checked at 7/4, 1, 1/2 and 20/K);"
          " Kmax=2: (308/3) d - 56 d^2 (d <= 7/12 checked at 7/12, 1/2, 1/4 and 20/K)")
    # the instance of note B is exactly resonant of order 40: 17*2.3 + 23*(-1.7) = 0
    N = (Fraction(23, 10), Fraction(-17, 10))
    assert 17 * N[0] + 23 * N[1] == 0
    print("instance N = (2.3, -1.7): 17 N1 + 23 N2 = 0 exactly (resonance of order 40)")

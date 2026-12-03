"""Target I: the largest achievable separation delta*(Kmax), exactly.

delta(N) = min over 0 < |d|_1 <= 2 Kmax of dist(d . N, 20 Z)   (Hz),
delta*(Kmax) = max over N in [-7/2, 7/2]^2 of delta(N).

NR(Kmax, 20/K) is satisfiable in the prior iff delta*(Kmax) > 20/K.
Pigeonhole: L = 2 Kmax^2 + 2 Kmax + 1 distinct lines m . N (|m|_1 <= Kmax)
on the circle of length 20 have some gap <= 20/L, so delta* <= 20/L.

Method (exact rational arithmetic only):
1. Exact bisection on rationals for a level delta0 < delta* at which the good
   set G(delta0) cap T0 is a nonempty union of few convex cells (cell
   algorithm of I_nonresonance_measure.py).  delta is invariant under the
   eight signed permutations, so max over the box = max over T0.
2. On each cell P every d . N stays inside one gap (20 j_d + delta0,
   20 (j_d + 1) - delta0), so on cl(P)
       dist(d . N, 20 Z) = min(d . N - 20 j_d, 20 (j_d + 1) - d . N),
   and max over cl(P) of delta is a linear program in (N1, N2, t):
   maximise t subject to t <= those affine functions and N in cl(P).
   Solved by an exact Fraction simplex (Bland's rule) started at the
   vertex centroid of P, which is strictly feasible.
3. Points outside G(delta0) have delta <= delta0 < the cell optima, so
   delta* = max over cells.  The optimum N* is rechecked directly:
   delta(N*) computed from the definition equals the LP value.
"""
from fractions import Fraction
from math import gcd
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("meas", os.path.join(HERE, "I_nonresonance_measure.py"))
meas = importlib.util.module_from_spec(spec)
spec.loader.exec_module(meas)


def cells(kmax, delta):
    """Cells of G(delta) cap T0 in N coordinates: list of vertex lists and
    edge half planes (e1, e2, f) meaning e . N <= f."""
    delta = Fraction(delta)
    s = meas.scale(delta)
    R, P, H = Fraction(7 * s, 2), 20 * s, delta * s
    R, H = int(R), int(H)
    polys = [[(0, -1, 0), (1, 0, R), (-1, 1, 0)]]
    for d in meas.directions(kmax):
        polys = meas.refine(polys, d, P, H)
        if not polys:
            break
    out = []
    for lines in polys:
        vs = [(Fraction(x, w * s), Fraction(y, w * s)) for (x, y, w) in meas.verts(lines)]
        hs = [(a1, a2, Fraction(c, s)) for (a1, a2, c) in lines]
        out.append((vs, hs))
    return out


def dist20(u):
    r = u - 20 * ((u + 10) // 20)
    return abs(r) if abs(r) <= 10 else 20 - abs(r)


def delta_of(N, kmax):
    best = None
    arg = None
    for d in meas.directions(kmax):
        v = dist20(d[0] * N[0] + d[1] * N[1])
        if best is None or v < best:
            best, arg = v, d
    return best, arg


def simplex_max(G, h, c):
    """Maximise c.w subject to G w <= h, w >= 0, with h >= 0 (slack basis
    feasible).  Exact Fractions, Bland's rule.  Returns (value, w)."""
    m, n = len(G), len(c)
    T = [list(G[i]) + [Fraction(int(i == k)) for k in range(m)] + [h[i]] for i in range(m)]
    z = [-ci for ci in c] + [Fraction(0)] * m + [Fraction(0)]
    basis = [n + i for i in range(m)]
    while True:
        enter = None
        for j in range(n + m):
            if z[j] < 0:
                enter = j
                break
        if enter is None:
            break
        best, leave = None, None
        for i in range(m):
            if T[i][enter] > 0:
                r = T[i][-1] / T[i][enter]
                if best is None or r < best or (r == best and basis[i] < basis[leave]):
                    best, leave = r, i
        if leave is None:
            raise RuntimeError("unbounded")
        piv = T[leave][enter]
        T[leave] = [v / piv for v in T[leave]]
        for i in range(m):
            if i != leave and T[i][enter] != 0:
                f = T[i][enter]
                T[i] = [a - f * b for a, b in zip(T[i], T[leave])]
        if z[enter] != 0:
            f = z[enter]
            z = [a - f * b for a, b in zip(z, T[leave])]
        basis[leave] = enter
    w = [Fraction(0)] * (n + m)
    for i, b in enumerate(basis):
        w[b] = T[i][-1]
    return z[-1], w[:n]


def cell_max(vs, hs, kmax, delta0):
    N0 = (sum(v[0] for v in vs) / len(vs), sum(v[1] for v in vs) / len(vs))
    # affine pieces l(N) = alpha . N + beta with t <= l
    pieces = []
    for d in meas.directions(kmax):
        u0 = d[0] * N0[0] + d[1] * N0[1]
        j = (u0 // 20)
        pieces.append(((d[0], d[1]), -20 * j))            # d.N - 20 j
        pieces.append(((-d[0], -d[1]), 20 * (j + 1)))     # 20 (j+1) - d.N
    # prune: upper bound UB = min over pieces of max over vertices
    def val(p, v):
        return p[0][0] * v[0] + p[0][1] * v[1] + p[1]
    UB = min(max(val(p, v) for v in vs) for p in pieces)
    act = [p for p in pieces if min(val(p, v) for v in vs) < UB]
    # constraints in z = (N1, N2, t):  t - alpha.N <= beta ;  e.N <= f
    rows, rhs = [], []
    for (al, be) in act:
        rows.append((-al[0], -al[1], 1)); rhs.append(be)
    for (e1, e2, f) in hs:
        rows.append((e1, e2, 0)); rhs.append(f)
    # shift z = z0 + w, z0 = (N0, 0); split free w into w+ - w- (t part too)
    z0 = (N0[0], N0[1], Fraction(0))
    G, h = [], []
    for r, b in zip(rows, rhs):
        slack = b - (r[0] * z0[0] + r[1] * z0[1] + r[2] * z0[2])
        assert slack > 0
        G.append([Fraction(r[0]), Fraction(r[1]), Fraction(r[2]),
                  Fraction(-r[0]), Fraction(-r[1]), Fraction(-r[2])])
        h.append(slack)
    c = [Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(-1)]
    val_opt, w = simplex_max(G, h, c)
    N = (N0[0] + w[0] - w[3], N0[1] + w[1] - w[4])
    t = w[2] - w[5]
    assert t == val_opt
    return t, N


def is_nonempty(kmax, delta):
    return len(cells(kmax, delta)) > 0


def delta_star(kmax, max_cells=60):
    L = 2 * kmax * kmax + 2 * kmax + 1
    hi = Fraction(20, L)                 # pigeonhole: G(hi) is empty
    assert not is_nonempty(kmax, hi)
    lo = Fraction(0)
    # exact bisection until G(lo) nonempty with few cells
    mid = hi / 2
    while True:
        cs = cells(kmax, mid)
        if cs and len(cs) <= max_cells:
            lo = mid
            break
        if cs:
            lo = mid
        else:
            hi = mid
        # keep denominators small: round mid to a fraction with denominator 2^k * 10
        mid = (lo + hi) / 2
    best, bestN = None, None
    for vs, hs in cs:
        t, N = cell_max(vs, hs, kmax, lo)
        if best is None or t > best:
            best, bestN = t, N
    # direct recheck at the maximiser
    dN, arg = delta_of(bestN, kmax)
    assert dN == best, (dN, best)
    assert best > lo
    return best, bestN, arg, lo, len(cs), Fraction(20, L)


def lee_code_check(rmax=40):
    """Lemma (perfect Lee code, Golomb-Welch): phi(m) = (r+1) m1 + r m2 mod L,
    L = 2r^2 + 2r + 1, is a bijection from {|m|_1 <= r} onto Z/L.  Exact check."""
    for r in range(1, rmax + 1):
        L = 2 * r * r + 2 * r + 1
        img = set()
        for m1 in range(-r, r + 1):
            for m2 in range(-(r - abs(m1)), r - abs(m1) + 1):
                img.add(((r + 1) * m1 + r * m2) % L)
        assert len(img) == L, r
    print(f"perfect Lee code bijection checked exactly for r = 1..{rmax}")


if __name__ == "__main__":
    lee_code_check()
    kms = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(1, 11))
    for km in kms:
        ds, N, arg, lo, nc, pig = delta_star(km)
        Kmin = 20 / ds
        if km >= 3:
            L = 2 * km * km + 2 * km + 1
            assert ds == Fraction(20, L)
            Nst = (Fraction(20 * (km + 1), L), Fraction(20 * km, L))
            assert delta_of(Nst, km)[0] == Fraction(20, L) and max(Nst) <= Fraction(7, 2)
        print(f"Kmax={km:2d}: delta* = {ds} Hz (~{meas.dec(ds, 5)}), attained at N* = ({N[0]}, {N[1]}) "
              f"[binding d = {arg}];  pigeonhole 20/L = {pig} (~{meas.dec(pig, 5)});  "
              f"NR(Kmax, 20/K) satisfiable iff K > 20/delta* = {Kmin} (~{meas.dec(Kmin, 2)})  "
              f"[cells at delta0={lo}: {nc}]", flush=True)
    print("good measure 49 - mu (speed pairs in the prior with delta(N) > 20/K), exact:")
    for K in (200, 1600):
        for km in range(1, 11):
            m, good, _ = meas.mu(km, K)
            print(f"  K={K:5d} Kmax={km:2d}: good = {meas.dec(good)} Hz^2 ({meas.dec(100 * good / 49, 3)}% of 49)")

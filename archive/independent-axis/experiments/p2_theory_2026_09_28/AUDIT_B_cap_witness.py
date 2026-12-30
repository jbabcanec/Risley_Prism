"""Audit of note B: are the pigeonhole caps of Proposition 1 attained?

Proposition 1(b) gives a NECESSARY cap (Kmax <= 9 for P = 2, Kmax <= 4 for
P = 3 at K = 200). This script looks for one explicit rational witness N in
the prior box |N_i| <= 3.5 with delta > f_s/K = 1/10 Hz at the cap, using
exact integer arithmetic on a rational grid (numpy int64, no floats), and
then re-verifies the witness with Fractions. A witness proves the cap is
attained; failing to find one on a grid proves nothing. Only the witness is
reported; no counts.

Run: python experiments/p2_theory_2026_09_28/AUDIT_B_cap_witness.py
"""
from fractions import Fraction as Fr
from itertools import product
import numpy as np


def half_ball(P, B):
    """Nonzero d with |d|_1 <= B, one of each pair +-d."""
    out = []
    for d in product(range(-B, B + 1), repeat=P):
        if 0 < sum(map(abs, d)) <= B and d > tuple(-x for x in d):
            out.append(d)
    return np.array(out, dtype=np.int64)


def search(P, Kmax, den):
    """Grid N = n/den Hz, 0 <= n_P <= ... <= n_1 <= 3.5 den (delta is invariant
    under coordinate sign flips and permutations). Lines in units of 1/den Hz,
    f_s = 20 den units; need dist > den/10 units."""
    D = half_ball(P, 2 * Kmax)
    FSU = 20 * den
    thr = den // 10                       # dist must be > thr units (den multiple of 10)
    top = int(Fr(7, 2) * den)
    first = np.arange(top, -1, -1, dtype=np.int64)   # try large speeds first
    for n1 in first:
        rest = [np.arange(0, n1 + 1, dtype=np.int64)] * (P - 1)
        grids = np.meshgrid(*rest, indexing='ij') if P > 1 else []
        pts = [np.full(grids[0].size if P > 1 else 1, n1, dtype=np.int64)]
        pts += [g.ravel() for g in grids]
        Pm = np.stack(pts)                                # P x G
        if P == 3:
            keep = Pm[2] <= Pm[1]
            Pm = Pm[:, keep]
        v = np.mod(D @ Pm, FSU)
        dist = np.minimum(v, FSU - v).min(axis=0)
        ok = np.nonzero(dist > thr)[0]
        if ok.size:
            return tuple(Fr(int(x), den) for x in Pm[:, ok[0]])
    return None


def verify(N, Kmax):
    P = len(N)
    def dist(f):
        f %= 20
        return min(f, 20 - f)
    lines = [sum(m[i] * N[i] for i in range(P))
             for m in product(range(-Kmax, Kmax + 1), repeat=P) if sum(map(abs, m)) <= Kmax]
    red = sorted(f % 20 for f in lines)
    gaps = [red[i + 1] - red[i] for i in range(len(red) - 1)] + [red[0] + 20 - red[-1]]
    return len(lines), min(gaps)


if __name__ == '__main__':
    for P, Kmax, den in ((2, 9, 100), (2, 9, 200), (3, 4, 50), (3, 4, 100)):
        w = search(P, Kmax, den)
        if w is None:
            print(f"P = {P}, Kmax = {Kmax}: no witness on the 1/{den} Hz grid "
                  "(proves nothing)")
            continue
        L, delta = verify(w, Kmax)
        assert delta > Fr(1, 10)
        print(f"P = {P}, Kmax = {Kmax}: witness N = {[str(x) for x in w]} Hz, "
              f"L = {L} lines, delta = {delta} Hz > 1/10 (exact); "
              f"sigma_min^2 >= {200 - 20 / delta}")
        break_next = True

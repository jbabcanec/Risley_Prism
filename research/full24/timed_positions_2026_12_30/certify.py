"""Interval certificates for the note timed_positions.md. m is the number of prisms, 2 or 3.

    python -B certify.py taylor m     the 6m + 6 Taylor numbers of the spot at time zero have a
                                      derivative of full rank at the reference setup
    python -B certify.py pair m       two different setups with the same Taylor numbers, both regular
    python -B certify.py example m    two different setups with the same positions at the exposures
                                      0, 1, ..., 3m + 2 at ordinary rates, both regular
    python -B certify.py rank m       17 (m = 2) or 23 (m = 3) consecutive exposures: rank J = 6m + 6
                                      and rank [J, TJ] = 11m + 12 at the reference setup

Interval arithmetic of mpmath at 300 bits with outward rounding. Setups are read as exact fractions.
Every strict ray test is certified along the way. A square matrix A is shown to be nonsingular by an
approximate inverse R with ||I - R A|| < 1 in the maximum norm, for every matrix in the intervals.
"""
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import mpmath as mp
import numpy as np
from mpmath import iv

import jets
from setups import TURNS, reference

HERE = Path(__file__).resolve().parent
iv.prec = mp.mp.prec = 300


def positive(v, name):
    if not iv.mpf(v).a > 0:
        raise SystemExit(f"FAIL: {name} is not certified positive")


NUM = jets.Numbers(object, iv.sqrt, iv.cos, iv.sin, positive)


def number(q):
    q = Q(q)
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)


def middle(a):
    a = iv.mpf(a)
    return (mp.mpf(a.a) + mp.mpf(a.b)) / 2


def size(a):
    a = iv.mpf(a)
    return max(abs(mp.mpf(a.a)), abs(mp.mpf(a.b)))


def scaled(rows):
    """Rows and columns divided by powers of two that bring their largest entries near one."""
    A = [[iv.mpf(e) for e in row] for row in rows]
    left = [mp.mpf(2) ** -int(mp.floor(mp.log(max(size(e) for e in row), 2))) for row in A]
    A = [[e * l for e in row] for row, l in zip(A, left)]
    right = [mp.mpf(2) ** -int(mp.floor(mp.log(max(size(row[j]) for row in A), 2))) for j in range(len(A[0]))]
    return [[e * r for e, r in zip(row, right)] for row in A], left, right


def nonsingular(A):
    """Approximate inverse of the middle of A and a certified bound on ||I - R A||."""
    n = len(A)
    R = mp.inverse(mp.matrix([[middle(e) for e in row] for row in A]))
    worst = mp.mpf(0)
    for i in range(n):
        Ri = [iv.mpf(R[i, k]) for k in range(n)]
        total = iv.mpf(0)
        for j in range(n):
            entry = iv.mpf(1 if i == j else 0)
            for k in range(n):
                entry = entry - Ri[k] * A[k][j]
            total = total + size(entry)
        worst = max(worst, mp.mpf(total.b))
    return R, worst


def smallest_singular(A):
    M = mp.matrix([[middle(e) for e in row] for row in A])
    s = mp.svd_r(M, compute_uv=False)
    return mp.nstr(max(s), 4), mp.nstr(min(s), 4)


def require(bound, text):
    if not bound < 1:
        raise SystemExit(f"FAIL: {text}")
    print(f"   certified bound on ||I - R A||: {mp.nstr(bound, 4)}")


def taylor(m):
    print(f"Taylor numbers of the spot at time 0, {m} prisms: {3 * m + 3} pairs, {6 * m + 6} unknowns")
    x = [number(q) for q in reference(m)]
    print("   setup: " + ", ".join(str(q) for q in reference(m)))
    A, _, _ = scaled(jets.table(x, m, NUM)[1])
    print("   scaled matrix: largest and smallest singular value", *smallest_singular(A))
    require(nonsingular(A)[1], "the derivative is not certified nonsingular")
    print(f"PASS: the derivative of the first {3 * m + 3} Taylor pairs has rank {6 * m + 6} at the reference setup.")


def pair(m, kind="taylor"):
    data, same = json.loads((HERE / f"{kind}{m}.json").read_text(encoding="utf-8")), kind == "exposures"
    print(f"Two setups of {m} prisms with the same " + (f"positions at the exposures 0 to {3 * m + 2}" if same else f"first {3 * m + 3} Taylor pairs"))
    first = [number(t) for t in data["first"]]
    center = [Q(t) for t in data["second"]]
    goal, rows = jets.table(first, m, NUM, same)
    print("   first setup, exact decimals: " + ", ".join(data["first"]))
    require(nonsingular(scaled(rows)[0])[1], "first setup not certified regular")
    n, radius = len(first), mp.mpf(10) ** -40
    box = [number(c) + iv.mpf([-radius, radius]) for c in center]
    A, left, right = scaled(jets.table(box, m, NUM, same)[1])
    R, bound = nonsingular(A)
    require(bound, "second setup not certified regular")
    values = jets.table([number(c) for c in center], m, NUM, same)[0]
    miss = [(v - g) * l for v, g, l in zip(values, goal, left)]
    # Newton-Krawczyk step in the scaled unknowns: the box is mapped into its own interior
    for i in range(n):
        step = iv.mpf(0)
        for k in range(n):
            step = step + iv.mpf(R[i, k]) * miss[k]
        reach = iv.mpf(size(step)) + iv.mpf(bound) * max(radius / r for r in right)
        if not mp.mpf(reach.b) < radius / right[i]:
            raise SystemExit("FAIL: the step does not map the box into itself")
    glass = 5 * m
    print("   second setup, within 1e-40:  " + ", ".join("%.4f" % float(c) for c in center))
    print("   index of the first prism: %s and %.6f" % (data["first"][glass], float(center[glass])))
    if not abs(center[glass] - Q(data["first"][glass])) > Q(1, 100):
        raise SystemExit("FAIL: the setups are not separated")
    print(f"PASS: two different setups, both regular, with the same {6 * m + 6} numbers.")


def example(m):
    pair(m, "exposures")


def rank(m):
    M, NP = {2: 17, 3: 23}[m], 6 * m + 6
    print(f"{M} consecutive exposures, {m} prisms, rates {', '.join(TURNS[:m])} turns per exposure")
    x = [number(q) for q in reference(m, TURNS)]
    x[:m] = [2 * iv.pi * r for r in x[:m]]
    rows = []
    for k in range(M):
        for series in jets.path(x, m, 1, NUM, t0=k):
            rows.append((k, series[0, 1:]))
    print(f"   all strict ray tests certified at the {M} exposures")
    drop = [m + 2 * j for j in range(m)]                  # T times the x part of each entrance slope: a combination of the rest
    A = [list(g) + [k * g[c] for c in range(NP) if c not in drop] for k, g in rows]
    n = len(A[0])
    A, _, _ = scaled(A)
    if len(A) > n:                                        # leave out the row that matters least
        U = mp.svd_r(mp.matrix([[middle(e) for e in row] for row in A]), full_matrices=True)[0]
        out = max(range(len(A)), key=lambda i: abs(U[i, len(A) - 1]))
        A = [row for i, row in enumerate(A) if i != out]
    require(nonsingular(A)[1], "rank not certified")
    print(f"PASS: rank J = {NP} and rank [J, TJ] = {n} at the reference setup with {M} consecutive exposures.")


if __name__ == "__main__":
    {"taylor": taylor, "pair": pair, "example": example, "rank": rank}[sys.argv[1]](int(sys.argv[2]))

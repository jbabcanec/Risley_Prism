"""Interval certificate for Lemma 2.2 of the proof note.

At the reference setup x_0 (decimal coordinates, read as exact numbers) and M = 23 sample
times t_k = k/20, this script proves with interval arithmetic that

  1. every strict physical test holds at every sample time,
  2. the 46 x 45 matrix formed by the 24 columns of J = DF(x_0) and 21 columns of T J has
     rank 45, hence rank J = 24 and rank [J, TJ] = 45.

Derivatives are exact forward-mode derivatives carried in interval arithmetic (mpmath.iv),
so every entry of the matrix is an interval that contains the true entry. Three columns of
T J are left out: for each prism the column of the x-component of its entrance slope. They
are combinations of the others (the rate columns of J equal T times the phase directions,
and the entrance slopes of x_0 have nonzero y-components). Rank is certified by the standard
test: for a 45 x 45 submatrix A and an approximate inverse R, the interval bound
||I - R A||_inf < 1 implies that every matrix inside the intervals is nonsingular.
"""
import sys

import mpmath as mp
from mpmath import iv

PREC = 300                      # bits
iv.prec = PREC
mp.mp.prec = PREC
M = 23
S = 20
NP = 24

X0 = ["1.3", "-1.9", "0.7",
      "0.020", "0.035", "-0.030", "0.015", "0.025", "-0.020",
      "0.205", "0.080", "0.110", "-0.120", "0.150", "0.095",
      "1.475", "1.525", "1.500",
      "125", "8", "0.0175", "-0.0262", "2", "-3"]
H = [3, 3, 3]
L0 = 6
ZERO = iv.mpf(0)


class D:
    """Value and gradient, both as intervals."""
    __slots__ = ("v", "g")

    def __init__(self, v, g=None):
        self.v = v
        self.g = [ZERO] * NP if g is None else g

    @staticmethod
    def lift(a):
        return a if isinstance(a, D) else D(iv.mpf(a))

    def __add__(self, o):
        o = D.lift(o)
        return D(self.v + o.v, [a + b for a, b in zip(self.g, o.g)])

    __radd__ = __add__

    def __neg__(self):
        return D(-self.v, [-a for a in self.g])

    def __sub__(self, o):
        o = D.lift(o)
        return D(self.v - o.v, [a - b for a, b in zip(self.g, o.g)])

    def __rsub__(self, o):
        return D.lift(o) - self

    def __mul__(self, o):
        o = D.lift(o)
        return D(self.v * o.v, [a * o.v + self.v * b for a, b in zip(self.g, o.g)])

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = D.lift(o)
        w = self.v / o.v
        return D(w, [(a - w * b) / o.v for a, b in zip(self.g, o.g)])

    def __rtruediv__(self, o):
        return D.lift(o) / self


def dsqrt(a):
    s = iv.sqrt(a.v)
    return D(s, [x / (2 * s) for x in a.g])


def dsin(a):
    c = iv.cos(a.v)
    return D(iv.sin(a.v), [c * x for x in a.g])


def dcos(a):
    s = iv.sin(a.v)
    return D(iv.cos(a.v), [-s * x for x in a.g])


def positive(a, what, k):
    if not a.v.a > 0:
        raise SystemExit(f"FAIL: {what} not certified positive at sample {k}")


def variable(i):
    g = [ZERO] * NP
    g[i] = iv.mpf(1)
    return D(iv.mpf(X0[i]), g)


def spot(x, k):
    t = iv.mpf(k) / S
    faces = []
    z = D(iv.mpf(0))
    for j in range(3):
        th = x[j] * (2 * iv.pi * t)
        c, s = dcos(th), dsin(th)
        for base, nb in ((3 + 2 * j, x[15 + j]), (9 + 2 * j, D(iv.mpf(1)))):
            sx, sy = x[base], x[base + 1]
            faces.append((z if base < 9 else z + H[j], (c * sx - s * sy, s * sx + c * sy), nb))
        z = z + H[j] + (x[19] if j < 2 else x[18])
    s0 = (x[20], x[21])
    norm = dsqrt(1 + s0[0] * s0[0] + s0[1] * s0[1])
    q = (s0[0] / norm, s0[1] / norm)
    Z = 1 / norm
    pos = (x[22], x[23])
    zz = D(iv.mpf(-L0))
    na = D(iv.mpf(1))
    for f, (vertex, sl, nb) in enumerate(faces):
        r = (q[0] / Z, q[1] / Z)
        den = 1 - (sl[0] * r[0] + sl[1] * r[1])
        positive(den, "incidence denominator", k)
        tau = (vertex + sl[0] * pos[0] + sl[1] * pos[1] - zz) / den
        if f > 0:
            positive(tau, "axial travel", k)
        pos = (pos[0] + tau * r[0], pos[1] + tau * r[1])
        zz = zz + tau
        P = Z - (sl[0] * q[0] + sl[1] * q[1])
        positive(P, "P", k)
        step = nb * nb - na * na
        rad = P * P + (1 + sl[0] * sl[0] + sl[1] * sl[1]) * step
        positive(rad, "radicand", k)
        E = dsqrt(rad)
        mu = step / (P + E)
        q = (q[0] - mu * sl[0], q[1] - mu * sl[1])
        Z = Z + mu
        positive(Z, "axial momentum", k)
        na = nb
    tau = z - zz
    positive(tau, "flight to the screen", k)
    return pos[0] + tau * q[0] / Z, pos[1] + tau * q[1] / Z


def mid(a):
    return (mp.mpf(a.a) + mp.mpf(a.b)) / 2


def main():
    x = [variable(i) for i in range(NP)]
    rows = []
    for k in range(M):
        y = spot(x, k)
        rows.append((k, y[0].g))
        rows.append((k, y[1].g))
    print(f"1. All strict physical tests certified at the {M} sample times.")
    width = max(mp.mpf(e.b) - mp.mpf(e.a) for _, g in rows for e in g)
    print("   widest Jacobian entry interval:", mp.nstr(width, 3))

    drop = (3, 5, 7)                                   # T J columns of sa_1x, sa_2x, sa_3x
    for j, c in enumerate(drop):
        if not abs(iv.mpf(X0[c + 1])).a > 0:
            raise SystemExit("FAIL: entrance slope y-component is zero")
    cols = [("J", c) for c in range(NP)] + [("TJ", c) for c in range(NP) if c not in drop]
    A = [[g[c] if kind == "J" else g[c] * k for kind, c in cols] for k, g in rows]   # 46 x 45
    n = len(cols)
    Am = mp.matrix([[mid(e) for e in row] for row in A])
    scale = [mp.sqrt(sum(Am[i, j] ** 2 for i in range(Am.rows))) for j in range(n)]
    for i in range(Am.rows):
        for j in range(n):
            Am[i, j] /= scale[j]
    U, sv, V = mp.svd_r(Am, full_matrices=True)
    sv = sorted([abs(v) for v in sv], reverse=True)
    print(f"2. Normalized 46 x {n} matrix: largest singular value {mp.nstr(sv[0], 4)}, smallest {mp.nstr(sv[-1], 4)}")
    null = [abs(U[i, Am.rows - 1]) for i in range(Am.rows)]
    out = max(range(Am.rows), key=lambda i: null[i])
    keep = [i for i in range(Am.rows) if i != out]
    Asq = mp.matrix([[Am[i, j] for j in range(n)] for i in keep])
    R = mp.inverse(Asq)
    worst = mp.mpf(0)
    for i in range(n):
        Ri = [iv.mpf(R[i, kk]) for kk in range(n)]
        total = iv.mpf(0)
        for j in range(n):
            acc = iv.mpf(1 if i == j else 0)
            for kk in range(n):
                acc = acc - Ri[kk] * (A[keep[kk]][j] / iv.mpf(scale[j]))
            total = total + abs(acc)
        worst = max(worst, mp.mpf(total.b))
    print(f"   row {out} left out; certified bound on ||I - R A||_inf: {mp.nstr(worst, 4)}")
    if worst < 1:
        print("PASS: rank J = 24 and rank [J, TJ] = 45 at x_0 with 23 sample times.")
    else:
        raise SystemExit("FAIL: bound not below one")


if __name__ == "__main__":
    main()

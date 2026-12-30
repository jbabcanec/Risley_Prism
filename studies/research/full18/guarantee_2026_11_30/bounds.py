"""Guaranteed model bounds from the exact expansion of the three-wedge map (series.py).

Every term of the expansion of degree >= 2 is a monomial

    C * prod_j (a_j/ell_j)^alpha_j (conj a_j/ell_j)^beta_j * exp(i k.W tau) * q^.. conj(q)^.. c^.. conj(c)^.. g^.. d^..

in the chart coordinates of chart.py (ell_j = (n-1) L_j(g, d), k = alpha - beta). Over a box
around a centre, each factor is majorized by a one-variable function with non-negative Taylor
coefficients, so sums of |C| * products bound

    sup            the size of a group of terms anywhere in the box,
    variation      how far the group can move away from its value at the centre,
    remainder      how far it can move away from its linearization at the centre.

Terms beyond the stored order are bounded once, for the whole class, by a scalar majorant of the
ray-trace recursion (tail()). Groups: constant (k = 0), line j (k = e_j), tone (anything else).
"""
from fractions import Fraction
from pathlib import Path
import pickle

import mpmath
import numpy as np

import series
from chart import DOWN, KAPPA0, N

HERE = Path(__file__).resolve().parent
ORDER = 9
FLOAT_SLACK = 1e-12          # mm, covers rounding in the sums below
# Rational radii for the tail bound. They contain the bench class with room to spare, so that the
# boxes used by the solver (which stick out of the class a little) are covered; bounds() checks it.
TAIL_RADII = dict(ru=Fraction(1, 10), rq=Fraction(1, 80), cmax=Fraction(4),
                  gmax=Fraction(12), dmax=Fraction(155))


def _load(order):
    path = HERE / f"series_order{order}.pkl"
    if not path.exists():
        with open(path, "wb") as fh:
            pickle.dump(series.terms(series.expand(order)), fh)
    with open(path, "rb") as fh:
        return pickle.load(fh)


class Box:
    """Centre moduli and radii in chart coordinates. Plates have A = ra = rw = 0."""

    def __init__(self, A, ra, rw, q, rq, c, rc, g, rg, d, rd):
        self.A, self.ra, self.rw = (np.asarray(v, dtype=float) for v in (A, ra, rw))
        self.q, self.rq, self.c, self.rc = float(q), float(rq), float(c), float(rc)
        self.g, self.rg, self.d, self.rd = float(g), float(rg), float(d), float(rd)


def _power(x0, r, e):
    """(x0 + t r)^e at t = 0, its t-derivative at 0, and at t = 1; e is an integer array >= 0."""
    e = np.asarray(e)
    v0 = np.where(e == 0, 1.0, float(x0) ** np.maximum(e, 1) if x0 > 0 else 0.0)
    d0 = np.where(e == 0, 0.0, e * (float(x0) ** np.maximum(e - 1, 0) if x0 > 0 else (e == 1) * 1.0) * r)
    v1 = np.where(e == 0, 1.0, (x0 + r) ** np.maximum(e, 1) if (x0 + r) > 0 else 0.0)
    return v0, d0, v1


def _inverse_power(x0, r, e):
    """(x0 - t r)^(-e); needs x0 > r >= 0."""
    if not x0 > r >= 0:
        raise ArithmeticError("lever not bounded away from zero on this box")
    e = np.asarray(e)
    return x0 ** (-e.astype(float)), e * x0 ** (-e.astype(float) - 1) * r, (x0 - r) ** (-e.astype(float))


class Expansion:
    def __init__(self, order=ORDER, radii=None):
        self.radii = dict(TAIL_RADII if radii is None else radii)
        rows = [t for t in _load(order) if t[0] >= 2]
        mon = np.array([t[2] for t in rows], dtype=int)
        self.order = order
        self.coef = np.array([abs(float(t[3])) for t in rows])
        self.deg = np.array([t[0] for t in rows])
        self.m = mon[:, 0:6:2] + mon[:, 1:6:2]            # total power of rotor j
        self.k = mon[:, 0:6:2] - mon[:, 1:6:2]            # Fourier mode
        self.pq, self.pc = mon[:, 6] + mon[:, 7], mon[:, 8] + mon[:, 9]
        self.pg, self.pd = mon[:, 10], mon[:, 11]
        self.const = np.all(self.k == 0, axis=1)
        self.line = [np.all(self.k == np.eye(3, dtype=int)[j], axis=1) for j in range(3)]
        self.tone = ~(self.const | self.line[0] | self.line[1] | self.line[2])
        self.tail = float(tail(order, self.radii))

    def majorant(self, box):
        """Per-term (G0, G'(0), G1), already multiplied by |C|."""
        ell = KAPPA0 * (box.d + DOWN * (box.g + 3 / N))
        rell = KAPPA0 * (box.rd + DOWN * box.rg)
        factors = []
        for j in range(3):
            factors.append(_power(box.A[j], box.ra[j], self.m[:, j]))
            factors.append(_inverse_power(ell[j], rell[j], self.m[:, j]))
        theta = abs(self.k) @ box.rw
        factors.append((np.ones(len(theta)), theta, np.exp(theta)))
        factors.append(_power(box.q, box.rq, self.pq))
        factors.append(_power(box.c, box.rc, self.pc))
        factors.append(_power(box.g, box.rg, self.pg))
        factors.append(_power(box.d, box.rd, self.pd))
        v0 = np.array([f[0] for f in factors])
        d0 = np.array([f[1] for f in factors])
        v1 = np.array([f[2] for f in factors])
        g0, g1 = v0.prod(axis=0), v1.prod(axis=0)
        gp = np.zeros_like(g0)
        for f in range(len(factors)):
            gp += d0[f] * np.delete(v0, f, axis=0).prod(axis=0)
        return self.coef * g0, self.coef * gp, self.coef * g1

    def domain(self, box):
        """The conditions of the tail bound as ratios value / limit (three tones, q, c, g, d).

        Only used to choose where to cut a box that bounds() refuses; bounds() makes the decision."""
        tr = self.radii
        ell = KAPPA0 * (box.d + DOWN * (box.g + 3 / N)) - KAPPA0 * (box.rd + DOWN * box.rg)
        with np.errstate(divide="ignore", invalid="ignore"):
            tone = np.where(ell > 0, (box.A + box.ra) / (float(tr["ru"]) * np.where(ell > 0, ell, 1.0)), np.inf)
        tone = np.where(box.A + box.ra > 0, tone, 0.0)
        return np.r_[tone, (box.q + box.rq) / float(tr["rq"]), (box.c + box.rc) / float(tr["cmax"]),
                     (box.g + box.rg) / float(tr["gmax"]), (box.d + box.rd) / float(tr["dmax"])]

    def bounds(self, box):
        """Guaranteed bounds over the box, in mm (complex modulus)."""
        tr = self.radii
        ell = KAPPA0 * (box.d + DOWN * (box.g + 3 / N)) - KAPPA0 * (box.rd + DOWN * box.rg)
        if (np.any((box.A + box.ra) > float(tr["ru"]) * ell) or box.q + box.rq > float(tr["rq"])
                or box.c + box.rc > float(tr["cmax"]) or box.g + box.rg > float(tr["gmax"])
                or box.d + box.rd > float(tr["dmax"])):
            raise ArithmeticError("box leaves the domain of the tail bound")
        g0, gp, g1 = self.majorant(box)
        rem = np.maximum(g1 - g0 - gp, 0.0)
        var = np.maximum(g1 - g0, 0.0)
        lead_rem = float(np.sum(box.A * (np.expm1(box.rw) - box.rw) + box.ra * np.expm1(box.rw)))
        out = dict(
            lead_remainder=lead_rem,
            remainder=lead_rem + float(rem.sum()) + 2 * self.tail + FLOAT_SLACK,
            tone_sup=float(g1[self.tone].sum()) + self.tail + FLOAT_SLACK,
            tone_variation=float(var[self.tone].sum()) + 2 * self.tail + FLOAT_SLACK,
            const_sup=float(g1[self.const].sum()) + self.tail + FLOAT_SLACK,
            const_variation=float(var[self.const].sum()) + 2 * self.tail + FLOAT_SLACK,
            line_sup=[float(g1[m].sum()) + self.tail + FLOAT_SLACK for m in self.line],
            line_variation=[float(var[m].sum()) + 2 * self.tail + FLOAT_SLACK for m in self.line],
        )
        return out

    def native_sup(self, r, q, c, g, d):
        """Sizes of the groups when |u_j| <= r_j, |q| <= q, |c| <= c, gap <= g, distance <= d."""
        r = np.asarray(r, dtype=float)
        size = self.coef * np.prod(r[None, :] ** self.m, axis=1) * q ** self.pq * c ** self.pc * g ** self.pg * d ** self.pd
        return dict(tone=float(size[self.tone].sum()) + self.tail, const=float(size[self.const].sum()) + self.tail,
                    line=[float(size[m].sum()) + self.tail for m in self.line])


# ---------------------------------------------------------------------------------------------
# Tail: scalar majorant of the ray-trace recursion.

class _Series:
    """Truncated power series in s with exact rational coefficients."""

    def __init__(self, coeffs, degree):
        self.c = [Fraction(v) for v in coeffs][:degree + 1] + [Fraction(0)] * max(0, degree + 1 - len(coeffs))
        self.n = degree

    def _lift(self, other):
        return other if isinstance(other, _Series) else _Series([other], self.n)

    def __add__(self, other):
        other = self._lift(other)
        return _Series([a + b for a, b in zip(self.c, other.c)], self.n)

    __radd__ = __add__

    def __sub__(self, other):
        other = self._lift(other)
        return _Series([a - b for a, b in zip(self.c, other.c)], self.n)

    def __rsub__(self, other):
        return self._lift(other) - self

    def __mul__(self, other):
        other = self._lift(other)
        out = [Fraction(0)] * (self.n + 1)
        for i, a in enumerate(self.c):
            if a:
                for j, b in enumerate(other.c[:self.n + 1 - i]):
                    if b:
                        out[i + j] += a * b
        return _Series(out, self.n)

    __rmul__ = __mul__

    def inverse(self):
        out = [1 / self.c[0]]
        for k in range(1, self.n + 1):
            out.append(-sum(self.c[i] * out[k - i] for i in range(1, k + 1)) / self.c[0])
        return _Series(out, self.n)

    def compose(self, taylor):
        """sum_k taylor[k] * self^k for a series with zero constant term."""
        if self.c[0] != 0:
            raise ArithmeticError("composition needs a zero constant term")
        out, power = _Series([taylor[0]], self.n), _Series([1], self.n)
        for k in range(1, self.n + 1):
            power = power * self
            out = out + taylor[k] * power
        return out


def _binomial_half(count, sign):
    """Taylor coefficients of 1 - sqrt(1 - y) (sign=+1) or (1 - y)^(-1/2) (sign=-1); all >= 0."""
    out, term = [], Fraction(1)
    for k in range(count + 1):
        if k:
            exponent = Fraction(1, 2) if sign > 0 else Fraction(-1, 2)
            term = term * (exponent - (k - 1)) / k * (-1)
        out.append(term)
    if sign > 0:
        out = [Fraction(0)] + [-v for v in out[1:]]
    return out


class _SeriesAlgebra:
    def __init__(self, degree):
        self.n = degree
        self.s = _Series([0, 1], degree)

    def inv(self, a):
        return a.inverse()

    def one_minus_sqrt(self, y):
        return y.compose(_binomial_half(self.n, +1))

    def inv_sqrt(self, y):
        return y.compose(_binomial_half(self.n, -1))


class _IntervalAlgebra:
    def __init__(self):
        self.s = mpmath.iv.mpf(1)

    @staticmethod
    def _check(x):
        if not x.a > 0:
            raise ArithmeticError("majorant leaves its domain; shrink the radii")
        return x

    def inv(self, a):
        return 1 / self._check(a)

    def one_minus_sqrt(self, y):
        return 1 - mpmath.iv.sqrt(self._check(1 - y))

    def inv_sqrt(self, y):
        return 1 / mpmath.iv.sqrt(self._check(1 - y))


def _majorant(alg, lift, ru, rq, cmax, gmax, dmax):
    n = lift(Fraction(151509, 100000))
    n2 = n * n
    s = alg.s
    qh, uh = lift(rq) * s, lift(ru) * s
    qq = qh * qh
    reach = lift(2 * gmax + dmax) * alg.inv_sqrt(qq) + lift(9) * (1 / n) * alg.inv_sqrt(qq * (1 / n2))
    x = lift(cmax) + qh * reach
    for j in range(3):
        qq = qh * qh
        hplus = n * alg.one_minus_sqrt(qq * (1 / n2))
        incplus = hplus + uh * qh
        discplus = 2 * n * incplus + incplus * incplus + (n2 - 1) * uh * uh
        splus = alg.one_minus_sqrt(discplus)
        kick = (n2 - 1) * alg.inv((n + 1) - incplus - splus)
        zoutplus = hplus + (kick - (n - 1))
        x = x + (lift(3) + uh * x) * alg.inv(n - incplus) * qh
        qh = qh + kick * uh
        x = x + (lift(dmax if j == 2 else gmax) + uh * x) * alg.inv(1 - zoutplus) * qh
    return x


def tail(order, radii=TAIL_RADII):
    """Guaranteed bound (mm) on the sum of all terms of degree > order, over the bench class."""
    mpmath.iv.dps = 60
    low = _majorant(_SeriesAlgebra(order), lambda v: v, **radii)
    full = _majorant(_IntervalAlgebra(), lambda v: mpmath.iv.mpf(str(v.numerator)) / mpmath.iv.mpf(str(v.denominator))
                     if isinstance(v, Fraction) else mpmath.iv.mpf(v), **radii)
    partial = sum(low.c)
    gap = full - mpmath.iv.mpf(str(partial.numerator)) / mpmath.iv.mpf(str(partial.denominator))
    return mpmath.mpf(gap.b)


def majorant_coefficients(order, radii=TAIL_RADII):
    return [float(v) for v in _majorant(_SeriesAlgebra(order), lambda v: v, **radii).c]


if __name__ == "__main__":
    for order in (5, 7, 9):
        print("order", order, " tail bound (mm):", mpmath.nstr(tail(order), 6))
    ex = Expansion()
    print("stored terms of degree >= 2:", len(ex.coef), " tail used:", ex.tail)
    rows = _load(ORDER)
    radii = [float(TAIL_RADII["ru"])] * 6 + [float(TAIL_RADII["rq"])] * 2 + [float(TAIL_RADII["cmax"])] * 2 + [11.0, 150.0]
    actual = np.zeros(ORDER + 1)
    for deg, k, mon, coef in rows:
        actual[deg] += abs(float(coef)) * np.prod([r ** e for r, e in zip(radii, mon)])
    maj = majorant_coefficients(ORDER)
    print("degree   exact weighted size (mm)   majorant coefficient (mm)")
    for m in range(ORDER + 1):
        print("  %d      %.6e              %.6e" % (m, actual[m], maj[m]))

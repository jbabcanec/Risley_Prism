"""Second-order Taylor models with outward-rounded interval coefficients.

A Taylor model over the box |d_i| <= w_i is
    T(d) = c + sum_i l_i d_i + sum_ij q_ij d_i d_j + r,
with c, l, q, r intervals (rigor.Iv). It encloses a function F on the box when, for every d in the
box, F(y0 + d) lies in c + l.d + d.q.d + r for some choice of the coefficients in their intervals.
Every operation below maps enclosures to an enclosure:

  sum           coefficients add.
  product       the product polynomial up to degree 2 is kept; the degree 3 and 4 parts are bounded
                by |l_a| |Q_b| + |l_b| |Q_a| + |Q_a| |Q_b|, where |l| = sum |l_i| w_i and
                |Q| = sum |q_ij| w_i w_j bound the linear and quadratic parts on the box; the
                remainders multiply the ranges of the other factor.
  f(T)          for f = sqrt, 1/x, cos, sin: with x0 a double and P the range of T - x0,
                f(T) = f(x0) + f'(x0) (T - x0) + f''(x0)/2 (T - x0)^2 + f'''(X)/6 P^3,
                X = x0 + P (Taylor with Lagrange remainder), the square taken as a Taylor product.

Arithmetic on the coefficients is rigor.Iv (five IEEE operations, outward rounding; cosine and
sine from rigor.cis). Coefficient arrays carry a leading axis of length N (one model per sample).
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "guarantee_2026_11_30"))
import rigor                                             # noqa: E402

# Outward rounding, faster than numpy.nextafter and at least as wide. For a double x that is the
# round-to-nearest result of an exact value v, |v - x| <= ulp(x) / 2 and ulp(x) <= 2^-52 |x| for
# normal x. The increment e = fl(|x| 2^-52 + 2^-1074) is at least ulp(x) (also when |x| 2^-52
# underflows), so x + e is at least the next double above x, and its rounded value is too: it is
# >= v. Same downward. Installed into rigor so that every Iv operation uses it.
_EPS, _TINY = 2.0 ** -52, 2.0 ** -1074


def _up(x):
    return x + (np.abs(x) * _EPS + _TINY)


def _down(x):
    return x - (np.abs(x) * _EPS + _TINY)


rigor.up, rigor.down = _up, _down
from rigor import Iv, cis                                # noqa: E402
up = _up


def _ivsum(x, axes):
    out = x
    for ax in sorted(axes, reverse=True):
        out = out.sum(axis=ax)
    return out


def _scale(x, s):
    """Interval x (shape (N, ...)) times interval s of shape (N,)."""
    extra = x.lo.ndim - 1
    shape = (s.lo.shape[0],) + (1,) * extra
    return x * Iv(s.lo.reshape(shape), s.hi.reshape(shape))


class TM:
    __slots__ = ("c", "l", "q", "r", "w")
    __array_ufunc__ = None

    def __init__(self, c, l, q, r, w):
        self.c, self.l, self.q, self.r, self.w = c, l, q, r, w     # w: half widths (D,) doubles

    # ---- construction
    @staticmethod
    def variable(i, y0, w, n):
        """Coordinate i. y0 and w are (D,) for one box seen at n samples, or (n, D) for n boxes."""
        dim = w.shape[-1]
        l = np.zeros((n, dim))
        l[:, i] = 1.0
        c = np.full(n, y0[i]) if np.ndim(y0) == 1 else np.asarray(y0[:, i], dtype=float).copy()
        return TM(Iv(c), Iv(l), Iv(np.zeros((n, dim, dim))), Iv(np.zeros(n)), w)

    def const_like(self, value):
        n, dim = self.l.lo.shape
        v = Iv.of(value)
        c = Iv(np.broadcast_to(v.lo, (n,)).copy(), np.broadcast_to(v.hi, (n,)).copy())
        return TM(c, Iv(np.zeros((n, dim))), Iv(np.zeros((n, dim, dim))), Iv(np.zeros(n)), self.w)

    # ---- size of parts on the box
    def lin_mag(self):
        return (Iv(self.l.mag()) * Iv(self.w)).sum(axis=1).hi

    def quad_mag(self):
        w = self.w
        ww = np.outer(w, w) if w.ndim == 1 else w[:, :, None] * w[:, None, :]
        ww = up(ww)
        return (Iv(self.q.mag()) * Iv(ww)).sum(axis=2).sum(axis=1).hi

    def poly_range(self):
        """Range of c + l.d + d.q.d over the box (enclosure)."""
        a = up(self.lin_mag() + self.quad_mag())
        return self.c + Iv(-a, a)

    def range(self):
        return self.poly_range() + self.r

    # ---- arithmetic
    def __neg__(self):
        return TM(-self.c, -self.l, -self.q, -self.r, self.w)

    def __add__(self, other):
        if isinstance(other, TM):
            return TM(self.c + other.c, self.l + other.l, self.q + other.q, self.r + other.r, self.w)
        return TM(self.c + other, self.l, self.q, self.r, self.w)

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, TM):
            return TM(self.c - other.c, self.l - other.l, self.q - other.q, self.r - other.r, self.w)
        return TM(self.c - other, self.l, self.q, self.r, self.w)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if not isinstance(other, TM):
            o = Iv.of(other)
            if o.lo.ndim == 0:
                return TM(self.c * o, self.l * o, self.q * o, self.r * o, self.w)
            return TM(self.c * o, _scale(self.l, o), _scale(self.q, o), self.r * o, self.w)
        a, b = self, other
        c = a.c * b.c
        l = _scale(b.l, a.c) + _scale(a.l, b.c)
        outer = Iv(a.l.lo[:, :, None], a.l.hi[:, :, None]) * Iv(b.l.lo[:, None, :], b.l.hi[:, None, :])
        outer = (outer + Iv(outer.lo.transpose(0, 2, 1), outer.hi.transpose(0, 2, 1))) * 0.5   # same d.q.d, symmetric
        q = _scale(b.q, a.c) + _scale(a.q, b.c) + outer
        la, lb, qa, qb = a.lin_mag(), b.lin_mag(), a.quad_mag(), b.quad_mag()
        high = up(up(up(la * qb) + up(lb * qa)) + up(qa * qb))
        pa, pb = a.poly_range(), b.poly_range()
        r = Iv(-high, high) + a.r * pb + b.r * pa + a.r * b.r
        return TM(c, l, q, r, self.w)

    __rmul__ = __mul__

    def _compose(self, f0, f1, f2, f3_of):
        """f0, f1, f2: intervals of f, f', f''/2 at x0; f3_of(X): enclosure of f'''/6 on X."""
        x0 = self.c.mid()
        p = self - x0
        pr = p.range()
        x_range = pr + x0
        p2 = p * p
        cube = pr * pr * pr
        out = p * f1 + p2 * f2 + f0
        rem = f3_of(x_range) * cube
        return TM(out.c, out.l, out.q, out.r + rem, self.w)

    def recip(self):
        x0 = Iv(self.c.mid())
        if np.any(self.range().mig() <= 0):
            raise ArithmeticError("reciprocal of a model that reaches zero")
        inv = x0.recip()
        f1 = -(inv * inv)
        f2 = inv * inv * inv
        return self._compose(inv, f1, f2, lambda X: -(X.recip() * X.recip() * X.recip() * X.recip()))

    def __truediv__(self, other):
        if isinstance(other, TM):
            return self * other.recip()
        return self * Iv.of(other).recip()

    def __rtruediv__(self, other):
        return self.recip() * other

    def sqrt(self):
        rng = self.range()
        if np.any(rng.lo <= 0):
            raise ArithmeticError("square root of a model that reaches zero")
        x0 = Iv(self.c.mid())
        s = x0.sqrt()
        f1 = (s * 2.0).recip()
        f2 = -((x0 * s) * 8.0).recip()

        def third(X):
            sx = X.sqrt()
            return (X * X * sx * 16.0).recip()               # f'''/6 = (3/8) x^(-5/2) / 6
        return self._compose(s, f1, f2, third)

    def cis(self):
        """(cos, sin) as Taylor models."""
        x0 = self.c.mid()
        c0, s0 = cis(Iv(x0))
        cx, sx = cis(self.range())
        cos = self._compose(c0, -s0, c0 * -0.5, lambda X: sx * (1.0 / 6.0))
        sin = self._compose(s0, c0, s0 * -0.5, lambda X: cx * (-1.0 / 6.0))
        return cos, sin


def deviation_bound(tm, fhat, jac):
    """Upper bound on |F(y0 + d) - fhat - jac.d| over the box for the function enclosed by tm
    (fhat shape (N,), jac shape (N, D), doubles)."""
    c = (tm.c - Iv(fhat)).mag()
    l = (Iv((tm.l - Iv(jac)).mag()) * Iv(tm.w)).sum(axis=1).hi
    return up(up(up(c + l) + tm.quad_mag()) + tm.r.mag())

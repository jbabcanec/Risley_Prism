"""Interval arithmetic that rounds outward, on numpy arrays, and what a proof of NO needs from it.

Assumption (the only one about arithmetic): the processor adds, subtracts, multiplies, divides
and takes square roots of double precision numbers with the result rounded to the nearest double
(IEEE 754), and numpy.nextafter returns the neighbouring double. Every interval operation below
performs the operation on the end points and then moves each end point one double outward, so
the exact result of the operation on any members of the input intervals lies in the output.
No library sine, cosine, exponential, power or hypot is used.

    Iv            intervals [lo, hi] as arrays
    cis, exp      cosine and sine, exponential: Taylor series evaluated in interval arithmetic
    enclose       the model (chart.trace) and its Jacobian at a chart point, at exact sample times
    remainder     the linearization error s(B) of Lemma 7 for a box (upper bound)
PROOFS.md, section 14.
"""
from fractions import Fraction

import numpy as np

import bounds
from chart import DOWN

INF = np.inf
U = 2.0 ** -53
INDEX = Fraction(151509, 100000)


def down(x):
    return np.nextafter(x, -INF)


def up(x):
    return np.nextafter(x, INF)


class Iv:
    """Closed intervals with outward rounding. Shapes broadcast like numpy arrays."""
    __slots__ = ("lo", "hi")
    __array_ufunc__ = None            # numpy scalars and arrays on the left defer to the methods below

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, dtype=float)
        self.hi = self.lo if hi is None else np.asarray(hi, dtype=float)

    @staticmethod
    def of(x):
        return x if isinstance(x, Iv) else Iv(x)

    @staticmethod
    def fraction(value):
        """An interval that contains a rational number (float() of a Fraction is correctly rounded)."""
        f = np.float64(float(value))
        return Iv(down(f), up(f))

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __add__(self, other):
        if isinstance(other, Dual):
            return NotImplemented
        other = Iv.of(other)
        return Iv(down(self.lo + other.lo), up(self.hi + other.hi))

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, Dual):
            return NotImplemented
        other = Iv.of(other)
        return Iv(down(self.lo - other.hi), up(self.hi - other.lo))

    def __rsub__(self, other):
        return Iv.of(other) - self

    def __mul__(self, other):
        if isinstance(other, Dual):
            return NotImplemented
        other = Iv.of(other)
        a, b, c, d = self.lo * other.lo, self.lo * other.hi, self.hi * other.lo, self.hi * other.hi
        return Iv(down(np.minimum(np.minimum(a, b), np.minimum(c, d))), up(np.maximum(np.maximum(a, b), np.maximum(c, d))))

    __rmul__ = __mul__

    def recip(self):
        if np.any((self.lo <= 0) & (self.hi >= 0)):
            raise ArithmeticError("division by an interval that contains zero")
        return Iv(down(1.0 / self.hi), up(1.0 / self.lo))

    def __truediv__(self, other):
        if isinstance(other, Dual):
            return NotImplemented
        return self * Iv.of(other).recip()

    def __rtruediv__(self, other):
        return Iv.of(other) * self.recip()

    def sq(self):
        """The square (never below zero)."""
        a, b = self.mig(), self.mag()
        return Iv(np.maximum(down(a * a), 0.0), up(b * b))

    def sqrt(self):
        if np.any(self.lo < 0):
            raise ArithmeticError("square root of an interval that reaches below zero")
        return Iv(np.maximum(down(np.sqrt(self.lo)), 0.0), up(np.sqrt(self.hi)))

    def __getitem__(self, key):
        return Iv(self.lo[key], self.hi[key])

    def mag(self):
        """Largest absolute value in the interval."""
        return np.maximum(abs(self.lo), abs(self.hi))

    def mig(self):
        """Smallest absolute value in the interval."""
        return np.where(self.lo > 0, self.lo, np.where(self.hi < 0, -self.hi, 0.0))

    def mid(self):
        return 0.5 * (self.lo + self.hi)

    def split(self):
        """(m, r) as floats with [m - r, m + r] containing the interval."""
        m = self.mid()
        return m, up(np.maximum(up(self.hi - m), up(m - self.lo)))

    def sum(self, axis=None):
        """Sum of the entries. A floating point sum of n numbers, in any order, is within
        n u / (1 - n u) times the sum of their absolute values of the exact sum."""
        n = self.lo.size if axis is None else self.lo.shape[axis]
        if n == 0:
            return Iv(np.sum(self.lo, axis=axis))
        g = n * U / (1 - n * U) * (1 + 4 * n * U)
        return Iv(down(np.sum(self.lo, axis=axis) - up(g * np.sum(abs(self.lo), axis=axis))),
                  up(np.sum(self.hi, axis=axis) + up(g * np.sum(abs(self.hi), axis=axis))))

    def reshape(self, *shape):
        return Iv(self.lo.reshape(*shape), self.hi.reshape(*shape))


def hull(parts, axis=0):
    return Iv(np.stack([p.lo for p in parts], axis=axis), np.stack([p.hi for p in parts], axis=axis))


def mod_hi(re, im):
    """Upper bound of sqrt(x^2 + y^2) for x in re, y in im."""
    a, b = re.mag(), im.mag()
    return up(np.sqrt(up(up(a * a) + up(b * b))))


def mod_lo(re, im):
    """Lower bound (>= 0) of sqrt(x^2 + y^2) for x in re, y in im."""
    a, b = re.mig(), im.mig()
    return np.maximum(down(np.sqrt(np.maximum(down(down(a * a) + down(b * b)), 0.0))), 0.0)


# pi/2 lies strictly between these two neighbouring doubles (checked against 60 digits in test_rigor.py)
PIO2 = Iv(np.float64(1.5707963267948966), np.nextafter(np.float64(1.5707963267948966), INF))


def cis(theta):
    """(cos, sin) of the intervals theta.

    theta = r + k pi/2 with an integer k and |r| < 0.9; cos r and sin r are their Taylor polynomials
    of degree 18 and 19 evaluated in interval arithmetic. The omitted terms are below 6e-20 and
    2.4e-21 |sin r|, less than the last outward rounding step."""
    theta = Iv.of(theta)
    k = np.rint(theta.mid() * 0.6366197723675814)
    if np.any(abs(k) > 2.0 ** 20):
        raise ArithmeticError("angle too large")
    r = theta - Iv(k) * PIO2
    if np.any(r.mag() > 0.9):
        raise ArithmeticError("argument reduction failed")
    t = r * r
    c = Iv(np.ones_like(k))
    for n in range(18, 0, -2):
        c = 1.0 - t * c / float(n * (n - 1))
    s = Iv(np.ones_like(k))
    for n in range(19, 1, -2):
        s = 1.0 - t * s / float(n * (n - 1))
    s = r * s
    c, s = Iv(down(c.lo), up(c.hi)), Iv(down(s.lo), up(s.hi))
    q = np.mod(k, 4.0)
    cos = Iv(np.where(q == 0, c.lo, np.where(q == 1, -s.hi, np.where(q == 2, -c.hi, s.lo))),
             np.where(q == 0, c.hi, np.where(q == 1, -s.lo, np.where(q == 2, -c.lo, s.hi))))
    sin = Iv(np.where(q == 0, s.lo, np.where(q == 1, c.lo, np.where(q == 2, -s.hi, -c.hi))),
             np.where(q == 0, s.hi, np.where(q == 1, c.hi, np.where(q == 2, -s.lo, -c.lo))))
    return cos, sin


def exp(x):
    """exp of intervals in [0, 4.5]: Taylor polynomial of degree 40 in interval arithmetic; the
    omitted part is below 2e-21 times the value."""
    x = Iv.of(x)
    if np.any(x.lo < 0) or np.any(x.hi > 4.5):
        raise ArithmeticError("exponent outside [0, 4.5]")
    e = Iv(np.ones_like(x.lo))
    for n in range(40, 0, -1):
        e = 1.0 + x * e / float(n)
    return Iv(down(e.lo), up(e.hi))


# ---------------------------------------------------------------------------------------------
class Dual:
    """A value and its 15 partial derivatives, both as intervals: v has shape (n,), d (15, n)."""
    __slots__ = ("v", "d")
    __array_ufunc__ = None

    def __init__(self, v, d):
        self.v, self.d = v, d

    def __neg__(self):
        return Dual(-self.v, -self.d)

    def __add__(self, other):
        if isinstance(other, Dual):
            return Dual(self.v + other.v, self.d + other.d)
        return Dual(self.v + other, self.d)

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, Dual):
            return Dual(self.v - other.v, self.d - other.d)
        return Dual(self.v - other, self.d)

    def __rsub__(self, other):
        return Dual(other - self.v, -self.d)

    def __mul__(self, other):
        if isinstance(other, Dual):
            return Dual(self.v * other.v, self.d * other.v + other.d * self.v)
        return Dual(self.v * other, self.d * other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Dual):
            q = self.v / other.v
            return Dual(q, (self.d - other.d * q) / other.v)
        return Dual(self.v / other, self.d / other)

    def __rtruediv__(self, other):
        q = other / self.v
        return Dual(q, -(self.d * q) / self.v)

    def sqrt(self):
        r = self.v.sqrt()
        return Dual(r, self.d / (r * 2.0))


def exact_tau(times, tc, half):
    """Intervals that contain (t_j - tc) / half for the doubles t_j, tc, half."""
    return (Iv(np.asarray(times, dtype=float)) - float(tc)) / float(half)


def enclose(point, tau):
    """Screen positions and Jacobian of the model at a chart point (15 doubles), as intervals.

    tau: Iv of shape (n,). Returns (f, jac): f has shape (n, 2), jac (n, 2, 15). The formulas are
    those of chart.trace with the glass index 151509/100000."""
    point = np.asarray(point, dtype=float)
    n = tau.lo.size
    zero, one = np.zeros((15, n)), np.zeros(n)
    var = []
    for k in range(15):
        seed = zero.copy()
        seed[k] = 1.0
        var.append(Dual(Iv(one + point[k]), Iv(seed)))
    w, ar, ai = var[0:3], var[3:6], var[6:9]
    cx, cy, qx, qy, g, d = var[9], var[10], var[11], var[12], var[13], var[14]
    index = Iv.fraction(INDEX)
    n2, kappa = index * index, index - 1.0
    qq = qx * qx + qy * qy
    zeta0, h0 = (1.0 - qq).sqrt(), (n2 - qq).sqrt()
    reach = (2.0 * g + d) / zeta0 + 9.0 / h0
    x, y = cx - qx * reach, cy - qy * reach
    for j in range(3):
        cos, sin = cis(w[j].v * tau)
        cs = Dual(cos, (-(sin * tau))[None] * w[j].d)
        sn = Dual(sin, (cos * tau)[None] * w[j].d)
        ell = (d + float(DOWN[j]) * (g + 3.0 / index)) * kappa
        ux = (ar[j] * cs - ai[j] * sn) / ell
        uy = (ar[j] * sn + ai[j] * cs) / ell
        uu = (ar[j] * ar[j] + ai[j] * ai[j]) / (ell * ell)
        h = (n2 - qx * qx - qy * qy).sqrt()
        inc = h - ux * qx - uy * qy
        kick = (n2 - 1.0) / (inc + (inc * inc - (1.0 + uu) * (n2 - 1.0)).sqrt())
        zout = h - kick
        glass = (3.0 + ux * x + uy * y) / inc
        x, y = x + glass * qx, y + glass * qy
        air = ((d if j == 2 else g) - ux * x - uy * y) / zout
        qx, qy = qx + kick * ux, qy + kick * uy
        x, y = x + air * qx, y + air * qy
    f = Iv(np.stack([x.v.lo, y.v.lo], axis=1), np.stack([x.v.hi, y.v.hi], axis=1))
    jac = Iv(np.stack([x.d.lo.T, y.d.lo.T], axis=1), np.stack([x.d.hi.T, y.d.hi.T], axis=1))
    return f, jac


def replay(point, tau):
    """The model at a chart point (15 doubles, read as exact numbers), in interval arithmetic,
    with what a physical ray needs.

    Returns (f, positive, aperture). f: screen positions, shape (n, 2). positive: a lower bound,
    over all samples and elements, of the five quantities that must be positive for a ray that
    passes the element forward (the two roots, the axial direction after the element, the path
    in the glass, the path in air). aperture: an upper bound of the largest squared distance from
    the axis at a face (at an exit face including the height of the point on the tilted face).
    The formulas are those of chart.trace and model.trace."""
    point = np.asarray(point, dtype=float)
    p = [Iv(np.float64(v)) for v in point]
    w, ar, ai = p[0:3], p[3:6], p[6:9]
    cx, cy, qx, qy, g, d = p[9], p[10], p[11], p[12], p[13], p[14]
    index = Iv.fraction(INDEX)
    n2, kappa = index * index, index - 1.0
    qq = qx * qx + qy * qy
    zeta0, h0 = (1.0 - qq).sqrt(), (n2 - qq).sqrt()
    reach = (2.0 * g + d) / zeta0 + 9.0 / h0
    zero = Iv(np.zeros(tau.lo.size))
    x, y = cx - qx * reach + zero, cy - qy * reach + zero
    positive, aperture = INF, 0.0
    for j in range(3):
        cos, sin = cis(w[j] * tau)
        ell = (d + float(DOWN[j]) * (g + 3.0 / index)) * kappa
        ux = (ar[j] * cos - ai[j] * sin) / ell
        uy = (ar[j] * sin + ai[j] * cos) / ell
        uu = (ar[j] * ar[j] + ai[j] * ai[j]) / (ell * ell)
        aperture = max(aperture, float(np.max((x.sq() + y.sq()).hi)))
        h = (n2 - qx * qx - qy * qy).sqrt()
        inc = h - ux * qx - uy * qy
        disc = inc * inc - (1.0 + uu) * (n2 - 1.0)
        positive = min(positive, float(np.min(inc.lo)), float(np.min(disc.lo)))
        if not positive > 0:
            return None, positive, INF
        kick = (n2 - 1.0) / (inc + disc.sqrt())
        zout = h - kick
        path = 3.0 + ux * x + uy * y
        glass = path / inc
        x, y = x + glass * qx, y + glass * qy
        height = ux * x + uy * y
        aperture = max(aperture, float(np.max((x.sq() + y.sq() + height.sq()).hi)))
        air_h = (d if j == 2 else g) - height
        positive = min(positive, float(np.min(zout.lo)), float(np.min(path.lo)), float(np.min(air_h.lo)))
        if not positive > 0:
            return None, positive, INF
        air = air_h / zout
        qx, qy = qx + kick * ux, qy + kick * uy
        x, y = x + air * qx, y + air * qy
    f = Iv(np.stack([x.lo, y.lo], axis=1), np.stack([x.hi, y.hi], axis=1))
    return f, positive, aperture


# ---------------------------------------------------------------------------------------------
def _powers(base, top):
    """[base^0, ..., base^top] for one interval."""
    out = [Iv(np.float64(1.0))]
    for _ in range(top):
        out.append(out[-1] * base)
    return out


def _take(table, e):
    return Iv(np.array([p.lo for p in table])[e], np.array([p.hi for p in table])[e])


def _power(x0, r, e):
    """(x0 + t r)^e at t = 0, its derivative at 0 and its value at 1, for integer arrays e >= 0."""
    top = int(e.max())
    p0, p1 = _powers(Iv(np.float64(x0)), top), _powers(Iv(np.float64(x0)) + float(r), top)
    lower = _take(p0, np.maximum(e - 1, 0))
    return _take(p0, e), Iv(e.astype(float)) * lower * float(r), _take(p1, e)


def _inverse_power(x0, r, e):
    """(x0 - t r)^(-e); needs x0 > r >= 0."""
    if not x0 > r >= 0:
        raise ArithmeticError("lever not bounded away from zero on this box")
    top = int(e.max())
    i0, i1 = Iv(np.float64(x0)).recip(), (Iv(np.float64(x0)) - float(r)).recip()
    p0, p1 = _powers(i0, top + 1), _powers(i1, top)
    return _take(p0, e), Iv(e.astype(float)) * _take(p0, e + 1) * float(r), _take(p1, e)


def box_of(lo, hi):
    """Centre (doubles) and half widths (doubles, rounded up) such that the box [lo, hi] lies in
    centre +- half."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    centre = 0.5 * (lo + hi)
    half = np.where(hi > lo, up(np.maximum(up(hi - centre), up(centre - lo))), 0.0)
    return centre, half


def _norm(x, y):
    """Upper bound of sqrt(x^2 + y^2)."""
    return float(up(np.sqrt((Iv(np.float64(x)).sq() + Iv(np.float64(y)).sq()).hi)))


def remainder(ex, centre, half):
    """Upper bound of the linearization error s(B) of Lemma 7 for the box centre +- half.

    The same sums as bounds.Expansion.bounds, in interval arithmetic. Every term is increasing in
    the centre sizes and in the radii, so upper bounds of those are used."""
    index = Iv.fraction(INDEX)
    kappa = index - 1.0
    a = np.array([_norm(centre[3 + j], centre[6 + j]) for j in range(3)])
    ra = np.array([_norm(half[3 + j], half[6 + j]) for j in range(3)])
    rw = np.array([float(up(half[j] * (1 + 1e-12))) for j in range(3)])        # |tau| <= 1 + 1e-12
    q, rq = _norm(centre[11], centre[12]), _norm(half[11], half[12])
    c, rc = _norm(centre[9], centre[10]), _norm(half[9], half[10])
    g, rg, d, rd = float(centre[13]), float(half[13]), float(centre[14]), float(half[14])
    lever = (Iv(np.float64(d)) + Iv(DOWN) * (Iv(np.float64(g)) + 3.0 / index)) * kappa
    spread = (Iv(np.float64(rd)) + Iv(DOWN) * float(rg)) * kappa
    ell, rell = lever.lo, spread.hi                       # smallest lever, largest change
    tr = ex.radii
    if (np.any(ell <= 2 * rell) or np.any(up(a + ra) * (1 + 1e-12) > float(tr["ru"]) * down(ell - rell))
            or up(q + rq) > float(tr["rq"]) * (1 - 1e-12) or up(c + rc) > float(tr["cmax"]) or up(g + rg) > float(tr["gmax"])
            or up(d + rd) > float(tr["dmax"])):
        raise ArithmeticError("box leaves the domain of the tail bound")
    factors = []
    for j in range(3):
        factors.append(_power(a[j], ra[j], ex.m[:, j]))
        factors.append(_inverse_power(float(ell[j]), float(rell[j]), ex.m[:, j]))
    theta = (Iv(abs(ex.k).astype(float)) * Iv(rw)[None, :]).sum(axis=1)
    theta = Iv(np.maximum(theta.lo, 0.0), theta.hi)       # a sum of non-negative numbers
    factors.append((Iv(np.ones(len(ex.coef))), theta, exp(theta)))
    factors.append(_power(q, rq, ex.pq))
    factors.append(_power(c, rc, ex.pc))
    factors.append(_power(g, rg, ex.pg))
    factors.append(_power(d, rd, ex.pd))
    g0 = g1 = Iv(np.ones(len(ex.coef)))
    for v0, _, v1 in factors:
        g0, g1 = g0 * v0, g1 * v1
    gp = Iv(np.zeros(len(ex.coef)))
    for f, (_, d0, _) in enumerate(factors):
        part = d0
        for other, (v0, _, _) in enumerate(factors):
            if other != f:
                part = part * v0
        gp = gp + part
    coef = Iv(down(ex.coef), up(ex.coef))                 # |coefficient| of an exact fraction, rounded once
    terms = coef * (g1 - g0 - gp)
    rem = Iv(np.maximum(terms.hi, 0.0)).sum().hi
    grow = exp(Iv(rw))
    lead = (Iv(a) * (grow - 1.0 - Iv(rw)) + Iv(ra) * (grow - 1.0)).sum().hi
    tail = float(up(ex.tail * (1 + 1e-12)))
    return float(up(up(lead + rem) + up(2 * tail)))


def native_sup(ex, r, q, c, g, d):
    """Upper bounds of the group sizes of bounds.Expansion.native_sup: |u_j| <= r_j, |q| <= q,
    |c| <= c, gap <= g, distance <= d (doubles). Every term is a product of non-negative powers."""
    size = Iv(down(ex.coef), up(ex.coef))
    for j in range(3):
        size = size * _take(_powers(Iv(np.float64(r[j])), int(ex.m[:, j].max())), ex.m[:, j])
    for base, e in ((q, ex.pq), (c, ex.pc), (g, ex.pg), (d, ex.pd)):
        size = size * _take(_powers(Iv(np.float64(base)), int(e.max())), e)
    tail = float(up(ex.tail * (1 + 1e-12)))

    def total(mask):
        return float(up(size[mask].sum().hi + tail))
    return dict(tone=total(ex.tone), const=total(ex.const), line=[total(m) for m in ex.line])


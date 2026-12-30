"""Interval data for the outer section of the 2026-11-22 whole-field controller.

Outer section.  Shafts at  (theta - beta(tau)) + tau*u,  u = (1, -1, -NU):  the spot is
rho(tau) * exp(i*theta).  rho decreases from the native radius R at tau = 0, so the beam
depth Y(tau) = R - rho(tau) is an increasing coordinate.  A target at depth x gets
tau = T(x) = Y^{-1}(x + e(x)), which puts the beam at depth x + e(x): the radial error is
e(x) by construction.  e is the rim compression profile defined in Profile below.

Everything here is rational or outward dyadic.  Angles in radians, lengths in mm.
"""
from fractions import Fraction as Q
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tracking_limits_2026_11_20"))
import game                                                     # noqa: E402
import optical_tracking as opt                                  # noqa: E402
from optical_tracking import CTX, ONE, ZERO, Jet, magnitude     # noqa: E402

NU = Q(397, 5000)
U = (Q(1), Q(-1), -NU)


def iv(lo, hi=None):
    return CTX.interval(lo, lo if hi is None else hi)


def cos_sin(mid, half):
    """Enclose (cos, sin) over the angle interval mid +- half, |mid| <= 2."""
    c0, s0 = opt.small_rotor(CTX, CTX.interval(Q(mid) / 2))
    c, s = c0 * c0 - s0 * s0, 2 * c0 * s0
    if half:
        d = CTX.interval(-half, half)
        c, s = c + d, s + d
    return c, s


def family_jets(mid, half):
    """Second-order jets in tau of the spot h(tau) = F(tau*u) over tau in mid +- half."""
    poses = []
    for uj in U:
        c, s = cos_sin(uj * mid, abs(uj) * half)
        poses.append((Jet(c, (-(s * uj), ZERO), (-(c * (uj * uj)), ZERO, ZERO)),
                      Jet(s, (c * uj, ZERO), (-(s * (uj * uj)), ZERO, ZERO))))
    (x, y), face2 = opt.trace(poses, (0, 1, 2))
    return x, y, face2


def family_point(tau):
    c = [cos_sin(uj * tau, 0) for uj in U]
    (x, y), _ = opt.trace(c, (0, 1, 2))
    return x, y


def native_radius():
    x, y = family_point(Q(0))
    return x          # y is exactly zero at alignment


class Cell:
    """One tau cell with enclosures of depth, its two derivatives, and the bearing terms."""
    __slots__ = ("lo", "hi", "depth_lo", "depth_hi", "dY", "ddY", "dbeta", "ddbeta", "beta", "rho")


def sweep(tau_edges, R):
    """Certified cells between consecutive tau_edges.  R is the native radius interval."""
    cells = []
    points = [family_point(t) for t in tau_edges]
    radii = [(px * px + py * py).sqrt() for px, py in points]
    for k in range(len(tau_edges) - 1):
        a, b = tau_edges[k], tau_edges[k + 1]
        mid, half = (a + b) / 2, (b - a) / 2
        x, y, _ = family_jets(mid, half)
        xm, ym, _ = family_jets(mid, Q(0))
        if x.v.lo <= 0:
            raise ArithmeticError("the spot of the outer family left the right half plane")
        rsq = x * x + y * y
        rho = rsq.sqrt()
        rsq_m = xm * xm + ym * ym
        rho_m = rsq_m.sqrt()
        span = CTX.interval(-half, half)
        d_rho = rho_m.d[0] + rho.h[0] * span              # mean value form for rho'
        d_rho = CTX.interval(max(d_rho.lower, rho.d[0].lower), min(d_rho.upper, rho.d[0].upper))
        beta_s = (x.v * y.d[0] - y.v * x.d[0]) / rsq.v
        beta_sm = (xm.v * ym.d[0] - ym.v * xm.d[0]) / rsq_m.v
        beta_ss = (x.v * y.h[0] - y.v * x.h[0]) / rsq.v - beta_s * rsq.d[0] / rsq.v
        d_beta = beta_sm + beta_ss * span
        d_beta = CTX.interval(max(d_beta.lower, beta_s.lower), min(d_beta.upper, beta_s.upper))
        c = Cell()
        c.lo, c.hi = a, b
        c.depth_lo = (R - radii[k]).lower               # rho decreases: depth at a is the least
        c.depth_hi = (R - radii[k + 1]).upper
        c.dY, c.ddY = -d_rho, -rho.h[0]
        c.dbeta, c.ddbeta = d_beta, beta_ss
        c.beta = atan_small(y.v / x.v)                    # bearing of the family over the cell
        c.rho = (radii[k + 1].lower, radii[k].upper)
        if c.dY.lower <= 0:
            raise ArithmeticError("depth is not increasing along the outer family")
        cells.append(c)
    return cells


def atan_small(t):
    """Enclose atan over a dyadic interval t with |t| <= 1/2 (alternating series, three terms + remainder)."""
    if magnitude(t) > Q(1, 2):
        raise ArithmeticError("bearing outside the small-angle chart")
    def low_high(v):
        v = Q(v)
        a = abs(v)
        lo = a - a ** 3 / 3 + a ** 5 / 5 - a ** 7 / 7
        hi = a - a ** 3 / 3 + a ** 5 / 5
        return (lo, hi) if v >= 0 else (-hi, -lo)
    return iv(low_high(t.lower)[0], low_high(t.upper)[1])


def _exp_point(t, up, bits=160, terms=40):
    """One-sided bound for exp(t), 0 <= t <= 20, in fixed point with directed rounding."""
    one = 1 << bits
    n, rem = divmod(t.numerator * one, t.denominator)
    if up and rem:
        n += 1
    k = 0
    while n > one >> 1:
        n = (n + 1) >> 1 if up else n >> 1
        k += 1
    total = term = one
    for j in range(1, terms):
        term = term * n // (one * j)
        if up:
            term += 1
        total += term
    if up:
        total += term + 1                 # the tail is below the last term because n/one <= 1/2
    for _ in range(k):
        total = (total * total >> bits) + (1 if up else 0)
    return Q(total, one)


def exp_bounds(t):
    """Rational bounds for exp(t), 0 <= t <= 20."""
    t = Q(t)
    if not 0 <= t <= 20:
        raise ValueError("exponent outside the supported range")
    return _exp_point(t, False), _exp_point(t, True)


class Profile:
    """Rim compression profile e(x), C^{1,1}, built from psi(x) = p0 + gd*x - c0*L*(exp(x/L) - 1).

    [0, xJ]            e = psi^2 - x
    [xJ, xJ + d]       e = e(xJ) + s*((x - xJ) - (x - xJ)^2/(2 d)),  s = e'(xJ)
    [xJ + d, x1]       constant
    [x1, x2]           smoothstep down to zero
    [x2, oo)           zero
    """

    def __init__(self, p0, gd, c0, L, xJ, d, x1, x2):
        self.p0, self.gd, self.c0, self.L, self.xJ, self.d, self.x1, self.x2 = map(Q, (p0, gd, c0, L, xJ, d, x1, x2))
        self.eJ, self.sJ = self._core(self.xJ, self.xJ)[:2]
        end = self.eJ + self.sJ * (self.d / 2)
        self.flat = end

    # psi and its derivatives as intervals over [a, b] within [0, xJ]
    def _psi(self, a, b):
        ea, _ = exp_bounds(a / self.L)
        _, eb = exp_bounds(b / self.L)
        E = iv(ea, eb)
        psi_lo = self.p0 + self.gd * a - self.c0 * self.L * (exp_bounds(a / self.L)[1] - 1)
        psi_hi = self.p0 + self.gd * b - self.c0 * self.L * (exp_bounds(b / self.L)[0] - 1)
        d1 = iv(self.gd) - E * self.c0
        if d1.lower <= 0:
            raise ArithmeticError("psi is not increasing on the profile interval")
        d2 = -(E * (self.c0 / self.L))
        return iv(min(psi_lo, psi_hi), max(psi_lo, psi_hi)), d1, d2

    def _core(self, a, b):
        psi, d1, d2 = self._psi(a, b)
        e = psi * psi - iv(a, b)
        de = psi * d1 * 2 - 1
        dde = d1 * d1 * 2 + psi * d2 * 2
        return e, de, dde

    def eval(self, a, b):
        """Enclosures (e, e', e'') over the depth interval [a, b] (may straddle pieces)."""
        a, b = Q(a), Q(b)
        pieces = []
        knots = [Q(0), self.xJ, self.xJ + self.d, self.x1, self.x2, None]
        for k in range(5):
            lo, hi = knots[k], knots[k + 1]
            aa = max(a, lo)
            bb = b if hi is None else min(b, hi)
            if aa > bb:
                continue
            if k == 0:
                pieces.append(self._core(aa, bb))
            elif k == 1:
                t = iv(aa - self.xJ, bb - self.xJ)
                e = self.eJ + self.sJ * (t - t * t / (2 * self.d))
                pieces.append((e, self.sJ * (1 - t / self.d), -(self.sJ / self.d)))
            elif k == 2:
                pieces.append((self.flat, iv(0), iv(0)))
            elif k == 3:
                w = self.x2 - self.x1
                s = iv((aa - self.x1) / w, (bb - self.x1) / w)
                S, dS, ddS = s * s * 3 - s * s * s * 2, (s - s * s) * 6, (1 - s * 2) * 6
                pieces.append((self.flat * (1 - S), -(self.flat * dS) / w, -(self.flat * ddS) / (w * w)))
            else:
                pieces.append((iv(0), iv(0), iv(0)))
        out = []
        for j in range(3):
            out.append(iv(min(p[j].lower for p in pieces), max(p[j].upper for p in pieces)))
        return tuple(out)

    def xi_bounds(self, x):
        """Enclosure of x + e(x) at a rational point."""
        e, _, _ = self.eval(x, x)
        return x + e.lower, x + e.upper

    def _float_xi(self, x):
        import math
        p0, gd, c0, L = map(float, (self.p0, self.gd, self.c0, self.L))
        xJ, d, x1, x2 = map(float, (self.xJ, self.d, self.x1, self.x2))
        psi = lambda v: p0 + gd * v - c0 * L * (math.exp(v / L) - 1)
        eJ = psi(xJ) ** 2 - xJ
        sJ = 2 * psi(xJ) * (gd - c0 * math.exp(xJ / L)) - 1
        flat = eJ + sJ * d / 2
        if x <= xJ:
            e = psi(x) ** 2 - x
        elif x <= xJ + d:
            t = x - xJ
            e = eJ + sJ * (t - t * t / (2 * d))
        elif x <= x1:
            e = flat
        elif x <= x2:
            s_ = (x - x1) / (x2 - x1)
            e = flat * (1 - (3 * s_ * s_ - 2 * s_ ** 3))
        else:
            e = 0.0
        return x + e

    def invert(self, target, upper, hi=14.0):
        """A rational x >= 0 with x + e(x) <= target (upper=False) or >= target (upper=True).

        Float bisection proposes x; the inequality is then verified in interval arithmetic,
        backing off geometrically until it holds.  x + e(x) is increasing."""
        tgt = float(target)
        a, b = 0.0, hi
        for _ in range(70):
            m = 0.5 * (a + b)
            if self._float_xi(m) < tgt:
                a = m
            else:
                b = m
        guess = 0.5 * (a + b)
        delta = 1e-9
        grid = 1 << 44
        for _ in range(60):
            x = guess + delta if upper else guess - delta
            x = max(Q(0), Q(int(x * grid) + (1 if upper else 0), grid))
            lo, hi_b = self.xi_bounds(x)
            if (upper and lo >= target) or (not upper and hi_b <= target) or (not upper and x == 0):
                return x
            delta *= 4
        raise ArithmeticError("could not bracket the profile inverse")

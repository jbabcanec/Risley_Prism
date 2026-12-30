"""Rigorous midpoint-radius interval arithmetic + first-order interval
forward-mode AD (vectorized, numpy). The deterministic-certificate
machinery: NO statistics anywhere -- every returned radius is a certified
outward bound on the true real-arithmetic quantity, for every point of the
input box simultaneously.

Rigor model (stated assumptions, all deterministic):
  A-fp    IEEE-754 binary64, round-to-nearest. Every primitive +,-,*,/,sqrt
          satisfies fl(x op y) = (x op y)(1+d), |d| <= u = 2^-53. Radius
          expressions are inflated by (1+32u) plus 4u|mid| plus one ulp
          (outward nextafter) plus a 1e-300 underflow guard -- generous
          covers for the handful of roundings in each radius formula.
  A-libm  |fl_sin(x)-sin(x)|, |fl_cos(x)-cos(x)| <= LIBM_ABS = 1e-15
          absolute for |x| <= 1e4, and fl_tan relative-correct to a few ulp
          for |x| <= 1.55. Mainstream libms (glibc, UCRT/Intel) are
          correctly range-reduced with worst known errors ~0.5-2 ulp,
          i.e. ~2e-16 absolute on sin/cos; 1e-15 is a > 4x cover.
          Documented because a closed-source libm is not formally verified;
          swap in crlibm/rlibm for a formally airtight chain.
  A-blas  A float matrix product C = fl(A@B) with inner dimension n
          satisfies |C - A@B| <= 2 n u (|A|@|B|) elementwise, any
          summation order (standard dot-product bound).

Containment contract: for f in {+,-,*,/,sqrt,sin,cos,tan,square}, if the
true inputs lie in mid+-rad then the true output lies in the returned
mid+-rad, and (IvDual) the true directional derivatives lie in the returned
gradient intervals. Division and sqrt raise MarginError when the input
interval does not certify the branch condition (0 excluded / argument > 0):
a MarginError refuses certification of the required margin. An interval
overlapping zero alone does not prove a physical violation; a signed
condition with a negative certified upper bound does.
"""
import numpy as np

U = float(np.finfo(np.float64).eps)   # 2^-52 = 2u; used as a generous unit
LIBM_ABS = 1e-15
TINY = 1e-300
TAN_EDGE = 1.55                       # rad; certified distance from pi/2


class MarginError(Exception):
    """A certified branch/assumption margin failed over the input box."""

    def __init__(self, name, value):
        super().__init__(f"margin '{name}' violated (certified bound "
                         f"{value:.3e})")
        self.name, self.value = name, float(value)


def _up(x):
    return np.nextafter(np.asarray(x, dtype=np.float64), np.inf)


def _dn(x):
    return np.nextafter(np.asarray(x, dtype=np.float64), -np.inf)


def rnd(mid, rad):
    """Outward-round a radius expression: covers the roundings inside the
    radius formula itself (32u relative), the midpoint rounding (4u|mid|),
    and underflow (1e-300)."""
    return _up(rad * (1.0 + 32.0 * U) + 4.0 * U * np.abs(mid) + TINY)


# ------------------------------------------------------- mid-rad primitives
def madd(am, ar, bm, br):
    m = am + bm
    return m, rnd(m, ar + br)


def msub(am, ar, bm, br):
    m = am - bm
    return m, rnd(m, ar + br)


def mmul(am, ar, bm, br):
    m = am * bm
    return m, rnd(m, np.abs(am) * br + np.abs(bm) * ar + ar * br)


def mrecip(bm, br, name='recip'):
    lo = _dn(np.abs(bm) - br)
    if not np.all(lo > 0.0):
        raise MarginError(name, float(np.min(lo)))
    m = 1.0 / bm
    return m, rnd(m, br / (np.abs(bm) * lo))


def mdiv(am, ar, bm, br, name='div'):
    rm, rr = mrecip(bm, br, name)
    return mmul(am, ar, rm, rr)


def msqrt(am, ar, name='sqrt'):
    lo = _dn(am - ar)
    if not np.all(lo >= 0.0):
        raise MarginError(name, float(np.min(lo)))
    m = np.sqrt(am)
    den = np.sqrt(lo) + m
    rad = np.where(ar > 0.0, ar / np.maximum(den, TINY), 0.0)
    return m, rnd(m, rad)


def msin(am, ar):
    m = np.sin(am)
    return m, rnd(m, ar + LIBM_ABS)      # |sin'| <= 1 everywhere


def mcos(am, ar):
    m = np.cos(am)
    return m, rnd(m, ar + LIBM_ABS)


def mtan(am, ar):
    edge = np.abs(am) + ar
    if float(np.max(edge)) >= TAN_EDGE:
        raise MarginError('tan-domain', float(np.max(edge)))
    te = np.tan(edge)
    m = np.tan(am)
    return m, rnd(m, (1.0 + te * te) * ar + LIBM_ABS * (1.0 + m * m))


def ilo(m, r):
    """Certified lower bound of the interval."""
    return _dn(m - r)


def ihi(m, r):
    return _up(m + r)


# ------------------------------------------------------------ interval dual
class IvDual:
    """Interval value + K interval partial derivatives.

    Invariant: vm/vr have ndim >= 1; gm/gr have shape (K,) + vm.shape.
    Scalars are stored with value shape (1,) so numpy broadcasting between
    scalar duals (K,1) and time-series duals (K,T) is always well posed.
    """
    __slots__ = ('vm', 'vr', 'gm', 'gr')

    def __init__(self, vm, vr, gm, gr):
        self.vm = np.atleast_1d(np.asarray(vm, dtype=np.float64))
        self.vr = np.atleast_1d(np.asarray(vr, dtype=np.float64))
        self.gm = np.asarray(gm, dtype=np.float64)
        self.gr = np.asarray(gr, dtype=np.float64)

    # -- constructors ------------------------------------------------------
    @staticmethod
    def const(x, K, rad=0.0):
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        r = np.full_like(x, rad) if np.isscalar(rad) else np.asarray(rad)
        g = np.zeros((K,) + x.shape)
        return IvDual(x, np.atleast_1d(r), g, g.copy())

    @staticmethod
    def param(x, rad, k, K):
        """Scalar parameter x with box half-width rad, seed direction k."""
        gm = np.zeros((K, 1))
        gm[k, 0] = 1.0
        return IvDual([x], [rad], gm, np.zeros((K, 1)))

    @property
    def K(self):
        return self.gm.shape[0]

    def _lift(self, o):
        if isinstance(o, IvDual):
            return o
        return IvDual.const(o, self.K)

    # -- arithmetic --------------------------------------------------------
    def __add__(self, o):
        o = self._lift(o)
        vm, vr = madd(self.vm, self.vr, o.vm, o.vr)
        gm, gr = madd(self.gm, self.gr, o.gm, o.gr)
        return IvDual(vm, vr, gm, gr)

    __radd__ = __add__

    def __sub__(self, o):
        o = self._lift(o)
        vm, vr = msub(self.vm, self.vr, o.vm, o.vr)
        gm, gr = msub(self.gm, self.gr, o.gm, o.gr)
        return IvDual(vm, vr, gm, gr)

    def __rsub__(self, o):
        return self._lift(o).__sub__(self)

    def __neg__(self):
        return IvDual(-self.vm, self.vr, -self.gm, self.gr)

    def __mul__(self, o):
        o = self._lift(o)
        vm, vr = mmul(self.vm, self.vr, o.vm, o.vr)
        g1m, g1r = mmul(self.gm, self.gr, o.vm, o.vr)
        g2m, g2r = mmul(o.gm, o.gr, self.vm, self.vr)
        gm, gr = madd(g1m, g1r, g2m, g2r)
        return IvDual(vm, vr, gm, gr)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        vm, vr = mdiv(self.vm, self.vr, o.vm, o.vr)
        # dq = (da - q db)/b, every factor an enclosure
        qbm, qbr = mmul(vm, vr, o.gm, o.gr)
        nm, nr = msub(self.gm, self.gr, qbm, qbr)
        gm, gr = mdiv(nm, nr, o.vm, o.vr)
        return IvDual(vm, vr, gm, gr)

    def __rtruediv__(self, o):
        return self._lift(o).__truediv__(self)

    # -- elementary functions ---------------------------------------------
    def sq(self):
        return self * self

    def sqrt(self, name='sqrt'):
        vm, vr = msqrt(self.vm, self.vr, name)
        # d(sqrt v) = g/(2 sqrt v); the enclosure of sqrt v is (vm, vr)
        dm, dr = mmul(vm, vr, np.array([2.0]), np.array([0.0]))
        gm, gr = mdiv(self.gm, self.gr, dm, dr, name + '-grad')
        return IvDual(vm, vr, gm, gr)

    def sin(self):
        vm, vr = msin(self.vm, self.vr)
        cm, cr = mcos(self.vm, self.vr)
        gm, gr = mmul(self.gm, self.gr, cm, cr)
        return IvDual(vm, vr, gm, gr)

    def cos(self):
        vm, vr = mcos(self.vm, self.vr)
        sm, sr = msin(self.vm, self.vr)
        gm, gr = mmul(self.gm, self.gr, sm, sr)
        return IvDual(vm, vr, -gm, gr)

    def tan(self):
        vm, vr = mtan(self.vm, self.vr)
        s2m, s2r = madd(*mmul(vm, vr, vm, vr), np.array([1.0]),
                        np.array([0.0]))
        gm, gr = mmul(self.gm, self.gr, s2m, s2r)
        return IvDual(vm, vr, gm, gr)

    def patch(self, bad, dummy=1.0):
        """Replace elements flagged bad by an exact dummy constant. Used for
        masked-out (glitch) samples so branch checks never trip on them;
        patched outputs are meaningless and must stay outside the residual
        mask."""
        bad = np.asarray(bad, dtype=bool)
        return IvDual(np.where(bad, dummy, self.vm),
                      np.where(bad, 0.0, self.vr),
                      np.where(bad, 0.0, self.gm),
                      np.where(bad, 0.0, self.gr))

    # -- certified bounds --------------------------------------------------
    def lower(self):
        return ilo(self.vm, self.vr)

    def upper(self):
        return ihi(self.vm, self.vr)


def mm_slop(Aabs, Babs, n):
    """A-blas elementwise fp-error bound for a float matmul, inner dim n."""
    return (2.0 * n * U) * (Aabs @ Babs)

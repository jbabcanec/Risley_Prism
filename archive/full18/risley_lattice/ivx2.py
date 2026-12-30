"""Second-order rigorous interval AD: value + K interval gradients + K x K
interval Hessians, on the same midpoint-radius primitives and rigor model
as ivx (A-fp, A-libm, A-blas; containment contract per operation).

Purpose: the SECOND-ORDER deterministic certificate (certify_det2). The
first-order certificate encloses the Jacobian over a box and bounds
|C (J(X) - J_mid)| by |C| |J_rad| -- a product of absolute values that
loses the cancellation encoded in C J_mid = I, i.e. up to the condition
number (measured: 3e2-1e4 on the battery). With the Hessian available,
J(theta) - J_mid = H_mid (theta - x) + O(r^2) is split into an EXACT
midpoint product C H_mid (cancellation preserved, A-blas error only) and
an interval remainder that is one order smaller.

Containment contract: for f in {+,-,*,/,sqrt,sin,cos,tan,square}, if the
true inputs lie in the input enclosures (value, gradient, Hessian), the
true outputs lie in the returned enclosures. Hessian identities used
(all exact calculus; interval evaluation of every factor):
  (uv)''    = u v'' + v u'' + u' (x) v' + v' (x) u'
  (u/v)''   = (u'' - w' (x) v' - v' (x) w' - w v'') / v,   w = u/v
  (sqrt u)'' = (u'' - 2 w' (x) w') / (2 w),                w = sqrt u
  (sin u)'' = cos u  u'' - sin u  u' (x) u'
  (cos u)'' = -sin u u'' - cos u  u' (x) u'
  (tan u)'' = (1 + w^2) (u'' + 2 w  u' (x) u'),            w = tan u
"""
import numpy as np

from .ivx import (madd, msub, mmul, mdiv, msqrt, msin, mcos, mtan, ilo, ihi)


_TRIU = {}


def triu(K):
    """Row/column index arrays of the packed upper triangle (k <= l)."""
    if K not in _TRIU:
        _TRIU[K] = np.triu_indices(K)
    return _TRIU[K]


def _outer(am, ar, bm, br):
    """(K,T) x (K,T) -> packed (K(K+1)/2, T) enclosure of a_k b_l, k<=l.
    Hessians are symmetric, so only the upper triangle is carried."""
    i0, i1 = triu(am.shape[0])
    return mmul(am[i0], ar[i0], bm[i1], br[i1])


def _outer_sym(am, ar, bm, br):
    """Packed enclosure of a_k b_l + a_l b_k."""
    i0, i1 = triu(am.shape[0])
    m1, r1 = mmul(am[i0], ar[i0], bm[i1], br[i1])
    m2, r2 = mmul(bm[i0], br[i0], am[i1], ar[i1])
    return madd(m1, r1, m2, r2)


def unpack(hp, K):
    """Packed (P, ...) upper triangle -> full symmetric (K, K, ...)."""
    i0, i1 = triu(K)
    out = np.empty((K, K) + hp.shape[1:], dtype=hp.dtype)
    out[i0, i1] = hp
    out[i1, i0] = hp
    return out


class IvDual2:
    """Interval value (vm, vr), gradient (gm, gr) of shape (K,)+v.shape and
    Hessian (hm, hr) PACKED as the upper triangle, shape (K(K+1)/2,)+v.shape
    (symmetric; unpack() restores (K,K,...)). Scalars carry value shape
    (1,) so numpy broadcasting against time series (T,) is well posed."""
    __slots__ = ('vm', 'vr', 'gm', 'gr', 'hm', 'hr')

    def __init__(self, vm, vr, gm, gr, hm, hr):
        self.vm = np.atleast_1d(np.asarray(vm, dtype=np.float64))
        self.vr = np.atleast_1d(np.asarray(vr, dtype=np.float64))
        self.gm = np.asarray(gm, dtype=np.float64)
        self.gr = np.asarray(gr, dtype=np.float64)
        self.hm = np.asarray(hm, dtype=np.float64)
        self.hr = np.asarray(hr, dtype=np.float64)

    # -- constructors ------------------------------------------------------
    @staticmethod
    def const(x, K, rad=0.0):
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        r = np.full_like(x, rad) if np.isscalar(rad) else np.asarray(rad)
        g = np.zeros((K,) + x.shape)
        h = np.zeros((K * (K + 1) // 2,) + x.shape)
        return IvDual2(x, np.atleast_1d(r), g, g.copy(), h, h.copy())

    @staticmethod
    def param(x, rad, k, K):
        gm = np.zeros((K, 1))
        gm[k, 0] = 1.0
        P = K * (K + 1) // 2
        return IvDual2([x], [rad], gm, np.zeros((K, 1)),
                       np.zeros((P, 1)), np.zeros((P, 1)))

    @property
    def K(self):
        return self.gm.shape[0]

    def _lift(self, o):
        if isinstance(o, IvDual2):
            return o
        return IvDual2.const(o, self.K)

    # -- arithmetic --------------------------------------------------------
    def __add__(self, o):
        o = self._lift(o)
        vm, vr = madd(self.vm, self.vr, o.vm, o.vr)
        gm, gr = madd(self.gm, self.gr, o.gm, o.gr)
        hm, hr = madd(self.hm, self.hr, o.hm, o.hr)
        return IvDual2(vm, vr, gm, gr, hm, hr)

    __radd__ = __add__

    def __sub__(self, o):
        o = self._lift(o)
        vm, vr = msub(self.vm, self.vr, o.vm, o.vr)
        gm, gr = msub(self.gm, self.gr, o.gm, o.gr)
        hm, hr = msub(self.hm, self.hr, o.hm, o.hr)
        return IvDual2(vm, vr, gm, gr, hm, hr)

    def __rsub__(self, o):
        return self._lift(o).__sub__(self)

    def __neg__(self):
        return IvDual2(-self.vm, self.vr, -self.gm, self.gr, -self.hm, self.hr)

    def __mul__(self, o):
        o = self._lift(o)
        vm, vr = mmul(self.vm, self.vr, o.vm, o.vr)
        g1m, g1r = mmul(self.gm, self.gr, o.vm, o.vr)
        g2m, g2r = mmul(o.gm, o.gr, self.vm, self.vr)
        gm, gr = madd(g1m, g1r, g2m, g2r)
        h1m, h1r = mmul(self.hm, self.hr, o.vm, o.vr)
        h2m, h2r = mmul(o.hm, o.hr, self.vm, self.vr)
        h3m, h3r = _outer_sym(self.gm, self.gr, o.gm, o.gr)
        hm, hr = madd(*madd(h1m, h1r, h2m, h2r), h3m, h3r)
        return IvDual2(vm, vr, gm, gr, hm, hr)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        vm, vr = mdiv(self.vm, self.vr, o.vm, o.vr)
        # w' = (u' - w v') / v
        tm, tr = mmul(vm, vr, o.gm, o.gr)
        nm, nr = msub(self.gm, self.gr, tm, tr)
        gm, gr = mdiv(nm, nr, o.vm, o.vr)
        # w'' = (u'' - (w' (x) v' + v' (x) w') - w v'') / v
        s1m, s1r = _outer_sym(gm, gr, o.gm, o.gr)
        s2m, s2r = mmul(vm, vr, o.hm, o.hr)
        n2m, n2r = msub(*msub(self.hm, self.hr, s1m, s1r), s2m, s2r)
        hm, hr = mdiv(n2m, n2r, o.vm, o.vr)
        return IvDual2(vm, vr, gm, gr, hm, hr)

    def __rtruediv__(self, o):
        return self._lift(o).__truediv__(self)

    # -- elementary functions ---------------------------------------------
    def sq(self):
        return self * self

    def sqrt(self, name='sqrt'):
        vm, vr = msqrt(self.vm, self.vr, name)
        dm, dr = mmul(vm, vr, np.array([2.0]), np.array([0.0]))
        gm, gr = mdiv(self.gm, self.gr, dm, dr, name + '-grad')
        # w'' = (u'' - 2 w' (x) w') / (2 w)
        om, orr = _outer_sym(gm, gr, gm, gr)           # = 2 w' (x) w'
        nm, nr = msub(self.hm, self.hr, om, orr)
        hm, hr = mdiv(nm, nr, dm, dr, name + '-hess')
        return IvDual2(vm, vr, gm, gr, hm, hr)

    def sin(self):
        sm, sr = msin(self.vm, self.vr)
        cm, cr = mcos(self.vm, self.vr)
        gm, gr = mmul(self.gm, self.gr, cm, cr)
        om, orr = _outer(self.gm, self.gr, self.gm, self.gr)
        h1m, h1r = mmul(self.hm, self.hr, cm, cr)
        h2m, h2r = mmul(om, orr, sm, sr)
        hm, hr = msub(h1m, h1r, h2m, h2r)
        return IvDual2(sm, sr, gm, gr, hm, hr)

    def cos(self):
        sm, sr = msin(self.vm, self.vr)
        cm, cr = mcos(self.vm, self.vr)
        gm, gr = mmul(self.gm, self.gr, sm, sr)
        om, orr = _outer(self.gm, self.gr, self.gm, self.gr)
        h1m, h1r = mmul(self.hm, self.hr, sm, sr)
        h2m, h2r = mmul(om, orr, cm, cr)
        hm, hr = madd(h1m, h1r, h2m, h2r)
        return IvDual2(cm, cr, -gm, gr, -hm, hr)

    def tan(self):
        vm, vr = mtan(self.vm, self.vr)
        dm, dr = madd(*mmul(vm, vr, vm, vr), np.array([1.0]),
                      np.array([0.0]))                  # 1 + w^2
        gm, gr = mmul(self.gm, self.gr, dm, dr)
        # w'' = (1 + w^2) (u'' + 2 w u' (x) u')
        om, orr = _outer(self.gm, self.gr, self.gm, self.gr)
        twm, twr = mmul(vm, vr, np.array([2.0]), np.array([0.0]))
        qm, qr = mmul(om, orr, twm, twr)
        nm, nr = madd(self.hm, self.hr, qm, qr)
        hm, hr = mmul(nm, nr, dm, dr)
        return IvDual2(vm, vr, gm, gr, hm, hr)

    def patch(self, bad, dummy=1.0):
        bad = np.asarray(bad, dtype=bool)
        return IvDual2(np.where(bad, dummy, self.vm),
                       np.where(bad, 0.0, self.vr),
                       np.where(bad, 0.0, self.gm),
                       np.where(bad, 0.0, self.gr),
                       np.where(bad, 0.0, self.hm),
                       np.where(bad, 0.0, self.hr))

    # -- certified bounds --------------------------------------------------
    def lower(self):
        return ilo(self.vm, self.vr)

    def upper(self):
        return ihi(self.vm, self.vr)

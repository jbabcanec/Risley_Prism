"""Experimental variable-projection completion; canonical model verifies output.

The four affine geometry coordinates are eliminated by bounded least squares.
A batched complex-step derivative of the smooth Snell map supplies the reduced
Jacobian, including the residual-dependent variable-projection term. This is a
candidate finder. It does not replace the deterministic interval certificate.
"""
import numpy as np
from scipy.optimize import least_squares, lsq_linear
from .model import LO, HI, RG, SRC, THK, DT

LINEAR = np.array([12, 13, 16, 17])
NONLINEAR = np.array([i for i in range(18) if i not in LINEAR])


def affine_geometry(theta, n_points=200, time_limit=10.0):
    """Return b, A for F(theta) = b + A @ theta[LINEAR].

    Accepts one 18-vector or a batch. Implements the mathematical ray map in
    fmodel.py with core's TIR clipping, using direction ratios instead of the
    arccos/tan round trip. Floating-point parity is checked by the experiment;
    only the canonical vec2pat residual is used to accept a recovery.
    """
    theta = np.asarray(theta)
    single = theta.ndim == 1
    v = np.atleast_2d(theta)
    dtype = np.result_type(v.dtype, float)
    t = np.arange(0, time_limit, time_limit/n_points)[:n_points]
    ang = 2*np.pi*v[:, :3, None]*t + np.pi/180*v[:, 6:9, None]
    tilt = np.tan(np.pi/180*v[:, 3:6, None])
    u, w = np.cos(ang)*tilt, np.sin(ang)*tilt
    norm = np.sqrt(1 + u*u + w*w)
    zs = np.array([[SRC, 0, 0, 0], [SRC+THK, 0, 0, 0],
                   [SRC+THK, 0, 1, 0], [SRC+2*THK, 0, 1, 0],
                   [SRC+2*THK, 0, 2, 0], [SRC+3*THK, 0, 2, 0],
                   [SRC+3*THK, 1, 2, 0]])
    nr = np.stack((1/v[:, 9:12], v[:, 9:12]), axis=-1).reshape(-1, 6)
    b = np.empty((len(v), 2*len(t)), dtype=dtype)
    A = np.zeros((len(v), 2*len(t), 4), dtype=dtype)
    for axis, (primary, secondary) in enumerate(((u, w), (w, u))):
        q = np.sqrt(1+secondary*secondary)
        sinphi = np.zeros((len(v), 7, len(t)), dtype=dtype)
        cosphi = np.ones_like(sinphi)
        slopes = np.zeros_like(sinphi)
        sinphi[:, 1:6:2] = primary/norm
        cosphi[:, 1:6:2] = q/norm
        slopes[:, 1:6:2] = primary/q
        tangent = np.tan(np.pi/180*v[:, 14+axis, None])
        p = np.zeros((len(v), len(t), 4), dtype=dtype)
        p[:, :, 0] = SRC*tangent
        p[:, :, 3] = 1
        z = np.broadcast_to(zs[0], p.shape)
        for j in range(6):
            sn = np.sqrt(1+tangent*tangent)
            si0, si2 = tangent/sn, 1/sn
            s, c = sinphi[:, j], cosphi[:, j]
            nn = nr[:, j, None]
            cy = -c*si0-s*si2
            rad = 1-(nn*cy)**2
            # The derivative of the clipped branch is zero away from TIR.
            positive = rad.real > 0
            sqv = np.where(positive, np.sqrt(np.where(positive, rad, 1)), 0)
            sf0 = -nn*c*cy-s*sqv
            sf2 = -nn*s*cy+c*sqv
            if np.any(np.abs(sf2.real) < 1e-12):
                raise ValueError("Grazing propagation")
            tangent = sf0/sf2
            slope = slopes[:, j+1]
            den = 1-slope*tangent
            if np.any(np.abs(den.real) < 1e-12):
                raise ValueError("Grazing intersection")
            step = (zs[j+1] + slope[:, :, None]*p-z)/den[:, :, None]
            p = p + step*tangent[:, :, None]
            z = zs[j+1] + slope[:, :, None]*p
        b[:, axis::2] = p[:, :, 0]
        A[:, axis::2, :2] = p[:, :, 1:3]
        A[:, axis::2, 2+axis] = p[:, :, 3]
    return (b[0], A[0]) if single else (b, A)


class ProjectedResidual:
    """Bounded variable projection with its full local active-set Jacobian."""
    def __init__(self, x0, target, mask, n_points, time_limit, lo=LO, hi=HI):
        self.x0 = np.asarray(x0).copy()
        self.target, self.mask = np.asarray(target), np.asarray(mask, dtype=bool)
        self.n_points, self.time_limit = n_points, time_limit
        self.lo, self.span = lo[LINEAR], (hi-lo)[LINEAR]
        self._q = None

    def fun(self, q):
        if self._q is not None and np.array_equal(q, self._q):
            return self.residual
        v = self.x0.copy()
        v[NONLINEAR] = q
        b, A = affine_geometry(v, self.n_points, self.time_limit)
        a = A[self.mask]*self.span
        rhs = (self.target-b-A@self.lo)[self.mask]
        g = np.linalg.lstsq(a, rhs, rcond=None)[0]
        active = np.zeros(4, dtype=int)
        if np.any(g < 0) or np.any(g > 1):
            fit = lsq_linear(a, rhs, bounds=(0.0, 1.0),
                             method="bvls", tol=1e-12)
            g, active = fit.x, fit.active_mask
        v[LINEAR] = self.lo + self.span*g
        self._q, self.v, self.a = q.copy(), v, a
        self.free = active == 0
        self.residual = a@g-rhs
        return self.residual

    def jac(self, q):
        self.fun(q)
        h = 1e-25
        vv = np.broadcast_to(self.v, (len(NONLINEAR), 18)).astype(complex).copy()
        vv[np.arange(len(NONLINEAR)), NONLINEAR] += 1j*h
        b, A = affine_geometry(vv, self.n_points, self.time_limit)
        db, dA = b.imag/h, A.imag/h
        D = (db + dA@self.v[LINEAR])[:, self.mask].T
        if self.free.any():
            af = self.a[:, self.free]
            Q, R = np.linalg.qr(af, mode="reduced")
            # r = F-y: derivative is P_perp D - A(A^T A)^-1 (dA)^T r.
            dAf = dA[:, self.mask][:, :, self.free]*self.span[self.free]
            correction = np.einsum("kmi,m->ik", dAf, self.residual)
            D = D-Q@(Q.T@D)-Q@np.linalg.solve(R.T, correction)
        return D


def trf_separable(x0, target_flat, rmask, lo, hi, fixed9=None,
                  max_nfev=2000, n_pts=None, time_limit=None):
    """Experimental completion followed by exact canonical-model polish."""
    from .solve import trf
    if fixed9 is not None:
        return trf(x0, target_flat, rmask, lo, hi, fixed9, max_nfev,
                   n_pts, time_limit)
    n_pts = len(rmask)//2 if n_pts is None else n_pts
    time_limit = n_pts*DT if time_limit is None else time_limit
    x0 = np.clip(x0, lo, hi)
    projected = ProjectedResidual(x0, target_flat, rmask, n_pts, time_limit,
                                  lo, hi)
    try:
        fit = least_squares(
            projected.fun, x0[NONLINEAR], jac=projected.jac,
            bounds=(lo[NONLINEAR], hi[NONLINEAR]), x_scale=RG[NONLINEAR],
            ftol=1e-12, xtol=1e-12, gtol=1e-12,
            max_nfev=min(max_nfev, 250))
        projected.fun(fit.x)
        return trf(projected.v, target_flat, rmask, lo, hi,
                   max_nfev=min(max_nfev, 100), n_pts=n_pts,
                   time_limit=time_limit)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return trf(x0, target_flat, rmask, lo, hi,
                   max_nfev=max_nfev, n_pts=n_pts, time_limit=time_limit)

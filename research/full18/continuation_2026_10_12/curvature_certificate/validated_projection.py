"""Outward-rounded projection of interval optical jets.

All supplied binary64 entries of C are interpreted as exact dyadic numbers.
Only basic IEEE-754 binary64 operations are used here, with nextafter after
each multiplication/addition; no BLAS reduction or statistical bound is used.
Input interval validity is the separate optical compiler's obligation.
"""
import numpy as np


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


def sum_up(x, axis=-1):
    x = np.moveaxis(np.asarray(x, dtype=float), axis, 0)
    out = np.zeros(x.shape[1:])
    for term in x:
        out = up(out + term)
    return out


def project(C, lower, upper):
    """Enclose C @ interval-array, contracting its first (sample) axis."""
    C = np.asarray(C, dtype=float)
    lower, upper = np.asarray(lower), np.asarray(upper)
    assert lower.shape == upper.shape and C.shape[1] == lower.shape[0]
    assert np.all(np.isfinite(C)) and np.all(np.isfinite(lower))
    assert np.all(np.isfinite(upper)) and np.all(lower <= upper)
    shape = (C.shape[0],) + lower.shape[1:]
    lo, hi = np.zeros(shape), np.zeros(shape)
    for k in range(C.shape[1]):
        c = C[:, k].reshape((C.shape[0],) + (1,)*(lower.ndim-1))
        a, b = c*lower[k], c*upper[k]
        lo = down(lo + down(np.minimum(a, b)))
        hi = up(hi + up(np.maximum(a, b)))
    return lo, hi


def abs_upper(lower, upper):
    return np.maximum(np.abs(lower), np.abs(upper))


def certify(C, J_lower, J_upper, H_lower, H_upper, eta=1e-8):
    """Return rowwise full-box curvature and fixed-radius certificate tests.

    J is the exact-center normalized Jacobian; H encloses the Hessian on the
    WHOLE original box. Y=0 because this one-witness theorem uses y0=F(theta0),
    and evaluates the full family y0+h with ||h|| <= eta. No recovery iterate
    or measured-data consistency conclusion follows from this routine.
    """
    jlo, jhi = project(C, J_lower, J_upper)
    ident = np.eye(C.shape[0])
    defect = abs_upper(down(ident-jhi), up(ident-jlo))
    Z = sum_up(defect)
    hlo, hhi = project(C, H_lower, H_upper)
    habs = abs_upper(hlo, hhi)
    H = sum_up(sum_up(habs, axis=2), axis=1)
    L = sum_up(np.abs(C))
    # Parse the hard allowance as a conservative binary64 upper endpoint.
    eta_up = np.nextafter(float(eta), np.inf)
    noise = up(L*eta_up)
    q = up(Z+H)
    selfmap = up(up(noise+Z)+up(H/2))
    return dict(Z=Z, H=H, L=L, noise=noise, q=q, selfmap=selfmap,
                projected_H_lower=hlo, projected_H_upper=hhi,
                projected_J_lower=jlo, projected_J_upper=jhi,
                passes=bool(np.all(q < 1) and np.all(selfmap <= 1)))

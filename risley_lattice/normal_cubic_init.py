"""Source-independent normal-incidence inverse of physical cubic coefficients.

The three linear and ten cubic coefficients determine finitely many proposals
through one scalar quintic and explicit formulas.  This does not equate a
finite-grid polynomial projection with the exact optical Taylor coefficients.
All branches are checked; no branch is clipped into the native prior.
"""
from itertools import product

import numpy as np
from numpy.polynomial import Polynomial

from .model import LO, HI
from .quadratic_init import QuadraticSeedError

CUBIC_POWERS = tuple(sorted(p for p in product(range(4), repeat=3) if sum(p) == 3))


def normal_cubic_readout(linear, cubic, *, root_imag_tolerance=1e-8):
    """Return numerical in-prior normal cubic shape8 proposals and diagnostics.

    linear=(l1,l2,l3); cubic is a mapping from cubic exponent triples to
    coefficients, or ten values in CUBIC_POWERS order.  Returned coordinates
    are A1..3,n1..3,d_W,gap.  Offsets and incidence are not inputs.  Incidence
    zero is a preseed assumption, not calibrated hardware.  An off-normal
    physical completion must release both beam directions and offsets.
    """
    linear = np.asarray(linear, dtype=float)
    try:
        values = np.asarray([cubic[p] for p in CUBIC_POWERS] if isinstance(cubic, dict)
                            else cubic, dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise QuadraticSeedError('Expected all ten cubic coefficients') from exc
    if linear.shape != (3,) or values.shape != (10,) or not np.isfinite(np.r_[linear, values]).all():
        raise QuadraticSeedError('Expected three finite linear and ten cubic coefficients')
    if np.any(linear == 0):
        raise QuadraticSeedError('Cubic chart needs three nonzero linear rotor coefficients')
    if not np.isscalar(root_imag_tolerance) or not np.isfinite(root_imag_tolerance) or root_imag_tolerance < 0:
        raise QuadraticSeedError('Expected a finite nonnegative root tolerance')
    q = dict(zip(CUBIC_POWERS, values))
    l1, l2, l3 = linear
    S = q[(0, 0, 3)] / l3**3
    if not np.isfinite(S) or S <= 0:
        raise QuadraticSeedError('Last self-cubic ratio is not positive')
    U = q[(0, 1, 2)] / (l2*l3**2)
    V = q[(0, 2, 1)] / (l2**2*l3)
    u, v = U/S, V/S
    n = Polynomial([0., 1.])
    c, K = n-1, n*n-n+1
    D = u*K + 2*c
    polynomial = v*n*(3*n+1)**2*K - 3*(n+1)*D**2 + 2*c*(3*n+1)*D
    if not np.isfinite(polynomial.coef).all() or np.max(np.abs(polynomial.coef)) == 0:
        raise QuadraticSeedError('Degenerate or nonfinite last-index polynomial')
    try:
        roots = polynomial.roots()
    except np.linalg.LinAlgError as exc:
        raise QuadraticSeedError('Numerical quintic root calculation failed') from exc
    proposals, rejected = [], []
    for root in roots:
        if abs(root.imag) > root_imag_tolerance*max(1., abs(root.real)):
            continue
        n3 = float(root.real)
        if not LO[11] <= n3 <= HI[11]:
            continue
        try:
            contrast, kval = n3-1, n3*n3-n3+1
            denom = u*kval+2*contrast
            if denom == 0:
                raise QuadraticSeedError('Zero last lever-ratio denominator')
            ratio = contrast*(3*n3+1)/denom
            d = np.sqrt(kval/(2*contrast**2*S))
            lever2 = ratio*d
            gap = lever2-d-3/n3
            W = q[(1, 0, 2)]/(l1*l3**2)
            denom1 = 2+2*contrast*d*d*W
            if denom1 == 0:
                raise QuadraticSeedError('Zero first lever denominator')
            lever1 = d*(3*n3+1)/denom1
            middle_plate = lever1-d-2*gap-3/n3
            if middle_plate <= 0:
                raise QuadraticSeedError('Nonpositive reconstructed middle-plate term')
            n2 = 3/middle_plate
            levers = np.array([lever1, lever2, d])
            if np.any(levers <= 0):
                raise QuadraticSeedError('Nonpositive reconstructed propagation lever')
            B = linear/levers
            M1 = d+2*gap+3/n2**3+3/n3**3
            k1 = 2*q[(3, 0, 0)]/(l1*B[0]**2)-M1/lever1
            if not np.isfinite(k1) or k1 <= 0:
                raise QuadraticSeedError('Invalid first-index reciprocal ratio')
            n1 = (2*k1+1+np.sqrt(4*k1+1))/(2*k1)
            glass = np.array([n1, n2, n3])
            amplitudes = B/(glass-1)
            shape8 = np.r_[amplitudes, glass, d, gap]
            lo = np.r_[np.sin(np.deg2rad(LO[3:6])), LO[9:14]]
            hi = np.r_[np.sin(np.deg2rad(HI[3:6])), HI[9:14]]
            if not np.isfinite(shape8).all() or np.any(shape8 < lo) or np.any(shape8 > hi):
                raise QuadraticSeedError('Cubic branch is outside the native shape prior')
            proposals.append(dict(shape8=shape8, wedge_sines=amplitudes,
                                  glass=glass, d=float(d), gap=float(gap),
                                  last_index_polynomial_residual=float(abs(polynomial(n3))),
                                  last_index_derivative=float(polynomial.deriv()(n3))))
        except (ValueError, FloatingPointError, ZeroDivisionError) as exc:
            rejected.append(dict(last_index=n3, reason=str(exc)))
    return proposals, dict(status='NORMAL_CUBIC_PROPOSALS' if proposals else 'NO_NORMAL_CUBIC_BRANCH',
                            polynomial_coefficients_ascending=polynomial.coef.tolist(),
                            root_count=len(roots), rejected=rejected,
                            root_coverage_certified=False, unused_cubic_coefficients_checked=False,
                            physical_validity_checked=False, accuracy_certified=False,
                            scope='Exact-coefficient normal chart only; no optical compatibility checked')

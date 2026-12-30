"""Point and two-system checks on the exact rational clock t_k=k/20.

The numerical initializer uses binary64 sample times. These checks explicitly
enclose rational times so they can share the clock of the exact optical graph.
They use fmodel's independent-axis physics and ivx arithmetic assumptions.
"""
from fractions import Fraction

import numpy as np

from .fmodel import _c, _trace_axis, _DEG, _TWO_PI
from .ivx import IvDual, MarginError, msub, ihi, ilo
from .model import LO, HI


def rational_times(n_points):
    """Midpoints and outward radii containing the exact times k/20."""
    if type(n_points) is not int or n_points < 1:
        raise ValueError('n_points must be a positive integer')
    exact = [Fraction(k, 20) for k in range(n_points)]
    mid = np.array([float(t) for t in exact])
    rad = np.array([np.nextafter(float(abs(t-Fraction.from_float(float(m)))),
                                np.inf) if t != Fraction.from_float(float(m)) else 0.
                    for t, m in zip(exact, mid)])
    return mid, rad


def _parameters(theta):
    if np.iscomplexobj(theta):
        raise ValueError('Parameters must be real')
    x = np.asarray(theta, dtype=float)
    if x.shape != (18,) or not np.isfinite(x).all() or np.any(x < LO) or np.any(x > HI):
        raise ValueError('Expected a finite in-prior 18-vector')
    return x


def forward_point_ideal(theta, n_points):
    """Enclose every sample and all branch guards on the ideal 20 Hz clock."""
    theta = _parameters(theta)
    t, tr = rational_times(n_points)
    tc = IvDual.const(t, 0, tr)
    pv = [IvDual.const(value, 0) for value in theta]
    deg, twopi = _c(_DEG, 0, exact=False), _c(_TWO_PI, 0, exact=False)
    cs, sn = [], []
    for i in range(3):
        ang = (pv[i]*twopi)*tc + pv[6+i]*deg
        if np.max(ihi(abs(ang.vm), ang.vr)) > 1e4:
            raise MarginError('libm-argument-domain', -1.)
        tx = (pv[3+i]*deg).tan()
        cs.append(ang.cos()*tx)
        sn.append(ang.sin()*tx)
    margins = {'tir': np.inf, 'fwd': np.inf, 'graze': np.inf}
    bad = np.zeros(n_points, dtype=bool)
    px = _trace_axis(0, t, cs, sn, pv[9:12], pv[13], pv[12], pv[14], pv[16], margins, bad)
    py = _trace_axis(0, t, sn, cs, pv[9:12], pv[13], pv[12], pv[15], pv[17], margins, bad)
    fm, fr = np.empty(2*n_points), np.empty(2*n_points)
    fm[0::2], fm[1::2] = px.vm, py.vm
    fr[0::2], fr[1::2] = px.vr, py.vr
    return fm, fr, margins


def _record(pattern, eta):
    if np.iscomplexobj(pattern):
        raise ValueError('Observations must be real')
    y = np.asarray(pattern, dtype=float)
    if y.ndim != 2 or y.shape[1] != 2 or len(y) < 1 or not np.isfinite(y).all():
        raise ValueError('Expected a nonempty finite (n_samples, 2) record')
    if isinstance(eta, (bool, complex)) or np.ndim(eta) != 0 or not np.isfinite(eta) or eta < 0:
        raise ValueError('eta must be a finite nonnegative hard error bound')
    return y


def assess_point_ideal(theta, pattern, *, eta):
    """Physical existence/compatibility check on every actual observation."""
    x, y = _parameters(theta), _record(pattern, eta)
    result = dict(grid='ideal_k_over_20', all_samples=True, n_samples=len(y),
                  eta=float(eta), parameters=x.tolist(), status='inconclusive',
                  arithmetic_assumptions='ivx A-fp and A-libm')
    try:
        fm, fr, margins = forward_point_ideal(x, len(y))
    except MarginError as exc:
        return dict(result, status='proved_incompatible' if getattr(exc, 'proved_violation', False)
                    else 'inconclusive', physical_branch='proved_invalid' if
                    getattr(exc, 'proved_violation', False) else 'inconclusive', reason=str(exc))
    dm, dr = msub(fm, fr, y.ravel(), 0.)
    upper = float(np.max(ihi(abs(dm), dr)))
    lower = float(np.max(np.maximum(0., ilo(abs(dm), dr))))
    status = 'proved_compatible' if upper <= eta else 'proved_incompatible' if lower > eta else 'inconclusive'
    return dict(result, status=status, physical_branch='certified', margins=margins,
                residual_upper=upper, residual_lower=lower)


def certify_actual_pair_ideal(a, b, pattern, *, eta, tolerance):
    """Prove actual-record impossibility only from two full-record witnesses."""
    a, b = _parameters(a), _parameters(b)
    y = _record(pattern, eta)
    if np.iscomplexobj(tolerance):
        raise ValueError('Tolerance must be real')
    tol = np.broadcast_to(np.asarray(tolerance, dtype=float), (18,)).copy()
    if not np.isfinite(tol).all() or np.any(tol <= 0):
        raise ValueError('Tolerance must be finite and positive')
    checks = [assess_point_ideal(x, y, eta=eta) for x in (a, b)]
    dm, dr = msub(a, 0., b, 0.)
    floors = np.maximum(0., np.nextafter(.5*np.maximum(0., ilo(abs(dm), dr)), -np.inf))
    compatible = all(c['status'] == 'proved_compatible' for c in checks)
    physical = all(c.get('physical_branch') == 'certified' for c in checks)
    return dict(ok=physical, grid='ideal_k_over_20', n_points=len(y),
                retained_samples=len(y), all_samples=True, endpoints=[a.tolist(), b.tolist()],
                endpoint_checks=checks, coordinate_floors=floors.tolist(),
                exceeds_tolerance=(floors > tol).tolist(), eta=float(eta),
                observation_bounds=[c.get('residual_upper') for c in checks],
                ambiguous_actual_observation=compatible,
                actual_accuracy_impossible=bool(compatible and np.any(floors > tol)),
                scope='actual observations, original prior, exact rational 20 Hz sample clock',
                arithmetic_assumptions='ivx A-fp and A-libm')

"""Verified exclusion of a nonlinear box with all four affine coordinates free.

The mathematical forward map is exactly affine in d_W, gap, bm_px, bm_py.
Its branch conditions depend only on the other fourteen coordinates. Interval
AD at the affine-prior center therefore encloses beta(q) and A(q) for the
entire affine prior. No physical parameter is calibrated or supplied as truth.

Coefficient enclosures inherit fmodel/ivx's A-fp and A-libm assumptions. The
final linear inequalities use exact rational arithmetic on the stored binary64
numbers: the numerical LP proposes multipliers but contributes no guarantee.
This is a regional exclusion primitive, not a global inverse or search policy.
"""
from fractions import Fraction

import numpy as np

from .fmodel import forward_iv
from .ivx import mmul
from .model import LO, HI, N_PAR

LINEAR = np.array([12, 13, 16, 17])
NONLINEAR = np.array([j for j in range(N_PAR) if j not in LINEAR])


def _rat(value):
    return Fraction.from_float(float(value))


def _float_up(value):
    result = float(value)
    if not np.isfinite(result):
        raise ValueError('Nonfinite rational-to-float bound')
    return float(np.nextafter(result, np.inf)) if _rat(result) < value else result


def _float_down(value):
    result = float(value)
    if not np.isfinite(result):
        raise ValueError('Nonfinite rational-to-float bound')
    return float(np.nextafter(result, -np.inf)) if _rat(result) > value else result


def _dot(a, b):
    return sum((_rat(x) * _rat(y) for x, y in zip(a, b)), Fraction(0))


def _fraction_record(value):
    return {'numerator': str(value.numerator), 'denominator': str(value.denominator)}


def affine_relaxation(center, radii, pattern, eta, *, time_limit=10.0):
    """Enclose all feasible (q,z) over a nonlinear box and full affine prior.

    center/radii are native 18-vectors. Linear center entries are ignored;
    linear radii must be zero because that uncertainty is retained in the LP.
    The resulting normalization may outward-enlarge the affine prior by a
    rounding unit. Such enlargement is conservative for exclusion.
    A failed interval physical margin propagates as a refusal, not exclusion.
    """
    center = np.asarray(center, dtype=float)
    radii = np.asarray(radii, dtype=float)
    pattern = np.asarray(pattern, dtype=float)
    if (center.shape != (18,) or radii.shape != (18,) or
            not np.isfinite(center).all() or not np.isfinite(radii).all() or
            np.any(radii < 0) or np.any(radii[LINEAR] != 0)):
        raise ValueError('Expected finite 18-vectors and nonnegative nonlinear radii')
    if (pattern.ndim != 2 or pattern.shape[1] != 2 or len(pattern) < 1 or
            not np.isfinite(pattern).all() or not np.isfinite(time_limit) or time_limit <= 0):
        raise ValueError('Invalid pattern or sampling grid')
    if np.ndim(eta) != 0 or not np.isfinite(eta) or eta < 0:
        raise ValueError('eta must be a finite nonnegative hard error bound')
    times = np.arange(0, time_limit, time_limit / len(pattern))[:len(pattern)]
    if len(times) != len(pattern) or not np.isfinite(times).all():
        raise ValueError('Sampling grid does not have the requested finite length')
    # ivx's elementary-function error contract is bounded to |argument|<=1e4.
    # Check its domain before asking that evaluator for a proof. 22/7 is an
    # exact rational upper bound on pi; timestamps are the same binary64 data
    # used by forward_iv, interpreted here as exact rationals.
    pi_upper = Fraction(22, 7)
    max_time = max(map(_rat, abs(times)))
    for j in range(3):
        angle_upper = (2*pi_upper*(_rat(abs(center[j]))+_rat(radii[j]))*max_time
                       + pi_upper*(_rat(abs(center[j+6]))+_rat(radii[j+6]))/180)
        if angle_upper >= 10000:
            raise ValueError('Rotor argument exceeds the ivx A-libm certification domain')
    c = np.array([float((_rat(lo) + _rat(hi)) / 2)
                  for lo, hi in zip(LO[LINEAR], HI[LINEAR])])
    scale = np.array([_float_up(max(_rat(cc) - _rat(lo), _rat(hi) - _rat(cc)))
                      for lo, hi, cc in zip(LO[LINEAR], HI[LINEAR], c)])
    point = center.copy()
    point[LINEAR] = c
    beta, beta_radius, jm, jr, margins = forward_iv(
        point, radii, n_points=len(pattern), time_limit=time_limit)
    matrix, matrix_radius = mmul(jm[:, LINEAR], jr[:, LINEAR], scale[None, :], 0.)
    if not all(np.isfinite(a).all() for a in (beta, beta_radius, matrix, matrix_radius)):
        raise ValueError('Coefficient enclosure is not finite')
    target = pattern.ravel()
    d, e0, epsilon, hp, hm = [], [], [], [], []
    for i in range(len(target)):
        exact_d = _rat(target[i]) - _rat(beta[i])
        di = float(exact_d)
        error = (_rat(beta_radius[i]) + sum(map(_rat, matrix_radius[i]), Fraction(0))
                 + abs(exact_d - _rat(di)))
        # Every outward-bound float is thereafter an exact rational LP input.
        ei = _float_up(error)
        eps = _float_up(_rat(ei) + _rat(eta))
        d.append(di); e0.append(ei); epsilon.append(eps)
        hp.append(_float_up(_rat(di) + _rat(eps)))
        hm.append(_float_up(-_rat(di) + _rat(eps)))
    return dict(center=point, nonlinear_radii=radii.copy(), affine_center=c,
                affine_scale=scale, matrix=matrix, matrix_radius=matrix_radius,
                beta=beta, beta_radius=beta_radius, d=np.array(d), e0=np.array(e0),
                epsilon=np.array(epsilon), G=np.vstack((matrix, -matrix)),
                h=np.array(hp + hm), eta=float(eta), margins=margins,
                n_points=len(pattern), time_limit=float(time_limit),
                arithmetic='Coefficient intervals: ivx A-fp/A-libm; final linear checks: exact rational',
                scope='Full affine prior over this nonlinear box, on this sampled mathematical branch')


def verify_dual(relaxation, multipliers, objective=None):
    """Exact Proposition 2 check; arbitrary finite nonnegative multipliers.

    With objective=None, a strictly negative bound proves infeasibility.
    Otherwise returns a certified upper bound on objective @ z over the LP.
    """
    lam = np.asarray(multipliers, dtype=float)
    G, h = relaxation['G'], relaxation['h']
    if lam.shape != h.shape or not np.isfinite(lam).all() or np.any(lam < 0):
        raise ValueError('Multipliers must be finite and componentwise nonnegative')
    a = np.zeros(4) if objective is None else np.asarray(objective, dtype=float)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError('Expected a finite four-coordinate objective')
    gt = [_dot(G[:, j], lam) for j in range(4)]
    bound = _dot(lam, h) + sum((abs(_rat(a[j]) - gt[j]) for j in range(4)), Fraction(0))
    return dict(excluded=bool(objective is None and bound < 0),
                upper_bound=_float_up(bound), exact_bound=_fraction_record(bound),
                nonnegative_multipliers=True,
                criterion='lambda*h + ||a-G^T lambda||_1; exact rational sign')


def verify_residual_direction(relaxation, direction):
    """Exact Proposition 3 support bound for every q and affine z in the box."""
    v = np.asarray(direction, dtype=float)
    M, d, e0 = relaxation['matrix'], relaxation['d'], relaxation['e0']
    if v.shape != d.shape or not np.isfinite(v).all() or not np.any(v != 0):
        raise ValueError('Expected a finite, nonzero observation-space direction')
    denominator = sum((abs(_rat(x)) for x in v), Fraction(0))
    numerator = (abs(_dot(v, d)) - sum((abs(_dot(M[:, j], v)) for j in range(4)), Fraction(0))
                 - _dot(abs(v), e0))
    lower = max(Fraction(0), numerator / denominator)
    return dict(excluded=bool(lower > _rat(relaxation['eta'])),
                residual_lower_bound=_float_down(lower), exact_lower=_fraction_record(lower),
                criterion='(|v*d|-||M^T v||_1-|v|*e0)/||v||_1; exact rational')


def propose_minimax_dual(relaxation, *, time_limit=20.):
    """Five-variable minimax LP proposes a dual direction; no acceptance here."""
    from scipy.optimize import linprog
    M, d, e0 = relaxation['matrix'], relaxation['d'], relaxation['e0']
    upper = np.array([_float_up(_rat(x) + _rat(e)) for x, e in zip(d, e0)])
    lower = np.array([_float_up(-_rat(x) + _rat(e)) for x, e in zip(d, e0)])
    inequalities = np.vstack((np.column_stack((M, -np.ones(len(d)))),
                              np.column_stack((-M, -np.ones(len(d))))))
    fit = linprog([0., 0., 0., 0., 1.], A_ub=inequalities,
                  b_ub=np.concatenate((upper, lower)),
                  bounds=[(-1., 1.)] * 4 + [(0., None)], method='highs',
                  options={'time_limit': float(time_limit)})
    info = dict(success=bool(fit.success), status=int(fit.status), message=str(fit.message))
    if not fit.success:
        return None, info
    lam = np.maximum(0., -np.asarray(fit.ineqlin.marginals, dtype=float))
    info.update(numerical_minimax=float(fit.fun), numerical_z=fit.x[:4].tolist())
    return lam, info


def certify_affine_exclusion(center, radii, pattern, eta, *, time_limit=10., lp_time_limit=20.):
    """Build one interval relaxation, propose a dual, and verify it exactly."""
    relaxation = affine_relaxation(center, radii, pattern, eta, time_limit=time_limit)
    lam, proposal = propose_minimax_dual(relaxation, time_limit=lp_time_limit)
    result = dict(excluded=False, proposal=proposal, dual=None, support=None,
                  multipliers=None, direction=None)
    if lam is not None:
        result['multipliers'] = lam
        result['dual'] = verify_dual(relaxation, lam)
        m = len(relaxation['d'])
        direction = lam[:m] - lam[m:]
        if np.any(direction != 0):
            result['direction'] = direction
            result['support'] = verify_residual_direction(relaxation, direction)
        result['excluded'] = result['dual']['excluded'] or bool(
            result['support'] is not None and result['support']['excluded'])
    return result, relaxation

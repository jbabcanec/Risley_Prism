"""A priori uniform recovery on an explicitly declared 18-parameter box.

The domain and constants are certified before observations are supplied.
For every truth in that domain and every hard bounded observation error,
the projected iteration has a proved finite iteration/error budget. This
does not certify that a truth belongs to a user-supplied domain, nor exclude
competitors outside it. The full original prior is one possible input.

Physics: independent-axis fmodel, exact sample times k/20. Arithmetic uses
the existing ivx A-fp/A-libm/A-blas contract; fallback updates use exact
integer dyadic intervals. No statistical or empirical success bound enters.
"""
from __future__ import annotations

from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path

import numpy as np

from .decision_clock import rational_times, forward_point_ideal
from .fmodel import _c, _DEG, _TWO_PI, _trace_axis
from .ivx import U, TINY, _up, ihi, msub, rnd, MarginError
from .ivx2 import IvDual2, unpack
from .model import LO, HI, NAMES


MODEL = 'independent_axis'
CLOCK = 'ideal_k_over_20'
SCHEMA = 'uniform_declared_domain_18.v1'


def _q(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('Boolean values are not numeric inputs')
    if isinstance(value, Q):
        return value
    if isinstance(value, (int, np.integer)):
        return Q(int(value))
    if isinstance(value, np.floating) and value.dtype.itemsize > 8:
        raise ValueError('Extended-precision numbers require explicit exact rational conversion')
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return Q.from_float(float(value))
    raise ValueError('Expected a finite real integer, float, or Fraction')


def _pair(value):
    return [value.numerator, value.denominator]


def _upper_float(value):
    result = float(value)
    if not np.isfinite(result):
        raise ArithmeticError('Finite binary64 upper bound unavailable')
    if Q(result) < value:
        result = float(np.nextafter(result, np.inf))
    return result


def _vector(values, name, *, positive=False):
    raw = np.asarray(values)
    if raw.shape != (18,) or raw.dtype.kind not in 'iuf':
        raise ValueError(name+' must be a real 18-vector')
    array = np.asarray(raw, dtype=float).copy()
    if not np.isfinite(array).all() or (positive and np.any(array <= 0)):
        raise ValueError(name+' must be finite'+(' and strictly positive' if positive else ''))
    return array


def _tolerances(values):
    if isinstance(values, (int, float, Q, np.number)):
        result = [_q(values)]*18
    else:
        if len(values) != 18:
            raise ValueError('tolerance must be scalar or length 18')
        result = [_q(v) for v in values]
    if any(v <= 0 for v in result):
        raise ValueError('Every native tolerance must be positive')
    return result


def _sources():
    root = Path(__file__).resolve().parent
    names = ('uniform18.py', 'decision_clock.py', 'fmodel.py', 'ivx.py',
             'ivx2.py', 'model.py', 'validated_arithmetic.py')
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _seal(value):
    value['certificate_sha256'] = _digest(value)
    return value


def _positive_product(a, b):
    dimension = a.shape[-1]
    return _up((a@b)*(1+8*dimension*U)+(dimension+1)*TINY)


def _positive_sum(a, axis):
    dimension = a.shape[axis]
    return _up(a.sum(axis=axis)*(1+4*dimension*U)+(dimension+1)*TINY)


def _matmul_slop(a, b):
    """Use an outward positive product for the BLAS error coefficient."""
    n = a.shape[-1]
    return _up((2*n*U)*_positive_product(a, b)+TINY)


def ideal_box18(center, radii, count):
    """Second-order enclosure on the exact rational observation clock."""
    t, tr = rational_times(count)
    tc = IvDual2.const(t, 18, tr)
    pv = [IvDual2.param(center[j], radii[j], j, 18) for j in range(18)]
    deg = _c(_DEG, 18, exact=False, cls=IvDual2)
    twopi = _c(_TWO_PI, 18, exact=False, cls=IvDual2)
    cs, sn = [], []
    for j in range(3):
        angle = (pv[j]*twopi)*tc+pv[6+j]*deg
        if np.max(ihi(abs(angle.vm), angle.vr)) > 1e4:
            raise MarginError('libm-argument-domain', -1.)
        tangent = (pv[3+j]*deg).tan()
        cs.append(angle.cos()*tangent)
        sn.append(angle.sin()*tangent)
    margins = {'tir': np.inf, 'fwd': np.inf, 'graze': np.inf}
    bad = np.zeros(count, dtype=bool)
    axes = (
        _trace_axis(18, t, cs, sn, pv[9:12], pv[13], pv[12], pv[14], pv[16], margins, bad, cls=IvDual2),
        _trace_axis(18, t, sn, cs, pv[9:12], pv[13], pv[12], pv[15], pv[17], margins, bad, cls=IvDual2))
    f, fr = np.empty(2*count), np.empty(2*count)
    j, jr = np.empty((2*count, 18)), np.empty((2*count, 18))
    h, hr = np.empty((2*count, 18, 18)), np.empty((2*count, 18, 18))
    for axis, value in enumerate(axes):
        f[axis::2], fr[axis::2] = value.vm, value.vr
        j[axis::2], jr[axis::2] = value.gm.T, value.gr.T
        h[axis::2] = np.moveaxis(unpack(value.hm, 18), 2, 0)
        hr[axis::2] = np.moveaxis(unpack(value.hr, 18), 2, 0)
    return dict(F=f, Fr=fr, J=j, Jr=jr, H=h, Hr=hr, margins=margins)


def _domain(center, radii):
    lower = [Q(float(c))-Q(float(r)) for c, r in zip(center, radii)]
    upper = [Q(float(c))+Q(float(r)) for c, r in zip(center, radii)]
    if any(a < Q(float(lo)) or b > Q(float(hi)) for a, b, lo, hi in zip(lower, upper, LO, HI)):
        raise ValueError('Declared exact center +/- radii must lie within the original native prior')
    full = all(a == Q(float(lo)) and b == Q(float(hi)) for a, b, lo, hi in zip(lower, upper, LO, HI))
    return lower, upper, full


def _exact_beta(K, weight):
    w = [Q(float(v)) for v in weight]
    return max(sum(Q(float(v))*wj for v, wj in zip(row, w))/wi for row, wi in zip(K, w))


def certify_uniform18(center, radii, *, count=200, tolerance=Q(1, 1000),
                      preconditioner=None, max_iterations=10000):
    """Compile a uniform sufficient regime without reading an observation.

    A failed inequality returns OUTSIDE_CERTIFIED_REGIME, not impossibility.
    For a proper subdomain, the guarantee is conditional on membership in
    that explicitly declared domain; it is never a full-prior certificate.
    """
    center = _vector(center, 'center')
    radii = _vector(radii, 'radii', positive=True)
    tolerances = _tolerances(tolerance)
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError('count must be an integer from 1 to 10000')
    if type(max_iterations) is not int or not 1 <= max_iterations <= 100000:
        raise ValueError('max_iterations must be an integer from 1 to 100000')
    lower, upper, full = _domain(center, radii)
    result = dict(schema=SCHEMA, status='OUTSIDE_CERTIFIED_REGIME', certified=False,
        model=MODEL, clock=CLOCK, count=count, all_samples=True, unknown_coordinates=18,
        native_names=list(NAMES), center=center.tolist(), radii=radii.tolist(),
        domain_lower_exact=list(map(_pair, lower)), domain_upper_exact=list(map(_pair, upper)),
        tolerance_exact=list(map(_pair, tolerances)), max_iterations=max_iterations,
        full_original_prior=full, domain_membership_must_be_independently_justified=not full,
        global_original_prior_accuracy_proved=False, observations_read=False,
        scope='every hardware point in the declared domain and every bounded observation error',
        assumptions=['truth belongs to declared domain', 'every sample error <= eta',
                     'each iteration meets the checked arithmetic error budget',
                     'ivx:A-fp', 'ivx:A-libm', 'ivx:A-blas'],
        finite_iteration_bound_assumes_checked_arithmetic_budget=True,
        arithmetic_precision_guaranteed_at_fixed_cap=False,
        finite_wall_clock_bound_proved=False, source_hashes=_sources())
    try:
        point = ideal_box18(center, np.zeros(18), count)
        box = ideal_box18(center, radii, count)
    except MarginError as exc:
        result['reason'] = 'uniform physical/interval condition not certified: '+str(exc)
        return _seal(result)
    J = point['J']
    if preconditioner is None:
        scale = np.maximum(np.linalg.norm(J, axis=0), 1e-30)
        C = np.linalg.pinv(J/scale, rcond=1e-14)/scale[:, None]
    else:
        C = np.asarray(preconditioner)
        if C.shape != (18, 2*count) or C.dtype.kind not in 'iuf' or not np.isfinite(C).all():
            raise ValueError('preconditioner must be a finite real 18 by 2*count matrix')
        C = np.asarray(C, dtype=float)
    absolute = abs(C)
    defect = C@J-np.eye(18)
    E = _up((abs(defect)+_positive_product(absolute, point['Jr'])
             +_matmul_slop(absolute, abs(J))+8*U*(abs(defect)+1))*(1+16*U)+TINY)
    H = point['H'].reshape(2*count, -1)
    G = _up(abs(C@H)+_matmul_slop(absolute, abs(H))+TINY).reshape(18, 18, 18)
    Herror = _up((box['Hr']+abs(box['H']-point['H'])
                  +8*U*(abs(box['H'])+abs(point['H'])))*(1+8*U)+TINY)
    K = _up((E+_positive_product(G, radii)
             +_positive_product(absolute, _positive_product(Herror, radii)))*(1+8*U)+TINY)
    kappa = _positive_sum(absolute, axis=1)
    if not np.isfinite(K).all() or not np.isfinite(kappa).all():
        result['reason'] = 'uniform derivative majorant exceeded finite arithmetic'
        return _seal(result)
    weights = [radii]
    if np.all(kappa > 0):
        weights.append(kappa)
    try:
        eigenvalues, vectors = np.linalg.eig(K)
        v = abs(vectors[:, int(np.argmax(abs(eigenvalues)))].real)
        v = np.maximum(v, max(float(v.max())*1e-12, 1e-200))
        if np.isfinite(v).all() and np.all(v > 0):
            weights.append(v)
    except np.linalg.LinAlgError:
        pass
    weight = min(weights, key=lambda w: _exact_beta(K, w))
    beta = _exact_beta(K, weight)
    result.update(K=K.tolist(), weight=weight.tolist(), preconditioner=C.tolist(),
                  kappa=kappa.tolist(), beta_exact=_pair(beta), beta_upper=_upper_float(beta),
                  margins={k: float(v) for k, v in box['margins'].items()})
    if beta >= 1:
        result['reason'] = 'uniform contraction inequality beta < 1 did not close'
        return _seal(result)
    w = [Q(float(v)) for v in weight]
    target = min(t/wi for t, wi in zip(tolerances, w))
    gamma = max(Q(float(v))/wi for v, wi in zip(kappa, w))
    if gamma <= 0:
        raise ArithmeticError('A contractive full-dimensional inverse must have positive noise gain')
    eta = target*(1-beta)/(4*gamma)
    round_budget = [wi*target*(1-beta)/4 for wi in w]
    decay = max(Q(float(v))/wi for v, wi in zip(radii, w))
    iteration_bound = 0
    while decay > target/4 and iteration_bound < max_iterations:
        decay = Q(_upper_float(beta*decay))
        iteration_bound += 1
    if decay > target/4:
        result['reason'] = 'declared finite iteration budget is insufficient'
        return _seal(result)
    # Every returned iterate is binary64. Reserve more than the worst
    # domain-wide coordinate representation/projection spacing; increasing
    # internal precision cannot repair an output type that is too coarse.
    representation = [128*Q(float(U))*(abs(Q(float(c)))+Q(float(r))+1)
                      for c, r in zip(center, radii)]
    result['representation_error_reserve_exact'] = list(map(_pair, representation))
    if iteration_bound and any(b <= floor for b, floor in zip(round_budget, representation)):
        result['reason'] = 'uniform binary64 representation reserve exceeds the arithmetic budget'
        return _seal(result)
    result.update(status='CERTIFIED_DECLARED_DOMAIN_REGIME', certified=True,
        eta_max_exact=_pair(eta), eta_max_display=float(eta), eta_max_closed=True,
        round_budget_exact=list(map(_pair, round_budget)), iteration_bound=iteration_bound,
        weighted_target_exact=_pair(target), weighted_noise_gain_exact=_pair(gamma),
        uniform_final_error_bound_exact=[_pair(wi*(decay+target/2)) for wi in w],
        reason='uniform contraction, noise and finite iteration bounds proved',
        global_original_prior_accuracy_proved=full)
    return _seal(result)


def verify_uniform18(certificate):
    """Fresh optical replay; a caller-provided status/hash is never proof."""
    if not isinstance(certificate, dict):
        raise ValueError('Expected a uniform18 certificate object')
    proof = dict(certificate)
    seal = proof.pop('certificate_sha256', None)
    if seal != _digest(proof) or proof.get('source_hashes') != _sources():
        raise ValueError('Changed uniform18 certificate or source')
    if proof.get('schema') != SCHEMA or proof.get('model') != MODEL or proof.get('clock') != CLOCK:
        raise ValueError('Wrong uniform18 certificate scope')
    fresh = certify_uniform18(proof['center'], proof['radii'], count=proof['count'],
        tolerance=[Q(*v) for v in proof['tolerance_exact']],
        preconditioner=proof.get('preconditioner'), max_iterations=proof['max_iterations'])
    if fresh != certificate:
        raise ValueError('Uniform18 certificate does not match fresh optical replay')
    return fresh


def _projection(raw_intervals, preferred, lower, upper):
    values, errors = [], []
    for (lo, hi), proposal, a, b in zip(raw_intervals, preferred, lower, upper):
        low_float, high_float = float(a), float(b)
        if Q(low_float) < a:
            low_float = float(np.nextafter(low_float, np.inf))
        if Q(high_float) > b:
            high_float = float(np.nextafter(high_float, -np.inf))
        if low_float > high_float:
            raise ArithmeticError('Declared domain has no binary64 interior output')
        value = float(np.clip(proposal, low_float, high_float))
        left, right = max(a, min(b, lo)), max(a, min(b, hi))
        error = max(abs(Q(value)-left), abs(Q(value)-right))
        values.append(value)
        errors.append(error)
    return np.asarray(values), errors


def _fast_update(x, y, C, lower, upper):
    fm, fr, _ = forward_point_ideal(x, len(y)//2)
    rm, rr = msub(fm, fr, y, 0.)
    cm = C@rm
    cr = _up(_positive_product(abs(C), rr)+_matmul_slop(abs(C), abs(rm))+TINY)
    raw = x-cm
    radius = rnd(raw, cr)
    intervals = [(Q(float(m))-Q(float(r)), Q(float(m))+Q(float(r))) for m, r in zip(raw, radius)]
    return _projection(intervals, raw, lower, upper)


def _dyadic_forward(x, count, bits):
    """Exact same six-interface trace using integer outward arithmetic."""
    from .validated_arithmetic import DyadicContext
    ctx = DyadicContext(bits)
    one, zero = ctx.interval(1), ctx.interval(0)
    pv = [ctx.interval(Q(float(v))) for v in x]
    wedges = [ctx.sincos_turns(Q(float(x[3+j]))/360) for j in range(3)]
    tangents = [s/c for s, c in wedges]
    beams = [ctx.sincos_turns(Q(float(x[14+j]))/360) for j in range(2)]
    beam_tangents = [s/c for s, c in beams]
    zs = [ctx.interval(6)]
    for distance in (ctx.interval(3), pv[13], ctx.interval(3), pv[13], ctx.interval(3), pv[12]):
        zs.append(zs[-1]+distance)
    outputs = []
    for k in range(count):
        rotor = [ctx.sincos_turns(Q(float(x[j]))*Q(k, 20)+Q(float(x[6+j]))/360) for j in range(3)]
        for axis in range(2):
            faces = []
            for j in range(3):
                s, c = rotor[j]
                u, w = (c*tangents[j], s*tangents[j]) if axis == 0 else (s*tangents[j], c*tangents[j])
                q = (one+w*w).sqrt()
                norm = (one+u*u+w*w).sqrt()
                faces.append((u/norm, q/norm, u/q))
            sphi = [zero, faces[0][0], zero, faces[1][0], zero, faces[2][0]]
            cphi = [one, faces[0][1], one, faces[1][1], one, faces[2][1]]
            slopes = [zero, faces[0][2], zero, faces[1][2], zero, faces[2][2], zero]
            ratios = [one/pv[9], pv[9], one/pv[10], pv[10], one/pv[11], pv[11]]
            tangent = beam_tangents[axis]
            p, z = pv[16+axis]+6*tangent, zs[0]
            for interface in range(6):
                normal = (one+tangent*tangent).sqrt()
                si0, si2 = tangent/normal, one/normal
                cy = -cphi[interface]*si0-sphi[interface]*si2
                radicand = one-(ratios[interface]*cy)*(ratios[interface]*cy)
                if radicand.lower <= 0:
                    raise ArithmeticError('Dyadic refraction margin not certified')
                root = radicand.sqrt()
                sf0 = -ratios[interface]*cphi[interface]*cy-sphi[interface]*root
                sf2 = -ratios[interface]*sphi[interface]*cy+cphi[interface]*root
                if sf2.lower <= 0:
                    raise ArithmeticError('Dyadic forward margin not certified')
                tangent = sf0/sf2
                step = (zs[interface+1]+slopes[interface+1]*p-z)/(one-slopes[interface+1]*tangent)
                p, z = p+step*tangent, z+step
            outputs.append(p)
    return ctx, outputs


def _precise_update(x, y, C, lower, upper, bits):
    ctx, values = _dyadic_forward(x, len(y)//2, bits)
    residuals = [v-ctx.interval(Q(float(data))) for v, data in zip(values, y)]
    intervals, preferred = [], []
    for coordinate, row in enumerate(C):
        correction = ctx.interval(0)
        for coefficient, residual in zip(row, residuals):
            correction += ctx.interval(Q(float(coefficient)))*residual
        raw = ctx.interval(Q(float(x[coordinate])))-correction
        intervals.append((raw.lower, raw.upper))
        preferred.append(float(raw.midpoint))
    return _projection(intervals, preferred, lower, upper)


def solve_uniform18(pattern, certificate, *, eta, max_precision_bits=512):
    """Recover with a checked a priori error/iteration budget on its domain.

    The estimate encloses every compatible truth in the declared domain.
    It need not itself fit all observations within eta. Domain membership
    and observation consistency are explicit assumptions, not inferred here.
    """
    proof = verify_uniform18(certificate)
    if not proof['certified']:
        return dict(status='OUTSIDE_CERTIFIED_REGIME', certified=False, can_recover=None,
                    reason=proof['reason'], certificate_sha256=proof['certificate_sha256'])
    eta = _q(eta)
    if eta < 0:
        raise ValueError('eta must be nonnegative')
    if eta > Q(*proof['eta_max_exact']):
        return dict(status='OUTSIDE_CERTIFIED_REGIME', certified=False, can_recover=None,
                    reason='declared noise exceeds the sufficient bound',
                    eta_max_exact=proof['eta_max_exact'], certificate_sha256=proof['certificate_sha256'])
    if type(max_precision_bits) is not int or not 64 <= max_precision_bits <= 4096:
        raise ValueError('max_precision_bits must be from 64 to 4096')
    raw = np.asarray(pattern)
    if raw.shape != (proof['count'], 2) or raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all():
        raise ValueError('Observations must match the certified finite sample array')
    if raw.dtype.kind == 'f' and raw.dtype.itemsize > 8:
        raise ValueError('Observations require explicit binary64 conversion and its error allowance')
    y = np.asarray(raw, dtype=float).ravel()
    if raw.dtype.kind in 'iu' and any(Q(int(v)) != Q(float(m)) for v, m in zip(raw.ravel(), y)):
        raise ValueError('Integer observation would change during binary64 conversion')
    x = np.asarray(proof['center'], dtype=float)
    C = np.asarray(proof['preconditioner'], dtype=float)
    lower, upper = ([Q(*v) for v in proof[key]] for key in ('domain_lower_exact', 'domain_upper_exact'))
    K = [[Q(float(v)) for v in row] for row in proof['K']]
    kappa = [Q(float(v)) for v in proof['kappa']]
    target = [Q(*v) for v in proof['tolerance_exact']]
    budget = [Q(*v) for v in proof['round_budget_exact']]
    bound = [Q(float(v)) for v in proof['radii']]
    weight = [Q(float(v)) for v in proof['weight']]
    beta = Q(*proof['beta_exact'])
    target_weighted = Q(*proof['weighted_target_exact'])
    gamma = Q(*proof['weighted_noise_gain_exact'])
    decay = max(v/w for v, w in zip(bound, weight))
    stationary = gamma*eta/(1-beta)+target_weighted/4
    history = []
    for step in range(proof['iteration_bound']+1):
        if all(b <= t for b, t in zip(bound, target)):
            return dict(status='SOLVED_ON_DECLARED_DOMAIN', certified=True, can_recover=True,
                parameters=x.tolist(), native_error_bounds_exact=list(map(_pair, bound)),
                native_error_bounds=[_upper_float(v) for v in bound], iterations=step,
                iteration_bound=proof['iteration_bound'], history=history,
                model=MODEL, clock=CLOCK, unknown_coordinates=18,
                full_original_prior=proof['full_original_prior'],
                global_original_prior_accuracy_proved=proof['full_original_prior'],
                observation_consistency_assumed=True, estimate_compatibility_proved=False,
                domain_membership_must_be_independently_justified=not proof['full_original_prior'],
                scope=proof['scope'], assumptions=proof['assumptions'],
                certificate_sha256=proof['certificate_sha256'], fresh_optical_certificate_replay=True)
        if step == proof['iteration_bound']:
            break
        updated, arithmetic_error = _fast_update(x, y, C, lower, upper)
        bits = 0
        if any(a > b for a, b in zip(arithmetic_error, budget)):
            bits = min(128, max_precision_bits)
            while True:
                try:
                    updated, arithmetic_error = _precise_update(x, y, C, lower, upper, bits)
                    if all(a <= b for a, b in zip(arithmetic_error, budget)):
                        break
                except (ArithmeticError, ValueError, ZeroDivisionError):
                    # Failed interval margins at this precision do not
                    # exclude a physical system or authorize a step.
                    pass
                if bits == max_precision_bits:
                    return dict(status='UNRESOLVED', certified=False, can_recover=None,
                        reason='arithmetic precision budget exhausted; not an impossibility proof',
                        iterations=step, certificate_sha256=proof['certificate_sha256'])
                bits = min(2*bits, max_precision_bits)
        new_bound = [sum(a*b for a, b in zip(row, bound))+gain*eta+error
                     for row, gain, error in zip(K, kappa, arithmetic_error)]
        # The exact weighted theorem supplies a second bound whose decay
        # uses precisely the outward recurrence used to budget iterations.
        # Thus rounding of the vector recurrence cannot invalidate N.
        decay = Q(_upper_float(beta*decay))
        bound = [min(Q(_upper_float(v)), wi*(decay+stationary))
                 for v, wi in zip(new_bound, weight)]
        x = updated
        history.append(dict(step=step+1, error_upper=max(map(_upper_float, bound)),
                            arithmetic_bits=bits))
    return dict(status='UNRESOLVED', certified=False, can_recover=None,
        reason='runtime enclosure did not meet target within the certified iteration budget',
        certificate_sha256=proof['certificate_sha256'], iterations=proof['iteration_bound'])

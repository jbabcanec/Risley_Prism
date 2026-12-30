"""Uniform deterministic bounds over an explicitly declared hardware box.

The certificate quantifies over ALL parameters in that box and ALL hard
noise vectors. It does not exclude parameters outside the declared box.
Second-order interval AD retains cancellation in C H(center). All reported
upper bounds use the deterministic A-fp/A-libm/A-blas contract of ivx.
"""
import numpy as np
from .ivx import U, TINY, _up, _dn, mm_slop, MarginError, rnd
from .poc2_verify import box_enclosure, point_enclosure


def positive_sum(a, axis=None):
    terms = a.size if axis is None else a.shape[axis]
    return _up(np.sum(a, axis=axis)*(1+4*terms*U)+(terms+1)*TINY)


def positive_product(a, b):
    dimension = a.shape[-1]
    return _up((a@b)*(1+8*dimension*U)+(dimension+1)*TINY)


def weighted_beta(K, weight):
    return float(np.max(_up(positive_product(K, weight)/weight)))


def prepare(center, count=200, preconditioner='pinv'):
    center = np.asarray(center, float)
    point = box_enclosure(center, np.zeros(14), count, order=2)
    J = point['J']
    # Normalize columns only to propose a numerically useful inverse. The
    # certificate below accepts any finite C and verifies its defect.
    scale = np.maximum(np.linalg.norm(J, axis=0), 1e-30)
    C = np.linalg.pinv(J/scale, rcond=1e-14)/scale[:, None]
    if preconditioner == 'minimax':
        from .minimax import minimax_left_inverse
        C, _, _ = minimax_left_inverse(J)
    elif preconditioner != 'pinv':
        raise ValueError('unknown preconditioner')
    absolute = abs(C)
    rows = len(J)
    defect = C@J-np.eye(14)
    E0 = _up((abs(defect)+positive_product(absolute, point['Jr'])
              +mm_slop(absolute, abs(J), rows)+8*U*(abs(defect)+1))*(1+16*U))
    H = point['H'].reshape(rows, -1)
    product = C@H
    G = _up(abs(product)+mm_slop(absolute, abs(H), rows)).reshape(14, 14, 14)
    return dict(center=center, count=count, point=point, C=C, Cabs=absolute,
                E0=E0, G=G, kappa=positive_sum(absolute, axis=1))


def uniform_certificate(core, radii, tolerance=.001):
    radii = np.asarray(radii, float)
    eps = _dn(np.broadcast_to(np.asarray(tolerance, float), (14,)).copy())
    if radii.shape != (14,) or np.any(radii <= 0) or not np.isfinite(radii).all():
        raise ValueError('strictly positive hardware radii required')
    if np.any(eps <= 0) or not np.isfinite(eps).all():
        raise ValueError('strictly positive finite target tolerances required')
    if np.any(_up(core['center']-radii) > _dn(core['center']+radii)):
        return dict(certified=False, reason='hardware box narrower than output arithmetic', radii=radii)
    try:
        box = box_enclosure(core['center'], radii, core['count'], order=2)
    except (MarginError, ValueError) as exc:
        return dict(certified=False, reason=str(exc), radii=radii)
    # Midpoints need not be assumed identical between the two evaluations.
    Herror = _up((box['Hr']+abs(box['H']-core['point']['H'])
                  +8*U*(abs(box['H'])+abs(core['point']['H'])))*(1+8*U)+TINY)
    variation = positive_product(Herror, radii)
    K = _up((core['E0']+positive_product(core['G'], radii)
             +positive_product(core['Cabs'], variation))*(1+8*U))
    # Perron weights are a proposal, not an assumption. Check K w < w
    # with an outward bound after computing them.
    eigenvalues, vectors = np.linalg.eig(K)
    index = int(np.argmax(abs(eigenvalues)))
    perron = abs(vectors[:, index].real)
    perron = np.maximum(perron, np.max(perron)*1e-12)
    weights = [radii, core['kappa'], perron]
    weight = min(weights, key=lambda w: weighted_beta(K, w))
    weight = weight/np.max(weight)
    beta = weighted_beta(K, weight)
    result = dict(certified=False, center=core['center'], radii=radii,
                  tolerance=eps, count=core['count'], K=K, weight=weight,
                  preconditioner=core['C'].copy(),
                  beta=beta, kappa=core['kappa'], margins=box['margins'],
                  arithmetic_assumptions=['ivx:A-fp', 'ivx:A-libm', 'ivx:A-blas'],
                  scope='all_hardware_in_declared_box_and_all_bounded_noise')
    if not np.isfinite(beta) or beta >= 1:
        result['reason'] = 'uniform contraction inequality did not close'
        return result
    denominator = float(_dn(1-beta))
    multiplier = float(np.max(_up(core['kappa']/weight)))
    gain = _up(weight*_up(multiplier/denominator))
    for _ in range(60):
        gain = np.minimum(gain, _up(core['kappa']+positive_product(K, gain)))
    # Split the error target into noise, iterative error, rounding, and slack.
    eta = float(np.min(_dn(eps/_up(4*gain))))
    epsilon_weighted = float(np.min(_dn(eps/weight)))
    round_budget = _dn(weight*_dn(denominator*epsilon_weighted/4))
    representation_floor = _up(64*U*(abs(core['center'])+radii+1))
    decay = float(np.max(_up(radii/weight)))
    iterations = 0
    while decay > epsilon_weighted/4 and iterations < 100000:
        decay = float(_up(decay*beta))
        iterations += 1
    result.update(certified=True, noise_gain=gain, eta_max=eta,
                  round_budget=round_budget, iteration_bound=iterations,
                  iterative_error_bound=_up(weight*decay),
                  bound_at_eta_max=_up(gain*eta),
                  reason='uniform hardware/noise inequality proved')
    if iterations == 100000 or eta <= 0 or np.any(round_budget <= representation_floor):
        result.update(certified=False, reason='iteration or arithmetic budget insufficient')
    return result


def _project_update(midpoint, radius, center, radii):
    """Round inside the exact box, allowing for inward endpoint rounding."""
    lower = _up(center-radii)
    upper = _dn(center+radii)
    value = np.clip(midpoint, lower, upper)
    projection_slop = _up(8*U*(abs(center)+radii+1))
    return value, _up(radius+projection_slop)


def _fast_update(x, y, core, certificate):
    fm, fr, _ = point_enclosure(x, core['count'])
    residual = fm.ravel()-y
    residual_radius = rnd(residual, fr.ravel())
    correction = core['C']@residual
    correction_radius = _up(positive_product(core['Cabs'], residual_radius)
                            +mm_slop(core['Cabs'], abs(residual), len(y)))
    raw = x-correction
    radius = rnd(raw, correction_radius)
    return _project_update(raw, radius, certificate['center'], certificate['radii'])


def _precise_update(x, y, core, certificate, digits):
    """Arbitrary-precision outward intervals when binary64 is insufficient.

    The interval backend's outward-containment contract is an additional
    arithmetic assumption. Floats are converted via exact integer ratios.
    No guessed residual or Gaussian noise scale enters the update.
    """
    from mpmath.ctx_iv import MPIntervalContext
    context = MPIntervalContext()
    context.dps = digits

    def number(value):
        numerator, denominator = float(value).as_integer_ratio()
        return context.mpf(numerator)/context.mpf(denominator)

    pv = [number(v) for v in x]
    deg = context.pi/180
    values = []
    for sample in range(core['count']):
        t = context.mpf(sample)/20
        angles = [2*context.pi*pv[i]*t+pv[4+i]*deg for i in range(2)]
        for axis in range(2):
            tangent = context.tan(pv[10+axis]*deg)
            position = pv[12+axis]+6*tangent
            for i in range(2):
                incoming = tangent/context.sqrt(1+tangent*tangent)
                B = context.sqrt(pv[6+i]*pv[6+i]-incoming*incoming)
                s = context.sin(pv[2+i]*deg)*(context.cos(angles[i]) if axis == 0
                                             else context.sin(angles[i]))
                w = context.sqrt(1-s*s)
                q = incoming*w+B*s
                R = context.sqrt(1-q*q)
                vertical = R*w+q*s
                face = B*w-incoming*s
                tangent = (q*w-R*s)/vertical
                ell = B*R/(vertical*face)
                position = ell*(position+3*incoming/B)+pv[9 if i == 0 else 8]*tangent
            values.append(position-number(y[2*sample+axis]))
    midpoint = np.empty(14)
    radius = np.empty(14)
    for j in range(14):
        correction = context.mpf(0)
        for coefficient, residual in zip(core['C'][j], values):
            correction += number(coefficient)*residual
        raw = pv[j]-correction
        lower = float(_dn(float(raw.a)))
        upper = float(_up(float(raw.b)))
        midpoint[j] = (lower+upper)/2
        radius[j] = float(_up(max(abs(midpoint[j]-lower), abs(upper-midpoint[j]))))
    return _project_update(midpoint, radius, certificate['center'], certificate['radii'])


def guaranteed_solve(pattern, core, certificate, eta):
    """Deterministic recovery for every truth/noise in a certified regime.

    Starts at the declared nominal hardware, never at a fitted or true point.
    Error bounds cover every compatible member of the DECLARED hardware box.
    Hardware outside that box is not excluded. The output need not itself
    fit each sample within eta: the promise is its parameter error enclosure.
    """
    if not certificate.get('certified'):
        raise ValueError('a proved uniform hardware certificate is required')
    if not (0 <= eta <= certificate['eta_max']) or not np.isfinite(eta):
        raise ValueError('noise exceeds the certified regime allowance')
    if (core['count'] != certificate['count'] or
            not np.array_equal(core['center'], certificate['center']) or
            not np.array_equal(core['C'], certificate['preconditioner'])):
        raise ValueError('certificate and preconditioner hardware do not match')
    y = np.asarray(pattern, float)
    if y.shape != (core['count'], 2) or not np.isfinite(y).all():
        raise ValueError('observations must match the certified sample count')
    y = y.ravel()
    x = certificate['center'].copy()
    bound = certificate['radii'].copy()
    history = []
    for step in range(certificate['iteration_bound']+1):
        if np.all(bound <= certificate['tolerance']):
            return dict(certified=True, theta=x, error_bounds=bound,
                        eta=eta, iterations=step, history=history,
                        scope=certificate['scope'],
                        hardware_center=certificate['center'], hardware_radii=certificate['radii'],
                        arithmetic_assumptions=certificate['arithmetic_assumptions']+(
                            ['mpmath:outward-interval'] if any(
                                h['arbitrary_precision_digits'] for h in history) else []),
                        assumptions='truth belongs to declared box; every sample error <= eta; interval arithmetic contract')
        updated, arithmetic_error = _fast_update(x, y, core, certificate)
        digits = 0
        if np.any(arithmetic_error > certificate['round_budget']):
            digits = 40
            while True:
                updated, arithmetic_error = _precise_update(x, y, core, certificate, digits)
                if np.all(arithmetic_error <= certificate['round_budget']):
                    break
                digits *= 2
        bound = _up((positive_product(certificate['K'], bound)
                     +_up(certificate['kappa']*eta)+arithmetic_error)*(1+8*U))
        x = updated
        history.append(dict(step=step+1, max_error_bound=float(np.max(bound)),
                            max_arithmetic_error=float(np.max(arithmetic_error)),
                            arbitrary_precision_digits=digits))
    raise ArithmeticError('proved iteration budget did not meet the target; no accuracy result returned')

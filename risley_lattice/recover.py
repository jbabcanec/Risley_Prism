"""Full-record assessment for the independent-axis numerical inverse.

Numerical fit, sampled physical-branch validity, bounded-error compatibility,
and conditional local accuracy are separate outcomes. No result here excludes
other branches elsewhere in the prior. Arithmetic assumptions are those of
ivx.py; this does not certify the coupled-vector model or between-sample rays.
"""
import numpy as np

from .model import DT, LO, HI, RG
from .ivx import MarginError, rnd, _up, _dn
from .fmodel import forward_point


def _record(pattern, time_limit=None):
    if np.iscomplexobj(pattern):
        raise ValueError('Observation coordinates must be real')
    y = np.asarray(pattern, dtype=float)
    if y.ndim != 2 or y.shape[1] != 2 or len(y) < 1 or not np.isfinite(y).all():
        raise ValueError('Expected a nonempty finite (n_samples, 2) record')
    duration = len(y) * DT if time_limit is None else time_limit
    if np.ndim(duration) != 0 or not np.isfinite(duration) or duration <= 0:
        raise ValueError('time_limit must be finite and positive')
    return y, float(duration)


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def assess18(x18, pattern, *, eta, tolerance=0.001, time_limit=None,
             certify=True):
    """Assess one estimate on every sample, with a declared hard error bound.

    A local certificate bounds compatible truths conditional on membership in
    its returned box. It neither establishes global accuracy nor proves that
    a compatible truth exists. Point compatibility is checked independently.
    Inputs use the native parameter units and componentwise position error.
    """
    from .model import vec2pat
    from .certify_det2 import certify_det2
    y, duration = _record(pattern, time_limit)
    if np.iscomplexobj(x18):
        raise ValueError('Parameters must be real')
    x = np.asarray(x18, dtype=float)
    if x.shape != (18,) or not np.isfinite(x).all() or np.any(x < LO) or np.any(x > HI):
        raise ValueError('Expected a finite in-prior 18-vector')
    if np.ndim(eta) != 0 or not np.isfinite(eta) or eta < 0:
        raise ValueError('eta must be a finite nonnegative hard data-error bound')
    tol = np.broadcast_to(np.asarray(tolerance, dtype=float), (18,)).copy()
    if not np.isfinite(tol).all() or np.any(tol <= 0):
        raise ValueError('tolerance must be positive and finite in all 18 coordinates')
    residual = vec2pat(x, len(y), duration) - y
    result = dict(
        model='independent_axis', parameters=x.tolist(),
        grid=dict(n_samples=len(y), time_limit=duration, dt=duration/len(y),
                  all_samples=True),
        numerical_fit=dict(full_mse=float(np.mean(residual**2)),
                           full_max_residual=float(np.max(abs(residual)))),
        compatibility=dict(status='inconclusive', eta=float(eta)),
        physical_branch=dict(status='inconclusive'),
        local_certificate=dict(status='not_requested' if not certify else 'unresolved'),
        global_accuracy='unresolved')
    try:
        fm, fr, margins = forward_point(x, len(y), duration)
    except MarginError as exc:
        proved = bool(getattr(exc, 'proved_violation', False))
        result['physical_branch'] = dict(
            status='proved_invalid' if proved else 'inconclusive', reason=str(exc),
            sample_index=getattr(exc, 'sample_index', None))
        if proved:
            result['compatibility']['status'] = 'proved_incompatible'
        result['local_certificate'] = dict(status='unresolved', reason='physical branch not certified')
        return result
    result['physical_branch'] = dict(status='certified', margins=_plain(margins),
        scope='sampled TIR, forward-ray and nongrazing conditions of fmodel')
    error_mid = fm - y.reshape(-1)
    error_rad = rnd(error_mid, fr)
    upper = _up(np.abs(error_mid) + error_rad)
    lower = np.maximum(0.0, _dn(np.abs(error_mid) - error_rad))
    status = ('proved_compatible' if np.all(upper <= eta) else
              'proved_incompatible' if np.any(lower > eta) else 'inconclusive')
    result['compatibility'].update(status=status,
        residual_upper=float(np.max(upper)), residual_lower=float(np.max(lower)))
    if certify:
        cert = certify_det2(x, y, eta, time_limit=duration)
        local = dict(status='certified' if cert['ok'] else 'unresolved',
                     condition='the compatible truth lies in the returned local box',
                     within_requested_tolerance=False, certificate=_plain(cert))
        if cert['ok']:
            radius = cert['r_x'] if cert.get('r_x') is not None else cert['r_close']
            native_radius_inner = np.maximum(0.0, _dn(radius*RG))
            local.update(native_error_bounds=_plain(cert['b']),
                         box_center=x.tolist(), scaled_box_radii=_plain(radius),
                         parameter_ranges=RG.tolist(),
                         box_lower=_plain(_up(x - native_radius_inner)),
                         box_upper=_plain(_dn(x + native_radius_inner)),
                         box_endpoint_rounding='inward; defining box uses center and scaled radii',
                         within_requested_tolerance=bool(np.all(cert['b'] <= tol)))
        result['local_certificate'] = local
    return result


def recover18(pattern, *, eta, tolerance=0.001, completion='hybrid',
              frontend='pencil', raw_lines=None, polish=True, certify=True):
    """Recover and assess all 18 unknowns from ordered samples at 20 Hz.

    Optional bounded precision refinement uses only the record and the fitted
    estimate. Candidate selection uses full-record canonical MSE. The legacy
    solve18 tuple API remains available for historical benchmark comparison.
    """
    from .solve import solve18
    from .model import vec2pat
    from .precision import polish_extended
    y, duration = _record(pattern)
    if len(y) < 81:
        raise ValueError('The spectral initializer requires at least 81 samples')
    if np.ndim(eta) != 0 or not np.isfinite(eta) or eta < 0:
        raise ValueError('eta must be a finite nonnegative hard data-error bound')
    tol = np.broadcast_to(np.asarray(tolerance, dtype=float), (18,))
    if not np.isfinite(tol).all() or np.any(tol <= 0):
        raise ValueError('tolerance must be positive and finite in all 18 coordinates')
    x, masked_mse, route, info = solve18(
        y, completion=completion, frontend=frontend, raw_lines=raw_lines)
    if x is None:
        return dict(model='independent_axis', parameters=None, route=route,
                    compatibility=dict(status='unresolved', eta=float(eta)),
                    physical_branch=dict(status='unresolved'),
                    local_certificate=dict(status='unresolved'),
                    global_accuracy='unresolved')
    stages = []
    before = float(np.mean((vec2pat(x, len(y), duration) - y)**2))
    if polish and 1e-20 < before < 1e-6:
        try:
            proposal, cost, detail = polish_extended(x, y, max_nfev=250)
            stages.append(dict(stage='precision', **_plain(detail)))
            if cost < before:
                x, route = proposal, route + '+precision'
                before = cost
            # Weak directions can reach the first iteration cap while still
            # improving. Spend at most 1,000 prefix evaluations in total;
            # neither the budget nor this decision inspects synthetic truth.
            if detail['nfev'] == 250 and before > 1e-20:
                proposal, cost, detail = polish_extended(x, y, max_nfev=750)
                stages.append(dict(stage='precision-extension', **_plain(detail)))
                if cost < before:
                    x, route = proposal, route + '+extended'
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            stages.append(dict(stage='precision', reason=str(exc)))
    result = assess18(x, y, eta=eta, tolerance=tolerance, certify=certify)
    mask = np.asarray(info.get('mask', np.ones(len(y), bool)), dtype=bool)
    result.update(route=route, refinement=stages)
    result['numerical_fit'].update(initial_masked_mse=float(masked_mse),
        retained_samples=int(mask.sum()), total_samples=len(y),
        raw_line_trials=_plain(info.get('raw_line_trials', [])))
    return result

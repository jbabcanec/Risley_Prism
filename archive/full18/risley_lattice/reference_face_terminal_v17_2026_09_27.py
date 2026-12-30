"""Conditional whole-cell terminal reference comparisons, exact generic algebra.

The four affine coordinates are (distance, gap, source_x, source_y). Each
reference coefficient and face increment is a rational polynomial plus a
uniform interval remainder on the caller's nonlinear box. No optical source
is imported. Physical domains and approximation provenance are hypotheses,
not conclusions of this generic replay checker.
"""
from fractions import Fraction as F
from itertools import product

from .partial_generator_catalog_v14_2026_09_27 import _q, _digest, _finish

DERIVATIVE = {'native18': (F(3, 11), F(2, 11)),
              'terminal15': (F(3057, 11000), F(1791, 11000))}
REQUIRED = ('connected_admissible_face_interval', 'reference_admissible',
            'reference_coefficients_enclose', 'delta_encloses')


def _pair(v):
    if type(v) not in (tuple, list) or len(v) != 2:
        raise ValueError('rational interval required')
    a, b = map(_q, v)
    if a > b:
        raise ValueError('reversed interval')
    return a, b


def _scale(v, c):
    a, b = c*v[0], c*v[1]
    return min(a, b), max(a, b)


def _add_interval(a, b):
    return a[0]+b[0], a[1]+b[1]


def _poly(v, dimension):
    """Canonical exact terms, accepting repeated-index monomials."""
    if type(v) not in (tuple, list):
        raise ValueError('polynomial must be a sequence of (monomial, coefficient)')
    terms = {}
    for entry in v:
        if type(entry) not in (tuple, list) or len(entry) != 2:
            raise ValueError('polynomial term required')
        monomial, coefficient = entry
        if type(monomial) not in (tuple, list) or any(
                type(i) is not int or not 0 <= i < dimension for i in monomial):
            raise ValueError('valid nonlinear coordinate indices required')
        monomial = tuple(sorted(monomial));coefficient = _q(coefficient)
        terms[monomial] = terms.get(monomial, F(0))+coefficient
    return tuple((m, c) for m, c in sorted(terms.items()) if c)


def _combine(parts):
    terms = {}
    for multiplier, polynomial in parts:
        for m, c in polynomial:
            terms[m] = terms.get(m, F(0))+multiplier*c
    return tuple((m, c) for m, c in sorted(terms.items()) if c)


def _range(polynomial, box):
    out = (F(0), F(0))
    for monomial, coefficient in polynomial:
        value = (F(1), F(1))
        for i in sorted(set(monomial)):
            n = monomial.count(i);a, b = box[i]
            if n % 2:
                power = (a**n, b**n)
            else:
                power = (F(0) if a <= 0 <= b else min(a**n, b**n),
                         max(a**n, b**n))
            products = tuple(x*y for x in value for y in power)
            value = min(products), max(products)
        out = _add_interval(out, _scale(value, coefficient))
    return out


def _model(value, dimension):
    if type(value) is not dict or set(value) != {'polynomial', 'remainder'}:
        raise ValueError('polynomial/remainder model required')
    return dict(polynomial=_poly(value['polynomial'], dimension),
                remainder=_pair(value['remainder']))


def _strict_radical_sum(lower, a, b):
    """Exactly lower > sqrt(a)+sqrt(b), without rounding or wrong squaring."""
    if lower <= 0:
        return False
    t = lower*lower-a-b
    return t > 0 and t*t > 4*a*b


def _nonnegative_root_comparison(value, squared):
    """-1,0,1 for value versus nonnegative sqrt(squared)."""
    if value < 0:
        return -1
    difference = value*value-squared
    return (difference > 0)-(difference < 0)


def reference_face_certificate(q_box, affine_box, rows, weights, rms_error,
                               sample_count, *, terminal_cap='native18',
                               context=None, max_rows=400,
                               max_total_terms=100000, max_degree=32):
    """Replayable threshold-only exclusion for the declared generic premises.

    Row fields: axis ('x'/'y'), sample (original index), value, reference
    (five coefficient models, constant then four affine coefficients), delta
    (face increment model), sign (+/-1), band ('constant'/'ratio', radius),
    declarations (REQUIRED Boolean fields, plus optional
    reference_band_on_compatible_subset). Missing/false declarations never
    establish a gate. A true declaration is still an unverified source
    hypothesis; all returned exclusions are explicitly conditional.

    weights are fixed nonnegative exact rationals. Error budgets are the two
    separate per-axis RMS budgets on the ORIGINAL sample_count, not on just
    the selected rows. All four affine variables remain common to every row.
    """
    box = tuple(_pair(v) for v in q_box)
    zbox = tuple(_pair(v) for v in affine_box)
    if not box or len(zbox) != 4 or zbox[0][0] <= 0:
        raise ValueError('nonempty nonlinear box and four affine coordinates required')
    if terminal_cap not in DERIVATIVE:
        raise ValueError('recognized terminal cap required')
    if type(sample_count) is not int or sample_count < 1:
        raise ValueError('positive original sample count required')
    caps = (max_rows, max_total_terms, max_degree)
    if any(type(v) is not int or v < 0 for v in caps):
        raise ValueError('nonnegative integer budgets required')
    if type(rms_error) is not dict or set(rms_error) != {'x', 'y'}:
        raise ValueError('separate x/y RMS budgets required')
    eta = {axis: _q(rms_error[axis]) for axis in ('x', 'y')}
    if min(eta.values()) < 0:
        raise ValueError('nonnegative RMS budgets required')
    normalized = []
    expected = {'axis', 'sample', 'value', 'reference', 'delta', 'sign',
                'band', 'declarations'}
    declaration_names = set(REQUIRED) | {'reference_band_on_compatible_subset'}
    for row in rows:
        if type(row) is not dict or set(row) != expected:
            raise ValueError('exact row schema required')
        axis, index, sign = row['axis'], row['sample'], row['sign']
        if axis not in ('x', 'y') or type(index) is not int or not 0 <= index < sample_count:
            raise ValueError('distinct original axis/sample identifiers required')
        if type(sign) is not int or sign not in (-1, 1):
            raise ValueError('closed sign sector +/-1 required')
        reference = tuple(_model(v, len(box)) for v in row['reference'])
        if len(reference) != 5:
            raise ValueError('constant and all four affine coefficients required')
        band = row['band']
        if type(band) not in (tuple, list) or len(band) != 2 or band[0] not in ('constant', 'ratio'):
            raise ValueError('constant or distance-relative band required')
        band = (band[0], _q(band[1]))
        if band[1] < 0:
            raise ValueError('nonnegative band radius required')
        declarations = row['declarations']
        if type(declarations) is not dict or not set(declarations) <= declaration_names or any(
                type(v) is not bool for v in declarations.values()):
            raise ValueError('explicit Boolean source declarations required')
        normalized.append(dict(axis=axis, sample=index, value=_q(row['value']),
            reference=reference, delta=_model(row['delta'], len(box)), sign=sign,
            band=band, declarations=dict(declarations)))
    rows = tuple(normalized);weights = tuple(map(_q, weights))
    if not rows or len(weights) != len(rows) or any(v < 0 for v in weights):
        raise ValueError('nonempty rows and one nonnegative fixed weight per row required')
    if len({(r['axis'], r['sample']) for r in rows}) != len(rows):
        raise ValueError('duplicate residual rows would miscount noise')
    models = tuple(m for r in rows for m in r['reference']+(r['delta'],))
    number_terms = sum(len(m['polynomial']) for m in models)
    degree = max((len(t) for m in models for t, c in m['polynomial']), default=0)
    ctx = dict(q_box=box, affine_box=zbox, rows=rows, weights=weights,
        rms_error=eta, sample_count=sample_count, terminal_cap=terminal_cap,
        caller_context=context, max_rows=max_rows, max_total_terms=max_total_terms,
        max_degree=max_degree)
    out = dict(schema='reference_face_terminal_v17', context=ctx,
        context_sha256=_digest(ctx), source_binding_verified=False,
        enclosure_provenance_verified=False, physical_guard_provenance_verified=False,
        all_four_affine_coordinates_shared=True, nonlinear_coordinate_count=len(box),
        threshold_only=True, unconditional_residual_minorant_proved=False,
        physical_realizability_proved=False, full18_recovery_proved=False)
    if len(rows) > max_rows or number_terms > max_total_terms or degree > max_degree:
        return _finish(dict(out, status='unresolved', reason='resource_limit',
                            excluded=False, row_checks=None, corners=None))
    corners = tuple(product(*zbox));a, b = DERIVATIVE[terminal_cap]
    row_checks = [];corner_models = [];guard_exclusions = []
    for r in rows:
        delta = _add_interval(_range(r['delta']['polynomial'], box), r['delta']['remainder'])
        signed_delta = _scale(delta, F(r['sign']))
        width = lambda d: r['band'][1]*(d if r['band'][0] == 'ratio' else 1)
        mu_min = a*zbox[0][0]-b*width(zbox[0][0])
        # A constant band has mu increasing in d. A ratio band is admitted
        # only when its coefficient is positive, which mu_min establishes.
        compatibility_slack = width(zbox[0][0])-abs(r['value'])
        error_squared = sample_count*eta[r['axis']]**2
        target_in_band = _nonnegative_root_comparison(compatibility_slack, error_squared) >= 0
        base_ready = mu_min > 0 and target_in_band and all(
            r['declarations'].get(k, False) for k in REQUIRED)
        reference_ranges = [];reference_models = []
        in_band = True
        for z in corners:
            multipliers = (F(1),)+z
            poly = _combine(tuple((c, model['polynomial']) for c, model in zip(multipliers, r['reference'])))
            error = (F(0), F(0))
            for c, model in zip(multipliers, r['reference']):
                error = _add_interval(error, _scale(model['remainder'], c))
            value = _add_interval(_range(poly, box), error)
            reference_ranges.append(value);reference_models.append((poly, error))
            in_band = in_band and value[0] >= -width(z[0]) and value[1] <= width(z[0])
        declared_band = r['declarations'].get('reference_band_on_compatible_subset', False)
        band_ready = in_band or declared_band
        reference_range = (min(v[0] for v in reference_ranges), max(v[1] for v in reference_ranges))
        high = _nonnegative_root_comparison(reference_range[0]-r['value'], error_squared)
        low = _nonnegative_root_comparison(r['value']-reference_range[1], error_squared)
        outward_high = delta[0] >= 0 and (high > 0 or (high == 0 and delta[0] > 0))
        outward_low = delta[1] <= 0 and (low > 0 or (low == 0 and delta[1] < 0))
        guard_excluded = bool(base_ready and (outward_high or outward_low))
        guard_exclusions.append(guard_excluded)
        ready = bool(base_ready and band_ready and signed_delta[0] >= 0)
        row_checks.append(dict(axis=r['axis'], sample=r['sample'], delta_interval=delta,
            signed_delta_interval=signed_delta, derivative_floor=mu_min,
            target_in_band=target_in_band, declared_guards_present=all(
                r['declarations'].get(k, False) for k in REQUIRED),
            reference_range=reference_range, reference_in_band_by_enclosure=bool(in_band),
            reference_in_band_by_declaration=declared_band,
            minorant_ready=ready, guard_only_exclusion=guard_excluded))
        row_corners = []
        for z, (poly, error) in zip(corners, reference_models):
            mu = a*z[0]-b*width(z[0]);sign = F(r['sign'])
            minorant = _combine(((sign, poly), (-sign*r['value'], (((), F(1)),)),
                                  (mu*sign, r['delta']['polynomial'])))
            err = _add_interval(_scale(error, sign), _scale(r['delta']['remainder'], mu*sign))
            row_corners.append((minorant, err))
        corner_models.append(tuple(row_corners))
    usable = all(w == 0 or r['minorant_ready'] for w, r in zip(weights, row_checks))
    bounds = [];lower = None
    if usable:
        for j, z in enumerate(corners):
            poly = _combine(tuple((w, corner_models[i][j][0]) for i, w in enumerate(weights)))
            remainder = (F(0), F(0))
            for i, w in enumerate(weights):
                remainder = _add_interval(remainder, _scale(corner_models[i][j][1], w))
            interval = _add_interval(_range(poly, box), remainder)
            bounds.append(dict(affine_vertex=z, polynomial=poly, remainder=remainder,
                               interval=interval))
        lower = min(v['interval'][0] for v in bounds)
    noise = {axis: sample_count*eta[axis]**2*sum((w*w for w, r in zip(weights, rows)
              if r['axis'] == axis), F(0)) for axis in ('x', 'y')}
    rms_excluded = bool(usable and _strict_radical_sum(lower, noise['x'], noise['y']))
    excluded = any(guard_exclusions) or rms_excluded
    return _finish(dict(out, status='conditional_threshold_exclusion' if excluded else 'unresolved',
        reason='outside_band_order' if any(guard_exclusions) else ('shared_affine_rms' if rms_excluded else 'no_strict_gate'),
        excluded=excluded, row_checks=tuple(row_checks), corners=tuple(bounds) if usable else None,
        weighted_lower=lower, separate_axis_noise_squared=noise,
        shared_affine_rms_exclusion=rms_excluded, all_weighted_rows_ready=usable))


def verify_reference_face_certificate(q_box, affine_box, rows, weights, rms_error,
                                      sample_count, certificate, **kwargs):
    try:
        expected = reference_face_certificate(q_box, affine_box, rows, weights,
                                             rms_error, sample_count, **kwargs)
        return certificate == expected and _digest(certificate) == _digest(expected)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return False

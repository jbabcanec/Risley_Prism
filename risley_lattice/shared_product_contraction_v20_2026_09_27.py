"""Exact joint necessary-cut contraction on one common distance/product set.

Generic coefficient declarations are not optical certificates. Numerical LP
results only propose multipliers; every accepted conclusion uses exact replay
against the caller's actual rows and the common-product polytope.
"""
from copy import deepcopy
from fractions import Fraction as F
from math import isfinite, isqrt

from .partial_generator_catalog_v14_2026_09_27 import _q, _digest, _finish
from .poly_dual import verify_bound, exact_rational
from .rotor_product_support_v19_2026_09_27 import product_vertices

SCHEMA = 'risley.shared_product_contraction.v20'
NAMES = ('distance', 'product1', 'product2', 'product3')


def _pair(value):
    if type(value) not in (tuple, list) or len(value) != 2:
        raise ValueError('Exact closed interval required')
    lo, hi = map(_q, value)
    if lo > hi:
        raise ValueError('Reversed interval')
    return lo, hi


def _vector(values, count=4):
    result = tuple(map(_q, values))
    if len(result) != count:
        raise ValueError('Wrong exact vector length')
    return result


def product_linear_support(distance_interval, amplitude_intervals, objective, *, sense='upper'):
    """Exact support of d_lo<=d<=d_hi, A_lo*d<=r<=A_hi*d, d_lo>0."""
    distance = _pair(distance_interval)
    amplitudes = tuple(_pair(v) for v in amplitude_intervals)
    c = _vector(objective)
    if sense not in ('upper', 'lower'):
        raise ValueError('Upper or lower sense required')
    vertices = product_vertices(distance, amplitudes)
    values = tuple(sum((a*x for a, x in zip(c, v)), F(0)) for v in vertices)
    bound = (max if sense == 'upper' else min)(values)
    return _finish(dict(schema=SCHEMA+'.support', distance_interval=distance,
        amplitude_intervals=amplitudes, objective=c, sense=sense, vertices=vertices,
        vertex_values=values, bound=bound, source_binding_verified=False))


def product_problem(distance_interval, amplitude_intervals, cuts=(), *, source_tag='unverified'):
    """Build one exact four-coordinate outer polytope from necessary A*x<=b cuts.

    A cut is (distinct_label, four_coefficients, upper_rhs). Its whole-cell
    necessity, including noise/row/source association, remains a caller proof.
    """
    distance = _pair(distance_interval)
    amplitudes = tuple(_pair(v) for v in amplitude_intervals)
    vertices = product_vertices(distance, amplitudes)
    if type(source_tag) is not str:
        raise ValueError('Source context tag must be a string')
    cc = []
    for item in cuts:
        if type(item) not in (tuple, list) or len(item) != 3:
            raise ValueError('Label, exact coefficient vector and upper RHS required')
        label, row, rhs = item
        if type(label) is not str or not label or label in {v[0] for v in cc}:
            raise ValueError('Distinct nonempty cut labels required')
        cc.append((label, _vector(row), _q(rhs)))
    rows, rhs, labels = [], [], []
    for j, (lo, hi) in enumerate(amplitudes):
        lower = [lo, F(0), F(0), F(0)];lower[j+1] = -F(1)
        upper = [-hi, F(0), F(0), F(0)];upper[j+1] = F(1)
        rows.extend((tuple(lower), tuple(upper)));rhs.extend((F(0), F(0)))
        labels.extend((f'product{j+1}:lower', f'product{j+1}:upper'))
    for label, row, bound in cc:
        rows.append(row);rhs.append(bound);labels.append('cut:'+label)
    box = tuple((min(v[j] for v in vertices), max(v[j] for v in vertices)) for j in range(4))
    return dict(schema=SCHEMA+'.problem', coordinate_names=NAMES,
        distance_interval=distance, amplitude_intervals=amplitudes,
        cuts=tuple(cc), rows=tuple(rows), rhs=tuple(rhs), row_labels=tuple(labels),
        coordinate_box=box, product_vertices=vertices, source_tag=source_tag,
        source_binding_verified=False, cut_necessity_verified=False,
        actual_optical_exclusion_proved=False, full18_recovery_proved=False)


def _problem(problem):
    actual = product_problem(problem['distance_interval'], problem['amplitude_intervals'],
                             problem['cuts'], source_tag=problem['source_tag'])
    if actual != problem or _digest(actual) != _digest(problem):
        raise ValueError('Problem differs from freshly rebuilt actual product/cut rows')
    return actual


def _within_bits(values, cap):
    return all(max(v.numerator.bit_length(), v.denominator.bit_length()) <= cap for v in values)


def certify_product_bound(problem, objective, multipliers, *, sense='upper', max_rational_bits=65536):
    """Any nonnegative multipliers give a residual-corrected exact objective bound.

    Residual support uses the SAME common-distance sixteen vertices, and may
    be strictly sharper than correction on independent product intervals.
    """
    p = _problem(problem);c = _vector(objective);mu = _vector(multipliers, len(p['rows']))
    if sense not in ('upper', 'lower') or min(mu) < 0:
        raise ValueError('Bound sense and nonnegative inequality multipliers required')
    if type(max_rational_bits) is not int or max_rational_bits < 1:
        raise ValueError('Positive exact arithmetic bit cap required')
    settings = dict(max_rational_bits=max_rational_bits)
    out = dict(schema=SCHEMA+'.bound', status='unresolved', verified=False,
        problem_sha256=_digest(p), objective=c, multipliers=mu, sense=sense,
        settings=settings, source_binding_verified=False, physical_existence_proved=False)
    inputs = c+mu+p['rhs']+tuple(x for row in p['rows'] for x in row)+tuple(x for pair in p['coordinate_box'] for x in pair)
    if not _within_bits(inputs, max_rational_bits):
        return _finish(dict(out, reason='rational_bit_limit'))
    sign = F(1) if sense == 'upper' else -F(1)
    constant = sign*sum((m*b for m, b in zip(mu, p['rhs'])), F(0))
    residual = tuple(c[j]-sign*sum((m*row[j] for m, row in zip(mu, p['rows'])), F(0)) for j in range(4))
    support = product_linear_support(p['distance_interval'], p['amplitude_intervals'], residual, sense=sense)
    bound = constant+support['bound']
    if not _within_bits((constant, bound)+residual+support['vertex_values'], max_rational_bits):
        return _finish(dict(out, reason='rational_bit_limit'))
    # Independent frozen box-residual replay is weaker but must be consistent.
    boxproof = verify_bound(c, (), (), tuple(dict(enumerate(row)) for row in p['rows']),
        p['rhs'], p['coordinate_box'], (), mu, sense=sense, include_witness=False)
    boxbound = exact_rational(boxproof['exact_bound'])
    if not (bound <= boxbound if sense == 'upper' else bound >= boxbound):
        raise ArithmeticError('Common-product support escaped its coordinate box')
    return _finish(dict(out, status='verified_bound', verified=True, reason=None,
        dual_constant=constant, residual=residual, residual_support=support,
        bound=bound, independent_box_bound=boxbound,
        exact_cancellation_required=False, common_distance_correction=True))


def verify_product_bound(problem, objective, certificate, *, sense='upper'):
    try:
        actual = certify_product_bound(problem, objective, certificate['multipliers'],
                                        sense=sense, **certificate['settings'])
        return actual == certificate and _digest(actual) == _digest(certificate)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return False


def certify_incompatibility(problem, multipliers, *, max_rational_bits=65536):
    proof = certify_product_bound(problem, (0, 0, 0, 0), multipliers,
                                  sense='upper', max_rational_bits=max_rational_bits)
    excluded = proof['verified'] and proof['bound'] < 0
    return _finish(dict(schema=SCHEMA+'.incompatibility', proof=proof,
        excluded=excluded, status='excluded' if excluded else 'unresolved',
        source_binding_verified=False, actual_optical_exclusion_proved=False,
        full18_recovery_proved=False))


def verify_incompatibility(problem, certificate):
    try:
        proof = certificate['proof']
        actual = certify_incompatibility(problem, proof['multipliers'], **proof['settings'])
        return actual == certificate and _digest(actual) == _digest(certificate)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return False


def _default_proposer(lp, objective, sense, time_limit):
    import numpy as np
    from scipy.optimize import linprog
    A = np.asarray(lp['rows'], dtype=float);b = np.asarray(lp['rhs'], dtype=float)
    bounds = [(float(lo), float(hi)) for lo, hi in lp['coordinate_box']]
    if not any(objective):
        fit = linprog([0., 0., 0., 0., 1.], A_ub=np.column_stack((A, -np.ones(len(b)))),
            b_ub=b, bounds=bounds+[(0., None)], method='highs', options={'time_limit':float(time_limit)})
    else:
        c = np.asarray(objective, dtype=float)*(1 if sense == 'lower' else -1)
        fit = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs', options={'time_limit':float(time_limit)})
    marginals = getattr(getattr(fit, 'ineqlin', None), 'marginals', None)
    return dict(status=str(fit.status), multipliers=None if marginals is None else tuple(-v for v in marginals))


def _rationalize(values, size, bits):
    values = tuple(values)
    if len(values) != size:
        raise ValueError('One multiplier per actual rebuilt row required')
    result = [];scale = 1 << bits
    for value in values:
        if type(value) is bool:
            raise ValueError('Boolean multiplier proposal')
        if type(value) in (F, int):
            number = F(value)
        else:
            number = float(value)
            if not isfinite(number):
                raise ValueError('Nonfinite multiplier proposal')
            number = F(number)
        result.append(max(F(0), F(round(number*scale), scale)))
    return tuple(result)


def _settings(max_proposals, multiplier_bits, max_rows, max_rational_bits, time_limit):
    if any(type(v) is not int or v < 0 for v in (max_proposals, multiplier_bits, max_rows)):
        raise ValueError('Nonnegative integer proposal/row/rounding caps required')
    if multiplier_bits > 4096 or type(max_rational_bits) is not int or max_rational_bits < 1:
        raise ValueError('Bounded rounding precision and positive arithmetic cap required')
    time = _q(time_limit)
    if time <= 0:
        raise ValueError('Positive exact proposal time limit required')
    return dict(max_proposals=max_proposals, multiplier_bits=multiplier_bits,
                max_rows=max_rows, max_rational_bits=max_rational_bits, time_limit=time)


def _requests():
    return ((None, 'upper'),)+tuple((j, sense) for j in range(4) for sense in ('lower', 'upper'))


def _replay(problem, events, settings):
    p = _problem(problem);settings = _settings(**settings);events = tuple(events)
    if len(events) > min(settings['max_proposals'], 9):
        raise ValueError('Too many declared proposal requests')
    if len(p['rows']) > settings['max_rows'] and events:
        raise ValueError('Row-capped replay cannot contain proof events')
    bounds = [list(v) for v in p['coordinate_box']]
    excluded = False;exclusion = None;accepted = 0
    for number, (event, request) in enumerate(zip(events, _requests())):
        index, sense = request
        if (type(event) is not dict or set(event) != {'index', 'sense', 'proof', 'reason'}
                or event['index'] != index or type(event['index']) is not type(index)
                or event['sense'] != sense or type(event['reason']) is not str):
            raise ValueError('Canonical objective request sequence required')
        proof = event['proof']
        if proof is None:
            continue
        objective = (0, 0, 0, 0) if index is None else tuple(int(j == index) for j in range(4))
        if proof['settings'] != dict(max_rational_bits=settings['max_rational_bits']) or not verify_product_bound(p, objective, proof, sense=sense):
            raise ValueError('Certificate not bound to actual objective, product domain and cut rows')
        if not proof['verified']:
            continue
        accepted += 1;bound = proof['bound']
        if index is None:
            excluded = bound < 0
            if excluded:exclusion = dict(kind='negative_zero_objective_upper', event=number)
        else:
            endpoint = 0 if sense == 'lower' else 1
            bounds[index][endpoint] = (max if endpoint == 0 else min)(bounds[index][endpoint], bound)
            excluded = bounds[index][0] > bounds[index][1]
            if excluded:exclusion = dict(kind='inconsistent_verified_coordinate_bounds', coordinate=index, event=number)
        if excluded:
            if number+1 != len(events):
                raise ValueError('No events may follow certified incompatibility')
            break
    outer = None if excluded else tuple(tuple(v) for v in bounds)
    amplitudes = None if excluded else tuple((max(a[0], outer[j+1][0]/outer[0][1]),
                                             min(a[1], outer[j+1][1]/outer[0][0]))
                                            for j, a in enumerate(p['amplitude_intervals']))
    if amplitudes is not None and any(lo > hi for lo, hi in amplitudes):
        excluded = True
        exclusion = dict(kind='inconsistent_verified_ratio_bounds')
        outer = amplitudes = None
    changed = not excluded and outer != p['coordinate_box']
    status = 'excluded' if excluded else 'contracted' if changed else 'unresolved'
    reason = ('verified_incompatibility' if excluded else 'verified_outer_bounds' if changed
              else 'row_limit' if len(p['rows']) > settings['max_rows'] else 'no_strict_verified_progress')
    return _finish(dict(schema=SCHEMA+'.contraction', status=status, reason=reason,
        excluded=excluded, exclusion=exclusion, problem_sha256=_digest(p), settings=settings,
        initial_coordinate_bounds=p['coordinate_box'], coordinate_bounds=outer,
        amplitude_outer_bounds=amplitudes, events=events, accepted_bounds=accepted,
        proposal_count=len(events), all_four_coordinates_retained=True,
        same_product_domain_in_every_proof=True, feasible_existence_proved=False,
        exact_optimizer_optimality_proved=False, source_binding_verified=False,
        cut_necessity_verified=False, actual_optical_exclusion_proved=False, full18_recovery_proved=False))


def contract_shared_products(problem, *, max_proposals=9, multiplier_bits=40,
        max_rows=10000, max_rational_bits=65536, time_limit=5, proposer=None):
    """Propose objective bounds, then independently replay every exact witness.

    proposer(private_lp, objective4, sense, time_limit) returns {'multipliers':
    values}. All other fields are ignored. It cannot mutate the actual LP.
    """
    p = _problem(problem)
    settings = _settings(max_proposals, multiplier_bits, max_rows, max_rational_bits, time_limit)
    events = []
    if len(p['rows']) > max_rows:
        return _replay(p, events, settings)
    for index, sense in _requests()[:max_proposals]:
        objective = (0, 0, 0, 0) if index is None else tuple(int(j == index) for j in range(4))
        event = dict(index=index, sense=sense, proof=None, reason='proposal_unresolved')
        try:
            candidate = (proposer or _default_proposer)(deepcopy(p), objective, sense, settings['time_limit'])
            if type(candidate) is not dict or candidate.get('multipliers') is None:
                raise ValueError('No multiplier proposal')
            mu = _rationalize(candidate['multipliers'], len(p['rows']), multiplier_bits)
            proof = certify_product_bound(p, objective, mu, sense=sense, max_rational_bits=max_rational_bits)
            event.update(proof=proof, reason='exact_witness_replayed' if proof['verified'] else proof['reason'])
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, OverflowError, RuntimeError, ImportError) as error:
            event['reason'] = 'proposal_unresolved:'+str(error)
        events.append(event)
        result = _replay(p, events, settings)
        if result['excluded']:
            return result
    return _replay(p, events, settings)


def verify_product_contraction(problem, certificate, *, expected_settings=None):
    """Mathematical replay only: no optimizer rerun and no telemetry guarantee."""
    try:
        if expected_settings is not None and _digest(expected_settings) != _digest(certificate['settings']):
            return False
        actual = _replay(problem, certificate['events'], certificate['settings'])
        return actual == certificate and _digest(actual) == _digest(certificate)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return False


def support_contrast(row_ids, row_keys, values, dual, coefficient_upper, *, sample_count,
        axis_rms, constant_upper=0, zero_axis_mass=(True, True), source_tag='unverified'):
    """Declare lambda*F <= beta+c*(d,r) on the WHOLE source candidate cell.

    The generic kernel does not establish this source inequality. Since all
    four product coordinates are nonnegative, valid coefficient upper bounds
    may replace q-varying coefficients. Each baseline must either cancel or
    be included in the declared support; zero mass is enforced when required.
    """
    ids = tuple(row_ids);keys = tuple(tuple(v) for v in row_keys)
    y = _vector(values, len(ids));weights = _vector(dual, len(ids));c = _vector(coefficient_upper)
    eta = _vector(axis_rms, 2);zero = tuple(zero_axis_mass)
    if (not ids or any(type(n) is not str or not n for n in ids) or len(set(ids)) != len(ids)
            or len(keys) != len(ids) or len(set(keys)) != len(keys)
            or type(sample_count) is not int or sample_count < 1):
        raise ValueError('Distinct original row IDs/keys and sample count required')
    if any(len(v) != 2 or type(v[0]) is not int or not 0 <= v[0] < sample_count or type(v[1]) is not int or v[1] not in (0, 1) for v in keys):
        raise ValueError('Valid original sample/axis pairs required')
    if min(eta) < 0 or len(zero) != 2 or any(type(v) is not bool for v in zero) or type(source_tag) is not str:
        raise ValueError('Exact nonnegative RMS, Boolean mass requirements and source tag required')
    masses = tuple(sum((v for v, (_, a) in zip(weights, keys) if a == axis), F(0)) for axis in (0, 1))
    if any(required and mass for required, mass in zip(zero, masses)):
        raise ValueError('A declared free baseline requires exact zero axis mass')
    return dict(schema=SCHEMA+'.contrast', row_ids=ids, row_keys=keys, values=y,
        dual=weights, coefficient_upper=c, constant_upper=_q(constant_upper),
        sample_count=sample_count, axis_rms=eta, zero_axis_mass=zero,
        axis_masses=masses, source_tag=source_tag, source_inequality_verified=False,
        actual_optical_exclusion_proved=False)


def _contrast(contrast):
    actual = support_contrast(contrast['row_ids'], contrast['row_keys'], contrast['values'], contrast['dual'],
        contrast['coefficient_upper'], sample_count=contrast['sample_count'], axis_rms=contrast['axis_rms'],
        constant_upper=contrast['constant_upper'], zero_axis_mass=contrast['zero_axis_mass'], source_tag=contrast['source_tag'])
    if actual != contrast or _digest(actual) != _digest(contrast):
        raise ValueError('Contrast differs from the freshly bound actual noise/row/support context')
    return actual


def _sqrt_upper(value, bits):
    scale = 1 << bits
    numerator = value.numerator*scale*scale
    root = isqrt(numerator//value.denominator)
    if root*root*value.denominator < numerator:root += 1
    return F(root, scale)


def contrast_cut(contrast, *, label, noise_bits=64):
    c = _contrast(contrast)
    if type(label) is not str or not label or type(noise_bits) is not int or not 0 <= noise_bits <= 4096:
        raise ValueError('Nonempty label and bounded exact noise precision required')
    noise = tuple(c['sample_count']*c['axis_rms'][axis]**2*sum((w*w for w, (_, a) in zip(c['dual'], c['row_keys']) if a == axis), F(0)) for axis in (0, 1))
    roots = tuple(_sqrt_upper(v, noise_bits) for v in noise)
    pairing = sum((w*y for w, y in zip(c['dual'], c['values'])), F(0))
    cut = (label, tuple(-v for v in c['coefficient_upper']), c['constant_upper']+sum(roots, F(0))-pairing)
    return _finish(dict(schema=SCHEMA+'.contrast_cut', contrast_sha256=_digest(c),
        label=label, noise_bits=noise_bits, separate_axis_noise_squared=noise,
        outward_noise_roots=roots, data_pairing=pairing, cut=cut,
        source_inequality_verified=False, same_original_error_vector_required=True,
        actual_optical_exclusion_proved=False))


def verify_contrast_cut(contrast, certificate, *, label):
    try:
        actual = contrast_cut(contrast, label=label, noise_bits=certificate['noise_bits'])
        return actual == certificate and _digest(actual) == _digest(certificate)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return False


def combine_support_contrasts(contrasts, multipliers, *, source_tag='unverified_combination'):
    """Nonnegative combination BEFORE one shared original-row RMS support."""
    cc = tuple(_contrast(v) for v in contrasts);weights = _vector(multipliers, len(cc))
    if not cc or min(weights) < 0:
        raise ValueError('Nonempty support family and nonnegative combination weights required')
    shared = ('row_ids', 'row_keys', 'values', 'sample_count', 'axis_rms', 'zero_axis_mass')
    reference = {key: cc[0][key] for key in shared}
    if any(_digest({key: c[key] for key in shared}) != _digest(reference) for c in cc):
        raise ValueError('Every contrast must bind the SAME original observations/noise/rows')
    dual = tuple(sum((t*c['dual'][j] for t, c in zip(weights, cc)), F(0)) for j in range(len(cc[0]['dual'])))
    coefficients = tuple(sum((t*c['coefficient_upper'][j] for t, c in zip(weights, cc)), F(0)) for j in range(4))
    constant = sum((t*c['constant_upper'] for t, c in zip(weights, cc)), F(0))
    return support_contrast(reference['row_ids'], reference['row_keys'], reference['values'], dual, coefficients,
        sample_count=reference['sample_count'], axis_rms=reference['axis_rms'], constant_upper=constant,
        zero_axis_mass=reference['zero_axis_mass'], source_tag=source_tag)

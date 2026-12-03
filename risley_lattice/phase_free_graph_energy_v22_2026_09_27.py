"""Exact paired-axis graph-energy necessary certificates.

This generic kernel never evaluates a rotor or optical model. Return caps,
endpoint qualification and physical response constants are caller hypotheses;
their mathematical consequences are freshly replayed against all inputs.
"""
from fractions import Fraction as F

from .partial_generator_catalog_v14_2026_09_27 import _q, _digest, _finish
from .shared_product_contraction_v20_2026_09_27 import product_linear_support, _sqrt_upper

SCHEMA = 'risley.phase_free_graph_energy.v22'


def _vector(v, length):
    z = tuple(map(_q, v))
    if len(z) != length:
        raise ValueError('Wrong exact vector length')
    return z


def _interval(v):
    p = _vector(v, 2)
    if p[0] > p[1]:
        raise ValueError('Reversed interval')
    return p


def _bits(values, cap):
    return all(max(v.numerator.bit_length(), v.denominator.bit_length()) <= cap for v in values)


def strict_root_sum(energy, first_squared, second_squared):
    """Exact sqrt(energy)>sqrt(first_squared)+sqrt(second_squared)."""
    e, a, b = map(_q, (energy, first_squared, second_squared))
    if min(e, a, b) < 0:
        raise ValueError('Nonnegative squared quantities required')
    gap = e-a-b
    return gap > 0 and gap*gap > 4*a*b


def rational_return_cap(turn_interval, integer_center):
    """Scalar bound for |sin(pi*x)| on a declared rational x interval.

    This performs no trigonometric or physical-rotor evaluation and does not
    authenticate a relation between x, a source speed and a sample lag.
    """
    lo, hi = _interval(turn_interval)
    if type(integer_center) is not int:
        raise ValueError('Integer center required')
    return min(F(1), F(22, 7)*max(abs(lo-integer_center), abs(hi-integer_center)))


def _context(data_rows, edges, sample_count, axis_rms, response_caps,
             amplitude_intervals, distance_interval, return_caps,
             tube_weights, tube_radius, source_tag):
    if type(sample_count) is not int or sample_count < 1 or type(source_tag) is not str:
        raise ValueError('Original positive sample count and string context required')
    rows = []
    for row in data_rows:
        if (type(row) not in (tuple, list) or len(row) != 3
                or type(row[0]) is not int or not 0 <= row[0] < sample_count
                or row[0] in {v[0] for v in rows}):
            raise ValueError('Distinct original sample IDs with both axes required')
        rows.append((row[0], _q(row[1]), _q(row[2])))
    ids = {v[0] for v in rows}
    ee = []
    pairs = set()
    for edge in edges:
        if type(edge) not in (tuple, list) or len(edge) != 3:
            raise ValueError('Two original sample IDs and positive edge weight required')
        i, j, weight = edge
        if (type(i) is not int or type(j) is not int or i not in ids or j not in ids
                or i == j or tuple(sorted((i, j))) in pairs):
            raise ValueError('Distinct nonloop unoriented sample pairs required')
        weight = _q(weight)
        if weight <= 0:
            raise ValueError('Positive graph weights required')
        pairs.add(tuple(sorted((i, j))))
        ee.append((i, j, weight))
    if not ee:
        raise ValueError('At least one edge required')
    eta = _vector(axis_rms, 2)
    caps = _vector(response_caps, 3)
    weights = _vector(tube_weights, 3)
    radius = _q(tube_radius)
    distance = _interval(distance_interval)
    amplitudes = tuple(_interval(p) for p in amplitude_intervals)
    returns = tuple(_vector(v, 3) for v in return_caps)
    if (len(amplitudes) != 3 or len(returns) != len(ee)
            or min(eta+caps+weights+(radius,)) < 0 or distance[0] <= 0
            or any(lo < 0 or hi > 1 for lo, hi in amplitudes)
            or any(q < 0 or q > 1 for qq in returns for q in qq)):
        raise ValueError('Nonnegative exact caps and positive shared distance required')
    return dict(data_rows=tuple(rows), edges=tuple(ee), sample_count=sample_count,
        axis_rms=eta, response_caps=caps, amplitude_intervals=amplitudes,
        distance_interval=distance, return_caps=returns, tube_weights=weights,
        tube_radius=radius, source_tag=source_tag)


def _psd(matrix, max_operations, max_rational_bits):
    """Exact pivoted-order Schur test; zero pivots require a zero column."""
    a = [list(row) for row in matrix]
    pivots = []
    operations = 0
    for k in range(len(a)):
        pivot = a[k][k]
        if pivot < 0:
            return False, tuple(pivots), operations, 'spectral_bound_not_psd'
        pivots.append(pivot)
        if not pivot:
            if any(a[i][k] for i in range(k+1, len(a))):
                return False, tuple(pivots), operations, 'spectral_bound_not_psd'
            continue
        for i in range(k+1, len(a)):
            for j in range(i, len(a)):
                operations += 1
                if operations > max_operations:
                    return False, tuple(pivots), operations, 'operation_limit'
                value = a[i][j]-a[i][k]*a[j][k]/pivot
                if not _bits((value,), max_rational_bits):
                    return False, tuple(pivots), operations, 'rational_bit_limit'
                a[i][j] = a[j][i] = value
    return True, tuple(pivots), operations, None


def certify_phase_free_graph(data_rows, edges, *, sample_count, axis_rms,
        response_caps, amplitude_intervals, distance_interval, return_caps,
        tube_weights=(F(15, 4), F(25, 12), F(19, 10)), tube_radius=F(5, 32),
        laplacian_upper=None, source_tag='unverified', pair_bound_mode='local_tube', bits=80,
        max_nodes=256, max_edges=20000, max_operations=2000000,
        max_rational_bits=65536):
    """Sufficient whole-declared-cell exclusion from paired graph increments.

    Equal return-cap vectors use an exact common radical. General edge caps
    use outward dyadic coefficient roots. A rational Laplacian norm bound is
    verified against the actual weighted graph, never trusted as metadata.
    Every missing tube or resource condition retains the candidate cell.
    """
    c = _context(data_rows, edges, sample_count, axis_rms, response_caps,
        amplitude_intervals, distance_interval, return_caps, tube_weights,
        tube_radius, source_tag)
    if (any(type(v) is not int or v < 0 for v in
            (bits, max_nodes, max_edges, max_operations, max_rational_bits))
            or bits > 4096 or max_rational_bits < 1):
        raise ValueError('Exact nonnegative resource settings required')
    if pair_bound_mode not in ('local_tube', 'global_half'):
        raise ValueError('Declared local-tube or global-half pair mode required')
    supplied = None if laplacian_upper is None else _q(laplacian_upper)
    if supplied is not None and supplied < 0:
        raise ValueError('Nonnegative spectral upper bound required')
    settings = dict(laplacian_upper=supplied, pair_bound_mode=pair_bound_mode, bits=bits, max_nodes=max_nodes,
        max_edges=max_edges, max_operations=max_operations, max_rational_bits=max_rational_bits)
    out = dict(schema=SCHEMA, context=c, context_sha256=_digest(c), settings=settings,
        status='unresolved', excluded=False, source_binding_verified=False,
        rotor_return_caps_verified=False, endpoint_qualification_verified=False,
        physical_response_caps_verified=False, actual_optical_exclusion_proved=False,
        both_axis_endpoint_half_margins_required=pair_bound_mode == 'global_half',
        local_tube_required=pair_bound_mode == 'local_tube',
        full18_recovery_proved=False, exact_original_RMS_budget=True,
        phase_search_performed=False, optical_evaluations=0)
    if len(c['data_rows']) > max_nodes or len(c['edges']) > max_edges:
        return _finish(dict(out, reason='graph_size_limit'))
    values = tuple(v for row in c['data_rows'] for v in row[1:])
    values += tuple(e[2] for e in c['edges'])+c['axis_rms']+c['response_caps']+c['tube_weights']
    values += tuple(v for p in c['amplitude_intervals'] for v in p)+c['distance_interval']
    values += tuple(v for q in c['return_caps'] for v in q)+(c['tube_radius'],)
    if not _bits(values, max_rational_bits):
        return _finish(dict(out, reason='rational_bit_limit'))
    guards = tuple(2*sum((w*p[1]*q for w, p, q in
        zip(c['tube_weights'], c['amplitude_intervals'], qq)), F(0)) for qq in c['return_caps'])
    out.update(tube_upper_bounds=guards, tube_guard_verified=all(v <= c['tube_radius'] for v in guards))
    if pair_bound_mode == 'local_tube' and not out['tube_guard_verified']:
        return _finish(dict(out, reason='tube_guard_unproved'))
    ids = tuple(r[0] for r in c['data_rows'])
    locations = {v: j for j, v in enumerate(ids)}
    yy = {r[0]: r[1:] for r in c['data_rows']}
    n = len(ids)
    lap = [[F(0) for _ in range(n)] for _ in range(n)]
    energy = F(0)
    for i, j, w in c['edges']:
        p, q = locations[i], locations[j]
        lap[p][p] += w; lap[q][q] += w
        lap[p][q] -= w; lap[q][p] -= w
        energy += w*sum(((yy[j][a]-yy[i][a])**2 for a in (0, 1)), F(0))
    upper = 2*max(lap[i][i] for i in range(n)) if supplied is None else supplied
    difference = tuple(tuple((upper if i == j else F(0))-lap[i][j] for j in range(n)) for i in range(n))
    good, pivots, operations, reason = _psd(difference, max_operations, max_rational_bits)
    out.update(data_energy=energy, laplacian_upper=upper, spectral_psd_pivots=pivots,
               spectral_operations=operations, spectral_bound_verified=good)
    if not good:
        return _finish(dict(out, reason=reason))
    noise_squared = c['sample_count']*upper*sum((v*v for v in c['axis_rms']), F(0))
    mass = sum((e[2] for e in c['edges']), F(0))
    moments = tuple(sum((edge[2]*q[j]**2 for edge, q in zip(c['edges'], c['return_caps'])), F(0)) for j in range(3))
    common = all(q == c['return_caps'][0] for q in c['return_caps'])
    if common:
        objective = (F(0),)+tuple(v*q for v, q in zip(c['response_caps'], c['return_caps'][0]))
        proof = product_linear_support(c['distance_interval'], c['amplitude_intervals'], objective)
        physical_squared = 4*mass*proof['bound']**2
        kind = 'exact_common_return_radical'
        roots = None
    else:
        roots = tuple(_sqrt_upper(v, bits) for v in moments)
        objective = (F(0),)+tuple(2*v*q for v, q in zip(c['response_caps'], roots))
        proof = product_linear_support(c['distance_interval'], c['amplitude_intervals'], objective)
        physical_squared = proof['bound']**2
        kind = 'outward_individual_moment_roots'
    if not _bits((energy, upper, noise_squared, physical_squared)+moments+proof['vertex_values'], max_rational_bits):
        return _finish(dict(out, reason='rational_bit_limit'))
    excluded = strict_root_sum(energy, physical_squared, noise_squared)
    return _finish(dict(out, status='excluded' if excluded else 'unresolved', excluded=excluded,
        reason='strict_energy_gap' if excluded else 'energy_bound_not_separating',
        noise_squared=noise_squared, edge_weight_sum=mass, rotor_energy_moments=moments,
        moment_root_upper=roots, bound_kind=kind, product_support=proof,
        physical_energy_upper=physical_squared, separate_axis_RMS_pooled_conservatively=True))


def verify_phase_free_graph(data_rows, edges, certificate, **kwargs):
    """Replay against caller-owned actual rows, graph and all declarations."""
    try:
        actual = certify_phase_free_graph(data_rows, edges, **kwargs)
        return actual == certificate and _digest(actual) == _digest(certificate)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return False

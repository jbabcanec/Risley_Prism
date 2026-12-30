"""Exact observation-only NO bound from the full zero-wedge scan range.

Scope: the independent-axis optical model, all 18 unknowns, original binary64
native priors. No unknown hardware is supplied as calibration. The two systems
constructed below are ambiguity witnesses inside that prior, not narrower
assumptions about the unknown system. This is a sufficient NO test only.

With all wedges zero, refraction through each parallel slab restores the air
slope b. Its glass slope is b/sqrt(n^2+(n^2-1)b^2). Thus every sampled output is
  s + (6+2*g+d)*b + 3*sum_i b/sqrt(n_i^2+(n_i^2-1)*b^2).
The full zero-wedge family has image exactly [-H,H]^2, where
  H = 5 + 236*t + 9*t/sqrt(n_min^2+(n_min^2-1)*t^2), t=tan(25 degrees).
Indeed each summand is odd, strictly increasing in b, and decreasing in n for
b>0. The maxima use g=15,d=200,n_i=n_min,s=5,b=t. Keeping these same geometry
and glass values, the continuous monotone slope map plus s in [-5,5] attains
the whole interval. The two axes choose their slopes independently.

For data extrema m_a,M_a, the smallest noise allowing any constant scan is
  max_a { (M_a-m_a)/2, M_a-H, -H-m_a, 0 }.
An exact rational upper bound is attained by clipping each data midrange to
[-H_lower,H_lower]. Changing N1 from -3.5 to +3.5 and ay1 from -18 to +18
leaves these scans identical, proving native minimax floors 3.5 and 18 in
those coordinates whenever the constant scan fits the supplied data.

All transcendental endpoints are handled by exact algebraic isolation, and
square roots by integer arithmetic. There is no optimizer, SMT call, optical
case search, statistical assumption, or dependence on fitted parameters.
"""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction as Q
import hashlib
import json
from math import isqrt
from pathlib import Path

import numpy as np

from . import exact_prior


SCHEMA = 'expanded_constant_scan_obstruction.v1'


def _q(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(name+' must not be Boolean')
    if isinstance(value, Q):
        return value
    if isinstance(value, (int, np.integer)):
        return Q(int(value))
    if isinstance(value, Decimal):
        if value.is_finite():
            return Q(value)
    elif isinstance(value, (float, np.floating)) and np.isfinite(value):
        # Preserve extended precision and mixed Python integer/float inputs.
        # Never coerce the record to float64 before inspecting its scalars.
        if hasattr(value, 'as_integer_ratio'):
            return Q(*value.as_integer_ratio())
    raise ValueError(name+' must be a finite exact real scalar')


def _record(value):
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError('record must have shape (n,2)') from exc
    if raw.ndim != 2 or raw.shape[1] != 2 or raw.shape[0] < 1:
        raise ValueError('record must have nonempty shape (n,2)')
    return tuple(tuple(_q(v, 'record') for v in row) for row in raw)


def _tolerance(value):
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError('tolerance must be scalar or an 18-vector') from exc
    if raw.shape == ():
        values = (_q(raw.item(), 'tolerance'),)*18
    elif raw.shape == (18,):
        values = tuple(_q(v, 'tolerance') for v in raw)
    else:
        raise ValueError('tolerance must be scalar or an 18-vector')
    if any(v <= 0 for v in values):
        raise ValueError('every native tolerance must be strictly positive')
    return values


def _pair(value):
    return [value.numerator, value.denominator]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _display(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except OverflowError:
        return None


def _floor_dyadic(value, bits):
    scale = 1 << bits
    return Q(value.numerator*scale//value.denominator, scale)


def _ceil_dyadic(value, bits):
    return -_floor_dyadic(-value, bits)


def _sqrt_bounds(value, bits):
    """Exact dyadic enclosure, using floor(sqrt(floor(q*2^(2b))))."""
    if value < 0:
        raise ValueError('Negative radicand')
    scale = 1 << bits
    k = isqrt(value.numerator*scale*scale//value.denominator)
    lo = Q(k, scale)
    hi = lo if lo*lo == value else Q(k+1, scale)
    if not lo*lo <= value <= hi*hi:
        raise AssertionError('Integer square-root enclosure failed')
    return lo, hi


def _beam_bounds(bits):
    cap = exact_prior.CAPS['beam']
    validation = cap.validate()
    if cap.angle_pi_fraction != Q(5, 36):
        raise AssertionError('The original beam cap is not 25 degrees')
    lo, hi = cap.lower, cap.upper
    polynomial = cap.polynomial
    sign = 1 if exact_prior._evaluate(polynomial, lo) > 0 else -1
    while hi-lo > Q(1, 1 << (bits+4)):
        mid = (lo+hi)/2
        value = exact_prior._evaluate(polynomial, mid)
        if value == 0:
            lo = hi = mid
            break
        if (value > 0) == (sign > 0):
            lo = mid
        else:
            hi = mid
    return _floor_dyadic(lo, bits), _ceil_dyadic(hi, bits), validation


def _range_certificate(bits):
    if type(bits) is not int or not 16 <= bits <= 1024:
        raise ValueError('precision_bits must be an integer from 16 through 1024')
    prior = exact_prior.transformed_prior()
    expected = {0: (-Q(7,2), Q(7,2)), 6: (Q(-18),Q(18)),
                12: (Q(50),Q(200)), 13: (Q(2),Q(15)),
                14: (Q(-25),Q(25)), 15: (Q(-25),Q(25)),
                16: (Q(-5),Q(5)), 17: (Q(-5),Q(5))}
    if any((prior[j].native_lower, prior[j].native_upper) != bounds for j,bounds in expected.items()):
        raise AssertionError('The proof constants do not match the original prior')
    n = exact_prior.ORIGINAL_GLASS_LO
    if n <= 1 or any(prior[j].native_lower != n for j in (9,10,11)):
        raise AssertionError('Unexpected original glass lower endpoint')
    tlo, thi, isolation = _beam_bounds(bits+8)
    dlo = n*n+(n*n-1)*tlo*tlo
    dhi = n*n+(n*n-1)*thi*thi
    _, sqrt_dlo_hi = _sqrt_bounds(dlo, bits+8)
    sqrt_dhi_lo, _ = _sqrt_bounds(dhi, bits+8)
    # b/sqrt(n^2+(n^2-1)b^2) is strictly increasing: derivative n^2/D^(3/2)>0.
    hlo = _floor_dyadic(5+236*tlo+9*tlo/sqrt_dlo_hi, bits)
    hhi = _ceil_dyadic(5+236*thi+9*thi/sqrt_dhi_lo, bits)
    if not 5 < hlo <= hhi:
        raise AssertionError('Invalid constant-scan range enclosure')
    return prior, n, hlo, hhi, dict(
        H_formula='5 + 236*t + 9*t/sqrt(n_min^2+(n_min^2-1)*t^2)',
        t_definition='tan(25*pi/180)', n_min_exact=_pair(n),
        t_isolation=isolation, t_interval_exact=[_pair(tlo),_pair(thi)],
        H_interval_exact=[_pair(hlo),_pair(hhi)], H_interval_display=[_display(hlo),_display(hhi)],
        precision_bits=bits, arithmetic='exact rational, Sturm isolation, integer square root',
        constant_scan_image='[-H,H] x [-H,H]',
        scope='all zero-wedge systems within the original independent-axis prior')


def _slope_witness(center, n):
    """Algebraic inverse of the monotone flat map, not a numerical fit.

    If C=abs(center)-5>0, the positive slope b is the unique root on
    (0,C/236) of (C-236*b)^2*(n^2+(n^2-1)*b^2)-81*b^2=0.
    On this interval C-236*b>0, so squaring is reversible. The derivative
    of 236*b+9*b/sqrt(D) is 236+9*n^2/D^(3/2)>0. Existence below tan25
    follows from abs(center)<=H_lower<=H, proved before this function.
    """
    if abs(center) <= 5:
        return dict(kind='rational', value=[0,1]), center
    sign = 1 if center > 0 else -1
    c = abs(center)-5
    n2, a = n*n, n*n-1
    coefficients = [c*c*n2, -472*c*n2, 236*236*n2+c*c*a-81, -472*c*a, 236*236*a]
    lo, hi = c/(236+9/n), c/236
    count = exact_prior.sturm_root_count(coefficients, lo, hi)
    if (count != 1 or not 0 < lo < hi == c/236 or
            not exact_prior._evaluate(coefficients,lo) > 0 > exact_prior._evaluate(coefficients,hi)):
        raise AssertionError('Flat beam witness root is not uniquely isolated')
    return dict(kind='signed_real_algebraic', sign=sign,
        positive_root_polynomial_ascending_exact=list(map(_pair, coefficients)),
        positive_root_isolating_interval_exact=[_pair(lo),_pair(hi)],
        exact_sturm_root_count=count, squared_equation_guard='0 < b < C/236',
        unsquared_branch_guard_verified=True, isolating_interval_endpoints_included=False,
        native_beam_angle='sign*180*atan(b)/pi',
        native_beam_angle_in_original_prior=True,
        beam_cap_justification='G strictly increasing and C <= H_lower-5 <= G(tan25)',
        unsquared_equation='236*b + 9*b/sqrt(n_min^2+(n_min^2-1)*b^2) = C',
        C_exact=_pair(c)), Q(5*sign)


def certify_constant_scan_regime(record, tolerance=Q(1,1000), *, precision_bits=96):
    """Compile the exact sufficient closed noise ray, using observations only.

    The sharp constant-family threshold is enclosed, not rounded and treated
    as exact. The rational sufficient threshold is actually attained by the
    returned algebraic witnesses. Failure says nothing about other families.
    Tolerance is a positive scalar or 18-vector in native units, not prior-scaled.
    """
    y = _record(record)
    tau = _tolerance(tolerance)
    prior, n, hlo, hhi, range_proof = _range_certificate(precision_bits)
    centers, axis_proofs = [], []
    threshold_lo = threshold_hi = Q(0)
    for axis in range(2):
        m, maximum = min(row[axis] for row in y), max(row[axis] for row in y)
        midrange = (m+maximum)/2
        center = max(-hlo, min(hlo, midrange))
        lower = max((maximum-m)/2, maximum-hhi, -hhi-m, Q(0))
        upper = max((maximum-m)/2, maximum-hlo, -hlo-m, Q(0))
        attained = max(abs(row[axis]-center) for row in y)
        if attained != upper or not lower <= upper:
            raise AssertionError('Constant-output minimax threshold identity failed')
        threshold_lo, threshold_hi = max(threshold_lo, lower), max(threshold_hi, upper)
        centers.append(center)
        axis_proofs.append(dict(observation_min_exact=_pair(m), observation_max_exact=_pair(maximum),
            witness_constant_exact=_pair(center),
            sharp_threshold_interval_exact=[_pair(lower),_pair(upper)],
            witness_residual_exact=_pair(attained)))
    slopes, sources = zip(*(_slope_witness(c, n) for c in centers))
    def rational(v):
        return dict(kind='rational', value=_pair(v))
    parameters = [rational(Q(0)) for _ in range(18)]
    for j in (9,10,11):
        parameters[j] = rational(n)
    parameters[12], parameters[13] = rational(Q(200)), rational(Q(15))
    for axis in range(2):
        slope = slopes[axis]
        parameters[14+axis] = (rational(Q(0)) if slope['kind'] == 'rational' else
                              dict(kind='angle_from_exact_slope', slope=slope))
        parameters[16+axis] = rational(sources[axis])
    first, second = list(parameters), list(parameters)
    first[0], second[0] = rational(-Q(7,2)), rational(Q(7,2))
    first[6], second[6] = rational(Q(-18)), rational(Q(18))
    data = [[_pair(v) for v in row] for row in y]
    native_prior = [[_pair(row.native_lower), _pair(row.native_upper)] for row in prior]
    binding = dict(observations_exact=data, tolerance_exact=list(map(_pair,tau)), native_prior_exact=native_prior,
                   model='independent_axis', clock='ideal_k_over_20', precision_bits=precision_bits)
    sources_hash = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   (Path(__file__), Path(exact_prior.__file__))}
    floors = [Q(7,2) if j == 0 else Q(18) if j == 6 else Q(0) for j in range(18)]
    separating = [j for j in range(18) if floors[j] > tau[j]]
    separated = bool(separating)
    principal = separating[0] if separated else None
    return dict(schema=SCHEMA, status='CERTIFIED_AMBIGUITY_REGIME' if separated else 'OUTSIDE_CERTIFIED_REGIME',
        model='independent_axis', clock='ideal_k_over_20', original_prior=True,
        unknown_coordinates=18, all_samples=True, n_samples=len(y),
        native_names=list(exact_prior.NATIVE_NAMES), input_binding=binding, input_sha256=_digest(binding),
        record_sha256=_digest(data), source_hashes=sources_hash, range_certificate=range_proof,
        exact_threshold_formula='max_a{(M_a-m_a)/2, M_a-H, -H-m_a, 0}',
        eta_min_interval_exact=[_pair(threshold_lo),_pair(threshold_hi)],
        eta_min_exact=_pair(threshold_hi), eta_min_display=_display(threshold_hi),
        sufficient_threshold_is_attained=True, lower_endpoint_included=True,
        threshold_is_only_for_constant_scan_family=True,
        threshold_exactly_resolved=threshold_lo == threshold_hi,
        below_sufficient_threshold='UNRESOLVED: other physical families are not excluded',
        constant_outputs_exact=list(map(_pair, centers)), axis_proofs=axis_proofs,
        endpoint_parameters_exact=[first,second],
        endpoints_are_witnesses_not_prior_restrictions=True,
        separating_coordinate=exact_prior.NATIVE_NAMES[principal] if principal is not None else None,
        separating_coordinates=[exact_prior.NATIVE_NAMES[j] for j in separating],
        native_separation_exact=_pair(2*floors[principal]) if principal is not None else None,
        native_minimax_floor_exact=_pair(floors[principal]) if principal is not None else None,
        coordinate_minimax_lower_bounds_exact=list(map(_pair,floors)),
        native_coordinate_separations_exact=[_pair(2*v) for v in floors],
        exceeds_twice_tolerance=[floors[j] > tau[j] for j in range(18)],
        tolerance_exact=list(map(_pair,tau)), separation_strictly_exceeds_twice_tolerance=separated,
        nonrecoverable_for_all_eta_at_or_above_threshold=separated,
        physical_proof=dict(method='exact_parallel_slab_induction',
            air_slope_restored_after_every_slab=True,
            glass_slope='b/sqrt(n^2+(n^2-1)*b^2)',
            glass_radicand_lower_bound_exact=_pair(n*n),
            exit_tir_margin_squared='1/(1+b^2) >= cos(25*pi/180)^2 > 0',
            axial_air_cosine='1/sqrt(1+b^2) >= cos(25*pi/180) > 0',
            flat_plane_intersection_denominator_exact=[1,1],
            thickness_exact=[3,1], gap_exact=[15,1], screen_distance_exact=[200,1],
            all_rotor_speeds_invisible_when_wedges_zero=True,
            all_rotor_phases_invisible_when_wedges_zero=True,
            all_samples_certified_by_same_constant_identity=True),
        numerical_optimizer_calls=0, smt_calls=0, optical_forward_calls=0,
        no_case_search=True, no_truth_or_fitted_parameters_read=True,
        general_yes_no_decision=False)


def constant_scan_bound(record, eta, tolerance=Q(1,1000), *, precision_bits=96):
    """Fresh actual-record test; never trusts a caller-supplied proof flag."""
    allowance = _q(eta, 'eta')
    if allowance < 0:
        raise ValueError('eta must be nonnegative')
    proof = certify_constant_scan_regime(record, tolerance, precision_bits=precision_bits)
    lower, upper = (Q(*pair) for pair in proof['eta_min_interval_exact'])
    applies = allowance >= upper and proof['separation_strictly_exceeds_twice_tolerance']
    proof.update(status='NOT_RECOVERABLE' if applies else 'OUTSIDE_CERTIFIED_REGIME',
        certified=applies, allowance_exact=_pair(allowance),
        exact_constant_family_incompatible=allowance < lower,
        reason=('two original-prior systems fit every observation and exceed twice a requested native tolerance' if applies else
                'this sufficient constant-scan obstruction does not decide the requested recovery'))
    return proof

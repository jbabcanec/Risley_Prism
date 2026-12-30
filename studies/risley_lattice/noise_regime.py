"""Sufficient actual-record ambiguity regimes, with no case search.

An endpoint pair proves nonrecoverability at every noise allowance at or
above its checked residual threshold, provided a native separation is
strictly greater than twice the requested accuracy. Failure to establish
this sufficient condition is unresolved. It is not a recoverability proof.

The flat-family theorem is exact: zero wedges and zero beam angles give
F(theta)[k] = (bm_px, bm_py), with all physical margins equal to one.
Its threshold is minimal within that family only. The scope is the sampled
independent-axis model, original binary64 prior, and ideal times k/20.
"""
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .decision_clock import forward_point_ideal
from .ivx import MarginError, ihi, ilo
from .model import LO, HI, NAMES


MODEL = 'independent_axis'
GRID = 'ideal_k_over_20'
SCHEMA = 'actual_record_ambiguity_noise_regime.v1'
_FREE_FLAT = (0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 13)


def _q(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(name + ' must be a finite real number, not Boolean')
    if isinstance(value, F):
        return value
    if isinstance(value, (int, np.integer)):
        return F(int(value))
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return F.from_float(float(value))
    raise ValueError(name + ' must be a finite real int, float or Fraction')


def _array(value, name):
    try:
        return np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(name + ' has an invalid shape') from exc


def _record(record):
    raw = _array(record, 'record')
    if raw.ndim != 2 or raw.shape[1] != 2 or raw.shape[0] < 1:
        raise ValueError('record must have nonempty shape (n_samples, 2)')
    return tuple(tuple(_q(v, 'record') for v in row) for row in raw)


def _tolerance(value):
    raw = _array(value, 'tolerance')
    if raw.shape == ():
        raw = np.repeat(raw.reshape(1), 18)
    if raw.shape != (18,):
        raise ValueError('tolerance must be a scalar or an 18-vector')
    values = tuple(_q(v, 'tolerance') for v in raw)
    if any(v <= 0 for v in values):
        raise ValueError('tolerance must be strictly positive')
    return values


def _parameters(value):
    raw = _array(value, 'parameters')
    if raw.shape != (18,):
        raise ValueError('parameters must be an 18-vector')
    exact = tuple(_q(v, 'parameters') for v in raw)
    if any(not F.from_float(float(lo)) <= v <= F.from_float(float(hi))
           for v, lo, hi in zip(exact, LO, HI)):
        raise ValueError('parameters must lie in the original native prior')
    # The point oracle takes binary64 parameters, so never silently round
    # a different exact rational endpoint before checking its physics.
    if any(F.from_float(float(v)) != v for v in exact):
        raise ValueError('point-check parameters must be exactly representable in binary64')
    return exact


def _pair(value):
    return [value.numerator, value.denominator]


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def _display(value, *, upper):
    """Outward display only; exact rational fields govern every decision."""
    try:
        result = float(value)
    except OverflowError:
        return None
    if not math.isfinite(result):
        return None
    represented = F.from_float(result)
    if (upper and represented < value) or (not upper and represented > value):
        result = float(np.nextafter(result, np.inf if upper else -np.inf))
    return result if math.isfinite(result) else None


def _sources():
    root = Path(__file__).resolve().parent
    names = ('noise_regime.py', 'decision_clock.py', 'fmodel.py', 'ivx.py', 'model.py')
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def _base(record, tolerance, endpoints, route):
    data = [[_pair(v) for v in row] for row in record]
    binding = dict(model=MODEL, grid=GRID, observations_exact=data,
                   tolerance_exact=list(map(_pair, tolerance)),
                   endpoints_exact=[[ _pair(v) for v in x] for x in endpoints],
                   prior_lower_exact=[_pair(F.from_float(float(v))) for v in LO],
                   prior_upper_exact=[_pair(F.from_float(float(v))) for v in HI])
    floors = tuple(abs(a-b)/2 for a, b in zip(*endpoints))
    separated = [floor > tol for floor, tol in zip(floors, tolerance)]
    return dict(schema=SCHEMA, status='UNRESOLVED', model=MODEL, grid=GRID,
                route=route, all_samples=True, n_samples=len(record),
                original_prior=True, unknown_coordinates=18, physical_order_preserved=True,
                input_binding=binding, input_sha256=_digest(binding),
                record_sha256=_digest(data), record_hash_format='canonical_exact_rational_json',
                source_hashes=_sources(), native_names=list(NAMES),
                coordinate_minimax_lower_bounds_exact=list(map(_pair, floors)),
                coordinate_minimax_lower_bounds=[_display(v, upper=False) for v in floors],
                exceeds_twice_tolerance=separated,
                eta_min_exact=None, eta_min=None, lower_endpoint_included=True,
                upper_endpoint=None, unbounded_above=True,
                nonrecoverable_for_all_eta_at_or_above_threshold=False,
                below_threshold='UNRESOLVED', global_recovery_boundary_known=False,
                scope='actual supplied record; sampled independent-axis model; original prior',
                endpoints_are_witnesses_not_prior_restrictions=True)


def _finish(result, threshold):
    result.update(eta_min_exact=_pair(threshold), eta_min=_display(threshold, upper=True),
                  compatible_endpoint_pair_for_all_eta_at_or_above_threshold=True)
    if any(result['exceeds_twice_tolerance']):
        result.update(status='CERTIFIED_AMBIGUITY_REGIME',
                      nonrecoverable_for_all_eta_at_or_above_threshold=True,
                      reason='both endpoints fit this record above the closed threshold and a native separation exceeds twice tolerance')
    else:
        result['reason'] = 'pair separation does not strictly exceed twice tolerance'
    return result


def _check_endpoint(endpoint, record):
    try:
        fm, fr, margins = forward_point_ideal(np.array(endpoint, dtype=float), len(record))
        lower, upper = ilo(fm, fr), ihi(fm, fr)
        if (not np.isfinite(lower).all() or not np.isfinite(upper).all()
                or np.any(lower > upper)):
            return dict(status='UNRESOLVED', physical_branch='inconclusive',
                        reason='nonfinite or invalid interval trace')
    except (MarginError, OverflowError, FloatingPointError, ValueError) as exc:
        return dict(status='UNRESOLVED', physical_branch='inconclusive', reason=str(exc))
    # Subtract the actual observations exactly, avoiding any second rounding
    # of rational input observations or of the residual threshold.
    y = [v for row in record for v in row]
    residual = max(max(abs(F.from_float(float(lo))-v), abs(F.from_float(float(hi))-v))
                   for lo, hi, v in zip(lower, upper, y))
    return dict(status='CERTIFIED_PHYSICAL_TRACE', physical_branch='certified',
                all_samples=True, grid=GRID, margins={k: float(v) for k, v in margins.items()},
                residual_upper_exact=_pair(residual), residual_upper=_display(residual, upper=True),
                arithmetic_assumptions='ivx A-fp and A-libm; exact rational observation subtraction')


def certify_ambiguity_regime(a, b, record, tolerance=.001):
    """Certify a closed ray of noise levels causing actual-record ambiguity.

    Endpoints must be original-prior binary64 points. Observations and
    tolerances may also be exact Fractions. Every endpoint trace is freshly
    checked on ideal k/20 times; no supplied compatibility flag is trusted.
    The exact threshold is max of the two validated residual upper bounds.
    No classification below that threshold follows from this certificate.
    """
    endpoints = (_parameters(a), _parameters(b))
    y, tol = _record(record), _tolerance(tolerance)
    result = _base(y, tol, endpoints, 'verified_endpoint_pair')
    checks = [_check_endpoint(x, y) for x in endpoints]
    result['endpoint_checks'] = checks
    if not all(c['physical_branch'] == 'certified' for c in checks):
        result['reason'] = 'both physical endpoint traces were not certified'
        return result
    threshold = max(F(*c['residual_upper_exact']) for c in checks)
    return _finish(result, threshold)


def certify_flat_record_regime(record, tolerance=.001):
    """Exact constant-output-family threshold, without numerical searching.

    For each axis [m,M], min_{s in [-5,5]} max_k |y_k-s| equals
    max((M-m)/2, M-5, -5-m, 0), attained at clip((m+M)/2,-5,5).
    Zero wedges and zero beam angles make every interface normal incidence:
    sin(phi)=slope=tcur=cy=sf0=0 and TIR=sf2=den=1. Induction over all six
    interfaces leaves the workpiece position exactly equal to the source.
    Speeds, phases, indices, distance and gap can take either prior endpoint.
    Thus two exact physical witnesses fit every observation at the threshold.
    This is a sufficient ambiguity regime, not the complete inverse boundary.
    """
    y, tol = _record(record), _tolerance(tolerance)
    original_lo = tuple(F.from_float(float(v)) for v in LO)
    original_hi = tuple(F.from_float(float(v)) for v in HI)
    sources, axis_bounds, axis_proofs = [], [], []
    for axis in range(2):
        values = [row[axis] for row in y]
        lo, hi = min(values), max(values)
        source_lo, source_hi = original_lo[16+axis], original_hi[16+axis]
        source = min(source_hi, max(source_lo, (lo+hi)/2))
        floor = max((hi-lo)/2, hi-source_hi, source_lo-lo, F(0))
        actual = max(abs(v-source) for v in values)
        if actual != floor:
            raise AssertionError('Exact constant-output minimax identity failed')
        sources.append(source); axis_bounds.append(floor)
        axis_proofs.append(dict(observation_min_exact=_pair(lo), observation_max_exact=_pair(hi),
                               source_exact=_pair(source), minimum_eta_exact=_pair(floor)))
    a = [(lo+hi)/2 for lo, hi in zip(original_lo, original_hi)]
    b = list(a)
    for j in (3, 4, 5, 14, 15):
        a[j] = b[j] = F(0)
    for j in _FREE_FLAT:
        a[j], b[j] = original_lo[j], original_hi[j]
    a[16:18] = sources; b[16:18] = sources
    if any(not lo <= v <= hi for x in (a, b) for lo, v, hi in zip(original_lo, x, original_hi)):
        raise AssertionError('Flat witnesses escaped the original prior')
    threshold = max(axis_bounds)
    result = _base(y, tol, (tuple(a), tuple(b)), 'analytic_flat_family')
    result.update(constant_source_exact=list(map(_pair, sources)), axis_minimax_proofs=axis_proofs,
                  minimum_eta_within_flat_family_exact=_pair(threshold),
                  minimum_is_only_for_flat_family=True, numerical_search_performed=False,
                  flat_family_free_native_indices=list(_FREE_FLAT),
                  physical_identity='zero wedges and zero beam angles imply F(theta)[k] = source for every k',
                  endpoint_checks=[dict(status='CERTIFIED_PHYSICAL_TRACE', physical_branch='certified',
                      method='exact_normal_incidence_induction', grid=GRID, all_samples=True,
                      margins_exact=dict(tir=[1, 1], fwd=[1, 1], graze=[1, 1]),
                      residual_upper_exact=_pair(threshold), residual_upper=_display(threshold, upper=True))
                      for _ in range(2)])
    return _finish(result, threshold)


def regime_applies(proof, eta):
    """Evaluate a freshly computed regime's exact closed threshold.

    This convenience predicate is not an imported-proof verifier. Call the
    certifier again when inputs, endpoints, model, clock or source change.
    """
    allowance = _q(eta, 'eta')
    if allowance < 0:
        raise ValueError('eta must be nonnegative')
    if not isinstance(proof, dict):
        raise ValueError('proof must be a regime result mapping')
    if (proof.get('schema') != SCHEMA or proof.get('model') != MODEL
            or proof.get('grid') != GRID or proof.get('status') != 'CERTIFIED_AMBIGUITY_REGIME'
            or proof.get('nonrecoverable_for_all_eta_at_or_above_threshold') is not True):
        return False
    value = proof.get('eta_min_exact')
    if (not isinstance(value, list) or len(value) != 2
            or any(type(v) is not int for v in value) or value[1] <= 0 or value[0] < 0):
        raise ValueError('proof has an invalid exact threshold')
    return allowance >= F(*value)

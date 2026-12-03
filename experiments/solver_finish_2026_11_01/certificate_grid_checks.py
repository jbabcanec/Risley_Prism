#!/usr/bin/env python3
"""Focused regression for second-order certificate acquisition-grid binding.

No inverse search is run. Centers are numerical estimates saved by the
October 23 blind regression. Synthetic truth creates observations and scores
the resulting conditional enclosures; it is not supplied to certification.
The immutable September snapshot is byte-identical to the pre-change module.
Run from the repository root with Python; results are printed as JSON and
saved beside this script as certificate_grid_checks.json.
"""
import os

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risley_lattice.model import DT, battery_cases, vec2pat

C = importlib.import_module('risley_lattice.certify_det2')
BASELINE = ROOT / 'experiments/results/lisa_2026_09_10/full_replay_v1/source_snapshot/risley_lattice/certify_det2.py'
BASELINE_SHA256 = '32a69323995f27dd25a26e1e778eae917454818b3d6feb7fb866b8207397ce88'
ESTIMATES = ROOT / 'experiments/meeting_oct6/out/regress_windows_2026_10_23/r0.jsonl'
ETA = 1e-8


def assert_same(expected, actual, path='result'):
    """Compare every baseline field exactly, permitting added metadata only."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            assert key in actual, f'{path}: missing {key}'
            assert_same(value, actual[key], f'{path}.{key}')
    elif isinstance(expected, np.ndarray):
        assert np.array_equal(expected, actual, equal_nan=True), path
    elif isinstance(expected, tuple):
        assert len(expected) == len(actual), path
        for index, (left, right) in enumerate(zip(expected, actual)):
            assert_same(left, right, f'{path}[{index}]')
    elif isinstance(expected, float) and np.isnan(expected):
        assert np.isnan(actual), path
    else:
        assert expected == actual, f'{path}: {expected!r} != {actual!r}'


def outward_native_export(baseline):
    """Only intended numerical delta: round native-coordinate bounds upward."""
    if isinstance(baseline, tuple):
        return tuple(outward_native_export(value) for value in baseline)
    if isinstance(baseline, dict):
        copied = dict(baseline)
        if 'b' in copied:
            copied['b'] = np.nextafter(copied['b'], np.inf)
        return copied
    return baseline


def assert_scope(cert, n, duration, mask=None):
    if mask is None:
        mask = np.ones(n, dtype=bool)
    grid, scope = cert['grid'], cert['sample_scope']
    times = np.arange(0, duration, duration / n)[:n]
    assert grid['n_points'] == n
    assert grid['time_limit'] == duration
    assert grid['dt'] == duration / n
    assert grid['last_sample_time'] == times[-1]
    assert scope['total_samples'] == n
    assert scope['retained_samples'] == int(mask.sum())
    assert scope['all_samples'] == bool(mask.all())
    assert scope['retained_indices'] == np.flatnonzero(mask).tolist()


def assert_closed_and_scored(cert, estimate, truth):
    assert cert['ok'] and cert['injective'], cert.get('reason')
    assert cert['beta'] < 1
    assert all(value > 0 for value in cert['margins'].values())
    # This is synthetic scoring only, not evidence of blind/global recovery.
    assert np.all(np.abs(estimate - truth) <= cert['b'])


def expect_value_error(name, callback, recorded):
    try:
        callback()
    except ValueError as error:
        recorded.append({'check': name, 'rejected': str(error)})
    else:
        raise AssertionError(f'{name}: expected ValueError')


def main():
    started = time.monotonic()
    source_hashes_at_start = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (ROOT / 'risley_lattice/certify_det2.py', Path(__file__).resolve())
    }
    source = BASELINE.read_bytes()
    assert hashlib.sha256(source).hexdigest() == BASELINE_SHA256
    previous = types.ModuleType('risley_lattice._certificate_grid_baseline')
    previous.__package__ = 'risley_lattice'
    exec(compile(source, str(BASELINE), 'exec'), previous.__dict__)
    rows = [json.loads(line) for line in ESTIMATES.read_text().splitlines()]
    saved = next(row for row in rows if row['kind'] == 'battery' and row['i'] == 0 and not row['sweep'])
    estimate = np.asarray(saved['x'], dtype=float)
    truth = battery_cases()[saved['i']]
    standard = vec2pat(truth)
    checks = []

    old = previous.certify_det2(estimate, standard, ETA)
    default = C.certify_det2(estimate, standard, ETA)
    explicit = C.certify_det2(estimate, standard, ETA, time_limit=10.0)
    assert_same(outward_native_export(old), default)
    assert_same(default, explicit)
    assert_scope(default, 200, 10.0)
    assert_closed_and_scored(default, estimate, truth)
    checks.append({'check': 'standard_200_against_byte_identical_baseline',
                   'exact_original_fields_except_native_bound_export': True,
                   'native_bound_export': 'exactly one nextafter toward +infinity'})
    print('PASS: 200-sample baseline and explicit-grid equality', file=sys.stderr, flush=True)
    old_search = previous.certify_eta_max2(estimate, standard, lo=ETA, hi=2*ETA, steps=1)
    new_search = C.certify_eta_max2(estimate, standard, lo=ETA, hi=2*ETA, steps=1)
    assert_same(outward_native_export(old_search), new_search)
    assert_scope(new_search[1], 200, 10.0)
    checks.append({'check': 'standard_eta_search_baseline',
                   'exact_original_fields_except_native_bound_export': True,
                   'native_bound_export': 'exactly one nextafter toward +infinity'})
    print('PASS: standard eta-search baseline', file=sys.stderr, flush=True)

    for n, duration, label in ((173, 173*DT, '173_default_20hz'),
                                (320, 12.0, '320_explicit_nondefault_duration')):
        pattern = vec2pat(truth, n, duration)
        kwargs = {} if n == 173 else {'time_limit': duration}
        cert = C.certify_det2(estimate, pattern, ETA, **kwargs)
        assert_scope(cert, n, duration)
        assert_closed_and_scored(cert, estimate, truth)
        eta_star, star = C.certify_eta_max2(estimate, pattern, lo=ETA,
                                           hi=2*ETA, steps=1, **kwargs)
        assert eta_star is not None
        assert_scope(star, n, duration)
        assert_closed_and_scored(star, estimate, truth)
        checks.append({'check': label, 'beta': cert['beta'],
                       'max_native_bound': float(np.max(cert['b'])),
                       'margins': cert['margins'], 'eta_search': eta_star})
        print(f'PASS: {label}', file=sys.stderr, flush=True)

    n, duration = 173, 7.25
    pattern = vec2pat(truth, n, duration)
    mask = np.ones(n, dtype=bool)
    mask[[0, 17, n-1]] = False
    masked = C.certify_det2(estimate, pattern, ETA, mask, time_limit=duration)
    contaminated = pattern.copy()
    contaminated[~mask] += 1e6
    masked_contaminated = C.certify_det2(estimate, contaminated, ETA, mask,
                                       time_limit=duration)
    assert_same(masked, masked_contaminated)
    assert_scope(masked, n, duration, mask)
    assert_closed_and_scored(masked, estimate, truth)
    # Preserve positional preconditioner callers of the private core helper.
    private = C._core2(estimate, pattern, mask, 'pinv', time_limit=duration)
    assert private['grid']['n_points'] == n and private['mkeep'] == 2*mask.sum()
    checks.append({'check': 'masked_scope_and_discarded_sample_independence',
                   'retained': int(mask.sum()), 'total': n})

    invalid = []
    def check(name, **kwargs):
        args = dict(x18=estimate, pattern=standard, eta=ETA)
        args.update(kwargs)
        expect_value_error(name, lambda: C.certify_det2(**args), invalid)

    check('empty_pattern', pattern=np.empty((0, 2)))
    check('flat_pattern', pattern=standard.ravel())
    check('wrong_coordinate_count', pattern=np.zeros((200, 3)))
    nonfinite = standard.copy(); nonfinite[0, 0] = np.nan
    check('nonfinite_pattern', pattern=nonfinite)
    check('complex_pattern', pattern=standard.astype(complex))
    check('wrong_center_shape', x18=estimate[None, :])
    bad_center = estimate.copy(); bad_center[0] = np.inf
    check('nonfinite_center', x18=bad_center)
    check('wrong_mask_shape', smask=np.ones(199, bool))
    check('empty_mask_scope', smask=np.zeros(200, bool))
    bad_mask = np.ones(200); bad_mask[0] = np.nan
    check('nonfinite_mask', smask=bad_mask)
    bad_mask[0] = 0.5
    check('nonboolean_mask', smask=bad_mask)
    for value in (0, -1, np.nan, np.inf, [10.0], True):
        check(f'invalid_duration_{value}', time_limit=value)
    for value in (-1, np.nan, np.inf, [ETA], True):
        check(f'invalid_eta_{value}', eta=value)
    for name, kwargs in (
            ('zero_search_low', {'lo': 0}), ('negative_search_low', {'lo': -1}),
            ('unordered_search_bounds', {'lo': 1e-3, 'hi': 1e-4}),
            ('nonfinite_search_high', {'hi': np.inf}),
            ('negative_steps', {'steps': -1}), ('fractional_steps', {'steps': 0.5}),
            ('boolean_steps', {'steps': True}),
            ('search_invalid_grid', {'time_limit': 0}),
            ('search_invalid_mask', {'smask': np.zeros(200, bool)})):
        expect_value_error(name, lambda kwargs=kwargs: C.certify_eta_max2(
            estimate, standard, **kwargs), invalid)

    output = {'passed': True, 'model': 'canonical independent-axis',
              'scope': 'certificate API regression; no inverse-search or global-accuracy result',
              'baseline_sha256': BASELINE_SHA256,
              'source_hashes_at_start': source_hashes_at_start,
              'center_source': str(ESTIMATES.relative_to(ROOT)),
              'checks': checks, 'invalid_input_checks': invalid,
              'seconds': round(time.monotonic() - started, 3)}
    rendered = json.dumps(output, indent=2)
    Path(__file__).with_suffix('.json').write_text(rendered + '\n', encoding='utf-8')
    print(rendered)


if __name__ == '__main__':
    main()

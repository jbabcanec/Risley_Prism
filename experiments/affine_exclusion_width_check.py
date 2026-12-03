"""Predeclared nonlinear-box width checks, with all four affine priors free.

Exactly three saved nonzero-wedge fixtures and five fixed radius fractions;
one feasible control afterward. No inverse fit, recovery, or population run.
Hard process budget 120 seconds; each numerical LP proposal is limited to 3 s.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
import json
import time
import hashlib
import threading
import argparse
from pathlib import Path

START = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'experiments/results/algebraic_2026_09_16/affine_exclusion_widths.json'
SOURCE = ROOT / 'experiments/results/algebraic_2026_09_16/affine_exclusion.json'
CASE_IDS = (29640, 367816, 723421)
FRACTIONS = (1e-8, 1e-6, 1e-4, 1e-3, 1e-2)
PARSER = argparse.ArgumentParser(description=__doc__)
PARSER.add_argument('--resume', action='store_true', help='Preserve completed checkpoint rows')
PARSER.add_argument('--spent-seconds', type=float, default=0.,
                    help='Conservative wall time already spent by interrupted invocations')
ARGS = PARSER.parse_args()
RESUMED = None
if ARGS.resume:
    candidates = []
    for path in (OUTPUT, OUTPUT.with_suffix('.tmp')):
        try:
            candidates.append(json.loads(path.read_text(encoding='utf-8')))
        except (FileNotFoundError, json.JSONDecodeError):
            pass
    if not candidates:
        raise RuntimeError('No valid checkpoint to resume')
    RESUMED = max(candidates, key=lambda p: (len(p['checks']), p['elapsed_seconds']))
PREVIOUS_SECONDS = max(ARGS.spent_seconds, 0. if RESUMED is None else RESUMED['elapsed_seconds'])
if not 0. <= PREVIOUS_SECONDS < 120.:
    raise ValueError('Prior wall time must leave some of the 120-second budget')


def _expired():
    print('Affine width check exceeded its 120-second hard budget; completed checkpoints preserved.', flush=True)
    os._exit(124)


WATCHDOG = threading.Timer(120. - PREVIOUS_SECONDS, _expired)
WATCHDOG.daemon = True
WATCHDOG.start()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.codex-deps'))
import numpy as np
import scipy
from risley_lattice.affine_exclusion import LINEAR, NONLINEAR, certify_affine_exclusion
from risley_lattice.fmodel import forward_iv
from risley_lattice.ivx import MarginError
from risley_lattice.model import LO, HI, RG


def _json(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    raise TypeError(type(value).__name__)


def _write(payload):
    payload['elapsed_seconds'] = PREVIOUS_SECONDS + time.monotonic() - START
    payload['completed_width_checks'] = len(payload['checks'])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pending = OUTPUT.with_suffix('.tmp')
    serialized = json.dumps(payload, default=_json, indent=2)
    pending.write_text(serialized, encoding='utf-8')
    # Dropbox can deny replacement of a recently synchronized destination.
    # Keep the complete pending checkpoint, then update the named output in
    # place. Resumption selects the newer valid JSON if a write is interrupted.
    for attempt in range(3):
        try:
            OUTPUT.write_text(serialized, encoding='utf-8')
            break
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(.05)


def _check(center, fraction, pattern, eta, duration):
    radii = fraction * RG
    radii[LINEAR] = 0.
    start = time.monotonic()
    record = dict(fraction_of_nonlinear_prior_width=fraction, center=center,
                  native_radii=radii, eta=eta,
                  nonlinear_box_inside_prior=bool(np.all(center[NONLINEAR]-radii[NONLINEAR] >= LO[NONLINEAR])
                                                 and np.all(center[NONLINEAR]+radii[NONLINEAR] <= HI[NONLINEAR])))
    try:
        result, relaxation = certify_affine_exclusion(
            center, radii, pattern, eta, time_limit=duration, lp_time_limit=3.)
        record.update(status='excluded' if result['excluded'] else 'inconclusive',
                      physical_box_certified=True, result=result, relaxation=relaxation,
                      residual_lower_bound=None if result['support'] is None else result['support']['residual_lower_bound'])
    except MarginError as error:
        record.update(status='physical_refusal', physical_box_certified=False,
                      reason=str(error), margin_name=error.name, certified_lower=error.value,
                      certified_upper=getattr(error, 'certified_upper', None),
                      proved_physical_violation=getattr(error, 'proved_violation', False),
                      residual_lower_bound=None)
    except Exception as error:
        record.update(status='runtime_error', physical_box_certified=False,
                      reason=repr(error), residual_lower_bound=None)
    record['seconds'] = time.monotonic() - start
    return record


def main():
    saved = json.loads(SOURCE.read_text(encoding='utf-8'))
    fixtures = {row['case']:row for row in saved['records'] if row['case'] in CASE_IDS}
    assert set(fixtures) == set(CASE_IDS)
    source_paths = ['experiments/affine_exclusion_width_check.py', 'risley_lattice/affine_exclusion.py',
                    'risley_lattice/fmodel.py', 'risley_lattice/ivx.py', 'risley_lattice/model.py']
    payload = dict(complete=False, hard_budget_seconds=120, lp_time_limit_seconds=3,
                   planned_cases=CASE_IDS, planned_radius_fractions=FRACTIONS,
                   expected_width_checks=15, checks=[], feasible_control=None,
                   input=str(SOURCE), input_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                   source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_paths},
                   python=sys.version, numpy=np.__version__, scipy=scipy.__version__, blas_threads=1,
                   scope='Predeclared regional-exclusion width checks on synthetic midpoint fixtures; all18 unknown; no recovery/global proof',
                   coefficient_assumptions='Existing ivx A-fp/A-libm on its enforced argument domain',
                   linear_checks='Exact Fraction dual and support inequalities',
                   grid='96 binary64 np.arange samples, T=4.8, using the same grid as forward_iv',
                   prior_scope='A box extending beyond nonlinear priors is evaluated conservatively; inference applies to its intersection with the prior',
                   no_recovery_or_population_runs=True)
    if RESUMED is not None:
        assert RESUMED['input_sha256'] == payload['input_sha256']
        assert tuple(RESUMED['planned_cases']) == CASE_IDS
        assert tuple(RESUMED['planned_radius_fractions']) == FRACTIONS
        prior_hashes = RESUMED['source_hashes']
        for path in source_paths[1:]:
            assert prior_hashes[path] == payload['source_hashes'][path]
        payload.update(checks=RESUMED['checks'], feasible_control=RESUMED['feasible_control'])
        payload['resume'] = dict(prior_script_sha256=prior_hashes[source_paths[0]],
                                preserved_width_checks=len(RESUMED['checks']),
                                prior_wall_seconds_charged=PREVIOUS_SECONDS,
                                reason='Windows/Dropbox denied checkpoint replacement; no numerical checks repeated')
    _write(payload)
    targets = {}
    for case in CASE_IDS:
        fixture = fixtures[case]
        truth = np.asarray(fixture['truth'])
        n_points, duration, eta = fixture['n_points'], fixture['T'], fixture['eta']
        fm, fr, _, _, margins = forward_iv(truth, np.zeros(18), n_points=n_points, time_limit=duration)
        pattern = fm.reshape(n_points, 2)
        assert hashlib.sha256(pattern.tobytes()).hexdigest() == fixture['pattern_sha256']
        assert float(np.max(fr)) <= eta
        targets[case] = (truth, pattern, eta, duration)
        shifted = np.asarray(fixture['relaxation']['center']).copy()
        for fraction in FRACTIONS:
            if any(row['case'] == case and row['fraction_of_nonlinear_prior_width'] == fraction
                   for row in payload['checks']):
                continue
            row = _check(shifted, fraction, pattern, eta, duration)
            row.update(case=case, pattern_sha256=fixture['pattern_sha256'],
                       generator_error_bound=float(np.max(fr)),
                       shifted_coordinate=fixture['shifted_coordinate'], n_points=n_points, T=duration)
            payload['checks'].append(row)
            _write(payload)
            print(f'{case} radius={fraction:g}: {row["status"]}; lower={row["residual_lower_bound"]}', flush=True)
    # One predeclared control case. Use the widest planned level whose shifted
    # box passed the physical interval checks. Attempt once; do not search for
    # another level if the truth-centered box refuses.
    levels = [row['fraction_of_nonlinear_prior_width'] for row in payload['checks']
              if row['case'] == CASE_IDS[0] and row['physical_box_certified']]
    if levels and PREVIOUS_SECONDS + time.monotonic()-START < 110. and payload['feasible_control'] is None:
        fraction = max(levels)
        truth, pattern, eta, duration = targets[CASE_IDS[0]]
        control = _check(truth, fraction, pattern, eta, duration)
        control.update(case=CASE_IDS[0], selection_rule='Widest planned physically certified shifted-box level; one truth-center attempt')
        payload['feasible_control'] = control
        assert control['status'] != 'excluded', 'Excluded a known compatible physical truth'
    payload['complete'] = True
    payload['counts'] = {status:sum(row['status']==status for row in payload['checks'])
                         for status in ('excluded', 'inconclusive', 'physical_refusal', 'runtime_error')}
    payload['largest_excluded_fraction_by_case'] = {
        str(case):max((row['fraction_of_nonlinear_prior_width'] for row in payload['checks']
                       if row['case']==case and row['status']=='excluded'), default=None)
        for case in CASE_IDS}
    _write(payload)
    print(json.dumps({key:payload[key] for key in ('counts','largest_excluded_fraction_by_case','elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    try: main()
    finally: WATCHDOG.cancel()

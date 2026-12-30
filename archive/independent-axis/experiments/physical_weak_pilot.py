"""Run only the three frozen physical-dictionary pilot cases, once each.

The development runner and initializer remain unchanged. Each worker sees
only the archived estimate and regenerated observations; scoring is separate.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.codex-deps'))
import numpy as np
from experiments import full18_targeted_recovery as base

SELECTION = base.FOLDER / 'physical_weak_pilot_manifest.json'
SELECTION_HASH = '72237a1c923e41b8fceeb4253edea9864cf505a075b7d784ee0cd2ad23411241'
ALGORITHM_HASH = '81abff74a0a66d7df929642e42c5e3115a5b630cfbcb154dd24df5c621ce67bc'
CASES = (162450, 316177, 428374)


def check_frozen_protocol():
    if base.digest(SELECTION) != SELECTION_HASH:
        raise ValueError('Frozen selection manifest changed')
    if base.digest(ROOT / 'risley_lattice/physical_weak_dictionary.py') != ALGORITHM_HASH:
        raise ValueError('Frozen initializer changed')
    selected = json.loads(SELECTION.read_text(encoding='utf-8'))
    if tuple(selected['selected_case_ids']) != CASES:
        raise ValueError('Pilot membership changed')
    return selected


def run_one(case, selection):
    start = time.monotonic()
    base.CASE = case
    print(json.dumps({'case': case, 'stage': 'prepare-observation-only-input'}), flush=True)
    manifest, truth = base.prepare()
    manifest.update(
        selection=selection['selection_rule'],
        selection_manifest=SELECTION.name,
        selection_manifest_sha256=SELECTION_HASH,
        selection_uses_preexisting_truth_side_physical_classification=True,
        selection_uses_true_parameter_values_or_stored_errors=False,
        pilot_case_ids=list(CASES),
        frozen_algorithm_sha256=ALGORITHM_HASH,
    )
    manifest['source_hashes']['experiments/physical_weak_pilot.py'] = base.digest(__file__)
    base.save(base.FOLDER / f'{case}.manifest.json', manifest)
    prepared = time.monotonic()
    options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
    child = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), '--worker', '--case', str(case)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding='utf-8', **options)
    timed_out = False
    try:
        stdout, stderr = child.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        timed_out = True
        child.kill()
        stdout, stderr = child.communicate()
    worker_wall = time.monotonic() - prepared
    print(stdout, end='')
    print(stderr, end='', file=sys.stderr)
    solver_path = base.FOLDER / f'{case}.solver.json'
    solver = json.loads(solver_path.read_text()) if solver_path.exists() else {}
    x = solver.get('x18')
    errors = None if x is None else np.abs(np.asarray(x) - truth)
    physical = solver.get('physical') or {}
    valid = (physical.get('status') == 'certified_admissible'
             and physical.get('all_samples') is True
             and physical.get('retained_samples') == 1600)
    result = dict(
        case=case, seed0=manifest['seed0'], truth_native=truth.tolist(), x18=x,
        error_vector=None if errors is None else errors.tolist(),
        max_native_error=None if errors is None else float(errors.max()),
        native_tolerance=.001,
        recovered=bool(errors is not None and errors.max() < .001 and valid),
        physical=physical, mse=solver.get('mse'), seconds=worker_wall,
        preparation_seconds=prepared-start, total_seconds=time.monotonic()-start,
        worker_timed_out=timed_out, worker_exit_code=child.returncode,
        worker_stderr=stderr,
        inputs_npz=manifest['input_npz'], input_npz_sha256=manifest['input_npz_sha256'],
        solver_file=solver_path.name,
        solver_sha256=base.digest(solver_path) if solver_path.exists() else None,
        manifest_file=f'{case}.manifest.json',
        manifest_sha256=base.digest(base.FOLDER / f'{case}.manifest.json'),
        truth_file=manifest['truth_file'], truth_sha256=manifest['truth_sha256'],
        selection_manifest=SELECTION.name, selection_manifest_sha256=SELECTION_HASH,
        pilot_supervisor_sha256=base.digest(__file__),
        scope='Frozen three-case weak-prism pilot on regenerated archived observations; all18 unknown, no population or global uniqueness claim',
    )
    base.save(base.FOLDER / f'{case}.result.json', result)
    print(json.dumps({k: result[k] for k in
          ('case', 'recovered', 'max_native_error', 'mse', 'seconds',
           'preparation_seconds', 'worker_timed_out')}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--case', type=int, choices=CASES)
    args = parser.parse_args()
    if args.worker:
        if args.case is None:
            parser.error('--worker requires --case')
        # No truth or selection record is opened by this numerical worker.
        base.CASE = args.case
        base.worker()
        return
    if args.case is not None:
        parser.error('The supervisor runs the frozen three-case protocol only')
    selection = check_frozen_protocol()
    for case in CASES:
        if (base.FOLDER / f'{case}.manifest.json').exists():
            raise FileExistsError(f'Case {case} already prepared; refusing an implicit rerun')
    results = [run_one(case, selection) for case in CASES]
    base.save(base.FOLDER / 'physical_weak_pilot.results.json', dict(
        case_ids=list(CASES), recovered_count=sum(r['recovered'] for r in results),
        results=[{k: r[k] for k in ('case', 'recovered', 'max_native_error', 'mse',
                                  'seconds', 'total_seconds', 'worker_timed_out')}
                 for r in results],
        selection_manifest_sha256=SELECTION_HASH,
        pilot_supervisor_sha256=base.digest(__file__),
        original_development_case_included=False,
        all_failed_trials_retained=True,
    ))


if __name__ == '__main__':
    main()

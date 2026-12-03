"""One adaptive, bounded order repair; preserve the frozen pilot failure.

All five nonidentity permutations of the four prism-coordinate blocks are
proposed in lexical order. Each is completed with all18 unknowns. Selection
uses only full canonical residual and full-record physical admissibility.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / '.codex-deps'))
import numpy as np
from experiments import full18_targeted_recovery as base

CASE = 162450
STEM = '162450.order-repair'
FOLDER = base.FOLDER
PERMUTATIONS = [p for p in itertools.permutations(range(3)) if p != (0, 1, 2)]


def worker():
    from risley_lattice.model import LO, HI, vec2pat
    from risley_lattice.precision import polish_extended
    from risley_lattice.fmodel import forward_point
    from risley_lattice.ivx import MarginError
    inputs = np.load(FOLDER / f'{STEM}.inputs.npz', allow_pickle=False)
    if set(inputs.files) != {'x0', 'observations'}:
        raise ValueError('Observation-only worker contract')
    x0, y = inputs['x0'], inputs['observations']
    start = time.monotonic()
    stages = []; best = None; score = None; physical = None
    source_paths = ['experiments/physical_weak_order_repair.py', 'risley_lattice/model.py',
                    'reverse_problem_v2/core.py', 'risley_lattice/separable.py',
                    'risley_lattice/precision.py', 'risley_lattice/solve.py',
                    'risley_lattice/fmodel.py']
    hashes = {p: base.digest(ROOT / p) for p in source_paths}

    def checkpoint(complete=False):
        base.save(FOLDER / f'{STEM}.solver.json', dict(
            case=CASE, seed0=424242, x18=None if best is None else best.tolist(),
            mse=score, physical=physical, stages=stages,
            seconds=time.monotonic()-start, complete=complete,
            source_hashes=hashes, all18_released=True, truth_read_by_worker=False,
            numerical_accuracy_certified=False))

    def consider(x, label, info=None):
        nonlocal best, score, physical
        row = dict(stage=label, info=info, seconds=time.monotonic()-start)
        if x is None or not np.isfinite(x).all() or np.any(x < LO) or np.any(x > HI):
            row['reason'] = 'Invalid candidate'
        else:
            mse = float(np.mean((vec2pat(x, 1600, 80.)-y)**2))
            row['unmasked_canonical_mse'] = mse
            try:
                _, _, margins = forward_point(x, 1600, 80.)
                valid = dict(status='certified_admissible', n_points=1600,
                             retained_samples=1600, all_samples=True, margins=margins)
                row['physical'] = valid
                if score is None or mse < score:
                    best, score, physical = np.asarray(x).copy(), mse, valid
            except MarginError as exc:
                row['physical'] = dict(status='refused', reason=str(exc))
        stages.append(row); checkpoint()
        print(json.dumps(row), flush=True)

    consider(x0, 'frozen-pilot-estimate')
    for permutation in PERMUTATIONS:
        if time.monotonic()-start > 50:
            stages.append(dict(stage='budget', reason='50-second between-stage cap'))
            break
        candidate = x0.copy()
        for begin in (0, 3, 6, 9):
            candidate[begin:begin+3] = x0[begin:begin+3][list(permutation)]
        try:
            fitted, _, info = polish_extended(candidate, y, max_nfev=600, prefix_points=200)
            consider(fitted, f'order-{permutation}/all18', info)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            stages.append(dict(stage=f'order-{permutation}/all18', reason=repr(exc)))
            checkpoint()
    checkpoint(True)


def main():
    manifest_path = FOLDER / f'{STEM}.manifest.json'
    if manifest_path.exists():
        raise FileExistsError('Adaptive follow-up already prepared; no implicit rerun')
    start = time.monotonic()
    previous_path = FOLDER / f'{CASE}.solver.json'
    previous = json.loads(previous_path.read_text())
    with np.load(FOLDER / f'{CASE}.inputs.npz', allow_pickle=False) as original:
        observations = original['observations'].copy()
    x0 = np.asarray(previous['x18'], dtype=np.float64)
    input_path = FOLDER / f'{STEM}.inputs.npz'
    np.savez(input_path, x0=x0, observations=observations)
    truth_path = FOLDER / f'{CASE}.truth.json'
    base.save(manifest_path, dict(
        case=CASE, seed0=424242, adaptive_followup=True,
        original_frozen_failure=f'{CASE}.result.json',
        previous_solver_file=previous_path.name, previous_solver_sha256=base.digest(previous_path),
        input_npz=input_path.name, input_npz_sha256=base.digest(input_path),
        arrays={name: dict(sha256=base.hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
                           shape=list(a.shape), dtype=str(a.dtype))
                for name, a in [('x0', x0), ('observations', observations)]},
        truth_file=truth_path.name, truth_sha256=base.digest(truth_path),
        source_hashes={'experiments/physical_weak_order_repair.py': base.digest(__file__)},
        permutations=PERMUTATIONS, n_points=1600, time_limit=80., native_tolerance=.001,
        max_nfev_per_permutation=600, prefix_points=200,
        worker_hard_wall_seconds=60, worker_computation_budget_seconds=50,
        selection='Five nonidentity prism-block permutations of the saved observation-selected estimate, lexical order; all18 completion; minimum physically valid full canonical MSE',
        development_diagnosis_used_truth=True,
        truth_enters_worker=False,
        observation_provenance='Exact input-array reuse from frozen pilot; current-model regenerated synthetic observations, original cloud arrays unavailable'))
    options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker'],
                             cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, encoding='utf-8', **options)
    timed_out = False
    try:
        stdout, stderr = child.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        timed_out = True; child.kill(); stdout, stderr = child.communicate()
    print(stdout, end=''); print(stderr, end='', file=sys.stderr)
    solver_path = FOLDER / f'{STEM}.solver.json'
    solver = json.loads(solver_path.read_text()) if solver_path.exists() else {}
    truth = np.asarray(json.loads(truth_path.read_text())['truth_native'])
    x = solver.get('x18')
    error = None if x is None else np.abs(np.asarray(x)-truth)
    physical = solver.get('physical') or {}
    valid = (physical.get('status') == 'certified_admissible'
             and physical.get('all_samples') is True and physical.get('retained_samples') == 1600)
    result = dict(case=CASE, seed0=424242, adaptive_followup=True,
        truth_native=truth.tolist(), x18=x, error_vector=None if error is None else error.tolist(),
        max_native_error=None if error is None else float(error.max()), native_tolerance=.001,
        recovered=bool(error is not None and error.max() < .001 and valid),
        physical=physical, mse=solver.get('mse'), seconds=time.monotonic()-start,
        worker_timed_out=timed_out, worker_exit_code=child.returncode, worker_stderr=stderr,
        inputs_npz=input_path.name, input_npz_sha256=base.digest(input_path),
        solver_file=solver_path.name, solver_sha256=base.digest(solver_path) if solver_path.exists() else None,
        manifest_file=manifest_path.name, manifest_sha256=base.digest(manifest_path),
        truth_file=truth_path.name, truth_sha256=base.digest(truth_path),
        scope='Adaptive numerical all18 repair of one preserved frozen-pilot failure; no blind pilot success or global uniqueness claim')
    base.save(FOLDER / f'{STEM}.result.json', result)
    print(json.dumps({k: result[k] for k in ('case', 'recovered', 'max_native_error',
                                           'mse', 'seconds', 'worker_timed_out')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--worker', action='store_true')
    if parser.parse_args().worker: worker()
    else: main()

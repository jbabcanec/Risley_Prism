"""Bounded development run of the new solver; never runs on import.

This is an optical numerical experiment. It must be explicitly launched;
it is not a symbolic control or permission to restart archived campaigns.
Truth is used only to generate the scan and report error after selection.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Fixed before execution. These are development cases, not a success-rate sample.
CASES = {
    'moderate': [1.7, -.93, .37, 5., -4., 3., 4., -6., 9.,
                 1.47, 1.63, 1.72, 112., 7., 3., -2., .4, -.6],
    'seven': [2.1, -1.17, .53, 7., -6., 5., -8., 11., 3.,
              1.52, 1.68, 1.41, 137., 9., -4., 6., -.8, 1.2],
    'collision': [1.2, 1.2, -.71, 6., -5., 4., 9., -7., 2.,
                  1.44, 1.71, 1.59, 91., 5., 2., -3., .7, -.3],
}


def _plain(value):
    import numpy as np
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _run(case, seconds, starts, method, events):
    began = time.monotonic()
    try:
        import numpy as np
        from risley_lattice.model import vec2pat, T_PTS, T_OBS, RG
        from risley_lattice.ray_state_inverse import solve_ray_states, RayStateOptions
        if method == 'constrained':
            from risley_lattice.ray_state_constrained import solve_ray_states_constrained
            solver = solve_ray_states_constrained
        else:
            solver = solve_ray_states
        truth = np.asarray(CASES[case], dtype=float)
        observed = vec2pat(truth)
        times = np.arange(0., T_OBS, T_OBS / T_PTS)[:T_PTS]
        def progress(item):
            events.put(dict(kind='progress', elapsed=time.monotonic()-began,
                            **_plain(item)))
        # The inverse receives no truth values or truth-derived initialization.
        result = solver(observed, times,
            options=RayStateOptions(starts=starts, max_seconds=seconds,
                                    outer_iterations=8, max_nfev_per_outer=100),
            progress=progress)
        candidates = list(result['candidates'])
        if result['best_unresolved'] is not None:
            candidates.append(result['best_unresolved'])
        comparisons = []
        for item in candidates:
            vector = item['parameters']
            predicted = vec2pat(vector)
            rms = np.sqrt(np.mean((predicted-observed)**2, axis=0))
            comparisons.append((float(np.sum(rms*rms)), item, rms))
        # Candidate selection uses only scan discrepancy, never truth error.
        best = min(comparisons, key=lambda item: item[0]) if comparisons else None
        summary = dict(kind='finished', case=case, method=method, status=result['status'],
            elapsed=time.monotonic()-began, stop_reason=result['stop_reason'],
            attempts=len(result['attempts']), candidates=len(result['candidates']),
            truth_used_for_initialization=False, archive_campaign=False)
        if best is not None:
            _, item, rms = best
            vector = item['parameters']
            summary.update(parameters=vector, canonical_axis_rms=rms,
                lifted_axis_rms=item['lifted_axis_rms'],
                rotor_max_abs=item['rotor_max_abs'],
                normal_closure_max_abs=item['normal_closure_max_abs'],
                strict_branch=item['strict_branch'],
                max_native_parameter_error=np.max(np.abs(vector-truth)),
                max_range_normalized_parameter_error=np.max(np.abs(vector-truth)/RG))
        events.put(_plain(summary))
    except Exception as error:
        events.put(dict(kind='failed', case=case, error=type(error).__name__+': '+str(error),
                        elapsed=time.monotonic()-began))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=tuple(CASES), required=True)
    parser.add_argument('--seconds', type=float, default=45.)
    parser.add_argument('--starts', type=int, default=2)
    parser.add_argument('--method', choices=('al', 'constrained'), default='al')
    args = parser.parse_args()
    if not 0 < args.seconds <= 300 or not 1 <= args.starts <= 12:
        parser.error('Require 0 < seconds <= 300 and 1 <= starts <= 12')
    context = mp.get_context('spawn')
    events = context.Queue()
    worker = context.Process(target=_run, args=(args.case,args.seconds,args.starts,args.method,events))
    began = time.monotonic()
    worker.start()
    final = False
    try:
        while time.monotonic()-began < args.seconds+15:
            try:
                event = events.get(timeout=.5)
                print(json.dumps(event, allow_nan=False), flush=True)
                if event['kind'] in ('finished','failed'):
                    final = True
                    break
            except queue.Empty:
                if not worker.is_alive():
                    break
    finally:
        if worker.is_alive() and not final:
            worker.terminate()
        worker.join(timeout=2)
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=2)
    if not final:
        print(json.dumps(dict(kind='stopped',case=args.case,reason='hard_limit_or_worker_exit',
                              elapsed=time.monotonic()-began,exit_code=worker.exitcode)),flush=True)


if __name__ == '__main__':
    main()

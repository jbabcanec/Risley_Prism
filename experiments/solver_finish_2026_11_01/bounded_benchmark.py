"""Predeclared fixed-sample validation with a per-record wall-time limit.

Run with the pinned Python 3.12 runtime and --local-deps. A subprocess limit
includes startup and assessment. Timeout is unresolved, never impossible.
"""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'.codex-deps')]
import concurrent.futures
import hashlib
import json
import subprocess
import time
import numpy as np
import scipy
from risley_lattice import battery_cases
from risley_lattice.fmodel import forward_point
from risley_lattice.ivx import MarginError

SEED, COUNT, SECONDS, WORKERS = 20261102, 12, 60, 2
HERE = Path(__file__).resolve().parent
OUT = HERE / 'validation_bounded'


def run(i):
    output = OUT / f'case_{i+1}.jsonl'
    command = [sys.executable, str(HERE/'benchmark.py'), '--local-deps',
               '--seed', str(SEED), '--count', str(COUNT), '--cases', str(i+1),
               '--no-certify', '--output', str(output)]
    start = time.perf_counter()
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=SECONDS)
        if process.returncode:
            row = dict(case=i+1, seed=SEED, recovered=False, status='execution_error',
                       error=process.stderr[-1500:])
        else:
            row = json.loads(output.read_text().splitlines()[-1])
            row['status'] = 'completed'
    except subprocess.TimeoutExpired:
        row = dict(case=i+1, seed=SEED, recovered=False, status='timeout')
    row['wall_seconds_including_startup'] = time.perf_counter()-start
    truth = battery_cases(n=COUNT, seed=SEED)[i]
    try:
        _, _, margins = forward_point(truth)
        row['scoring_truth_branch'] = dict(status='certified', margins=margins)
    except MarginError as exc:
        row['scoring_truth_branch'] = dict(
            status='proved_invalid' if getattr(exc, 'proved_violation', False) else 'inconclusive',
            reason=str(exc))
    return row


def main():
    OUT.mkdir(exist_ok=True)
    output = OUT/'results.jsonl'
    metadata = dict(seed=SEED, count=COUNT, seconds_per_record=SECONDS, workers=WORKERS,
        selection='first 12 battery_cases(seed=20261102); frozen before execution',
        tuning='no policy changes based on this cohort',
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ('risley_lattice/solve.py', 'risley_lattice/recover.py',
             'risley_lattice/certify_det2.py', 'risley_lattice/spectral.py')})
    (OUT/'metadata.json').write_text(json.dumps(metadata, indent=2))
    with output.open('x') as stream, concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(run, i) for i in range(COUNT)]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            stream.write(json.dumps(row)+'\n'); stream.flush()
            print(row['case'], row['status'], row['recovered'],
                  row.get('max_native_error'), row['scoring_truth_branch']['status'], flush=True)


if __name__ == '__main__':
    main()

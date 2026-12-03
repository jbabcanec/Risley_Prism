"""Frozen end-to-end policy; truths generate records and score output only.

Run from the repository root. Each result is flushed to an append-only log.
The standard battery is development evidence, never a held-out success rate.
"""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
if '--local-deps' in sys.argv:
    sys.path.insert(0, str(ROOT / '.codex-deps'))
import argparse
import hashlib
import json
import time
import numpy as np
import scipy
from risley_lattice import battery_cases, vec2pat, recover18


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--cases', default='')
    parser.add_argument('--no-certify', action='store_true')
    parser.add_argument('--no-raw', action='store_true')
    parser.add_argument('--no-polish', action='store_true')
    parser.add_argument('--local-deps', action='store_true',
                        help='Use the existing Python 3.12 .codex-deps SciPy build')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = battery_cases(n=args.count, seed=args.seed)
    selected = ([int(i)-1 for i in args.cases.split(',')] if args.cases
                else list(range(args.count)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    files = ['risley_lattice/solve.py', 'risley_lattice/recover.py',
             'risley_lattice/certify_det2.py', 'risley_lattice/spectral.py']
    metadata = dict(seed=args.seed, cases=[i+1 for i in selected],
        numpy=np.__version__, scipy=scipy.__version__, eta=1e-8, tolerance=1e-3,
        raw_lines=not args.no_raw, polish=not args.no_polish,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    args.output.with_suffix('.meta.json').write_text(json.dumps(metadata, indent=2))
    with args.output.open('x', encoding='utf-8') as output:
        for i in selected:
            truth = cases[i]
            record = vec2pat(truth)
            start = time.perf_counter()
            result = recover18(record, eta=1e-8, raw_lines=not args.no_raw,
                               polish=not args.no_polish, certify=not args.no_certify)
            seconds = time.perf_counter()-start
            fitted = result.get('parameters')
            error = None if fitted is None else float(np.max(abs(np.asarray(fitted)-truth)))
            row = dict(case=i+1, seed=args.seed, seconds=seconds,
                       max_native_error=error, recovered=error is not None and error<1e-3,
                       result=result)
            if result['local_certificate'].get('status') == 'certified':
                local = result['local_certificate']
                row['truth_in_local_box'] = bool(np.all(truth >= local['box_lower'])
                                                and np.all(truth <= local['box_upper']))
                row['bounds_cover_error'] = bool(np.all(abs(np.asarray(fitted)-truth)
                                                    <= local['native_error_bounds']))
            output.write(json.dumps(row)+'\n')
            output.flush()
            print(i+1, 'OK' if row['recovered'] else 'UNRESOLVED',
                  'err', error, 'seconds', round(seconds, 3), result.get('route'),
                  'physical', result['physical_branch']['status'], flush=True)


if __name__ == '__main__':
    main()

"""Bounded local dReal runner; only UNSAT can discharge an exclusion query.

Run under the existing Ubuntu WSL. No global installation is required.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import resource
import subprocess
import time

HERE = Path(__file__).resolve().parent
runtime = json.loads((HERE/'runtime/dependency_manifest.json').read_text())
binary = HERE/'runtime/unpacked/opt/dreal/4.21.06.2/bin/dreal'

def run(query, *, seconds=30, memory_mb=2048, precision='1e-12', extra=()):
    query = Path(query).resolve()
    env = dict(os.environ, LD_LIBRARY_PATH=runtime['ld_library_path'],
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    command = [str(binary), '--precision', precision, *extra, str(query)]
    def limit():
        cap = int(memory_mb)*1024*1024
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    start = time.monotonic()
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True,
                              timeout=seconds, preexec_fn=limit)
        stdout, stderr, code = done.stdout, done.stderr, done.returncode
        lines = stdout.splitlines()
        if code == 0 and 'unsat' in lines:
            status = 'UNSAT'
        elif code == 0 and any(line.startswith('delta-sat') for line in lines):
            status = 'DELTA_SAT_UNRESOLVED'
        else:
            status = 'ERROR_UNRESOLVED'
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or b''
        stderr = exc.stderr or b''
        if isinstance(stdout, bytes): stdout = stdout.decode(errors='replace')
        if isinstance(stderr, bytes): stderr = stderr.decode(errors='replace')
        code, status = None, 'TIMEOUT_UNRESOLVED'
    return dict(status=status, elapsed_seconds=time.monotonic()-start,
                wall_limit_seconds=seconds, memory_mb=memory_mb, precision=precision,
                query=str(query), query_sha256=hashlib.sha256(query.read_bytes()).hexdigest(),
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                command=command, returncode=code, stdout=stdout, stderr=stderr,
                trust_scope='Trusted dReal/IBEX arithmetic; not an independently replayed proof')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('query')
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--memory-mb', type=int, default=2048)
    parser.add_argument('--precision', default='1e-12')
    parser.add_argument('--output', required=True)
    parser.add_argument('--polytope', action='store_true')
    parser.add_argument('--worklist-fixpoint', action='store_true')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--verbose', choices=['error','info','debug'], default='error')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists(): raise FileExistsError(output)
    extra = ['--jobs', str(args.jobs), '--verbose', args.verbose]
    if args.polytope: extra.append('--polytope')
    if args.worklist_fixpoint: extra.append('--worklist-fixpoint')
    result = run(args.query, seconds=args.seconds, memory_mb=args.memory_mb,
                 precision=args.precision, extra=extra)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('command','stdout')}, indent=2), flush=True)
    print(result['stdout'][:2000], flush=True)

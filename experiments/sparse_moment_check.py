"""One two-sample SDP diagnostic; no recovery campaign or certified bound.

The parent process kills the complete worker after 60 seconds, including
imports, graph construction, CVXPY canonicalization and SCS. SCS additionally
has a 15-second solve limit. Fixed observations come from a floating witness;
their compatibility with the exact physical model is not asserted.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
import json
import time
import subprocess
import hashlib
from pathlib import Path
from fractions import Fraction

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'experiments/results/algebraic_2026_09_16/sparse_moment_check.json'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'.codex-deps'))


def write(record):
    def convert(value):
        if hasattr(value, 'tolist'):
            return value.tolist()
        raise TypeError(type(value).__name__)
    temporary = OUTPUT.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, indent=2, default=convert), encoding='utf-8')
    # Dropbox can briefly lock the destination after the worker writes it.
    for attempt in range(10):
        try:
            temporary.replace(OUTPUT)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05)


def worker():
    started = time.monotonic()
    import numpy as np
    import cvxpy
    import scs
    from risley_lattice.projective_graph import build_projective_graph
    from risley_lattice.sparse_moment import SparseMomentRelaxation

    source = ROOT/'experiments/results/algebraic_2026_09_16/graph_check.json'
    saved = json.loads(source.read_text(encoding='utf-8'))
    fixture = next(item for item in saved['comparisons'] if item['case'] == 'fixed_regular')
    graph = build_projective_graph(2)
    witness = graph.witness_from_theta(fixture['theta_native'])
    observations = graph.output(witness)
    eta = Fraction(1, 1000000)
    data = graph.observation_constraints(observations, eta)
    bounds = graph.tightened_bounds(observations, eta)
    bags = [tuple(range(18))]
    bags += [row.polynomial.support for row in graph.equalities+graph.inequalities+data]
    relaxation = SparseMomentRelaxation(graph, bounds, data, bags=bags, objective=0,
                                        build_time_limit_secs=25,
                                        affine_ideal_closure=True,
                                        affine_inequality_rlt=True)
    result = relaxation.solve(time_limit_secs=15, max_iters=10000, eps=1e-5)
    files = [source, Path(__file__), ROOT/'risley_lattice/sparse_moment.py',
             ROOT/'risley_lattice/projective_graph.py']
    record = dict(completed=True, certified=False, accuracy_certified=False,
                  physical_existence_certified=False, physical_parameters_fixed_in_SDP=0,
                  physical_unknowns=18, n_samples=2, eta=str(eta),
                  fixture_case='fixed_regular', theta_native_used_only_for_fixture=fixture['theta_native'],
                  observation_source='floating projective graph witness; exact compatibility unproved',
                  observations=observations.tolist(),
                  observation_fractions=[[str(Fraction(float(y))) for y in row] for row in observations],
                  objective='minimize transformed physical h1, index 0',
                  bag_selection='all constraint supports plus one bag containing all 18 physical coordinates',
                  running_intersection_claimed=False,
                  graph_statistics=graph.statistics(),
                  fixture_diagnostic=graph.evaluate(witness),
                  solver_result=result,
                  numerical_seconds=time.monotonic()-started,
                  external_budget_seconds=60, scs_budget_seconds=15,
                  blas_threads=1, python=sys.version, numpy=np.__version__,
                  cvxpy=cvxpy.__version__, scs=scs.__version__,
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in files},
                  interpretation='Numerical outer-SDP diagnostic only; no exact dual verification or recovery')
    write(record)
    print(json.dumps(dict(completed=True, status=result['status'], objective=result['objective'],
                          certified=False, numerical_seconds=record['numerical_seconds'],
                          statistics=result['statistics'])), flush=True)


def main():
    started = time.monotonic()
    try:
        run = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker'],
                             cwd=ROOT, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as error:
        write(dict(completed=False, timed_out=True, external_budget_seconds=60,
                   elapsed_seconds=time.monotonic()-started, certified=False,
                   stdout=str(error.stdout or ''), stderr=str(error.stderr or '')))
        print('Two-sample SDP worker stopped at its 60-second external budget.', flush=True)
        return 124
    if run.returncode:
        write(dict(completed=False, timed_out=False, external_budget_seconds=60,
                   elapsed_seconds=time.monotonic()-started, certified=False,
                   returncode=run.returncode, stdout=run.stdout, stderr=run.stderr))
    else:
        record = json.loads(OUTPUT.read_text(encoding='utf-8'))
        record['external_elapsed_seconds'] = time.monotonic()-started
        record['stderr'] = run.stderr
        write(record)
    if run.stdout:
        print(run.stdout, end='')
    if run.stderr:
        print(run.stderr, file=sys.stderr, end='')
    return run.returncode


if __name__ == '__main__':
    if '--worker' in sys.argv:
        worker()
    else:
        raise SystemExit(main())

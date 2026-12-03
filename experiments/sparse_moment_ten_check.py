"""One ten-sample SDP diagnostic, all 18 physical coordinates unknown.

External worker budget: 75 seconds, including imports and canonicalization.
SCS budget: 25 seconds / 10000 iterations. The two-sample records are untouched.
Observations and all rank/residual diagnostics are numerical, not certificates.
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
OUTPUT = ROOT/'experiments/results/algebraic_2026_09_16/sparse_moment_ten_check.json'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'.codex-deps'))


def write(record):
    def convert(value):
        if hasattr(value, 'tolist'):
            return value.tolist()
        raise TypeError(type(value).__name__)
    temporary = OUTPUT.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, indent=2, default=convert), encoding='utf-8')
    for attempt in range(10):
        try:
            temporary.replace(OUTPUT)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05)


def moment_diagnostic(relaxation, result, graph, data):
    import numpy as np
    moments = result['primal_moments']
    if moments is None:
        return dict(available=False, certified=False)
    moments = np.asarray(moments)
    ranks, ratios, worst_psd, largest = [], [], float('inf'), None
    relative_tolerance = 1e-6
    for bag in relaxation.bags:
        basis = [()]+[(i,) for i in bag]
        matrix = np.array([[moments[relaxation.moment_index[tuple(sorted(a+b))]]
                            for b in basis] for a in basis])
        eigenvalues = np.linalg.eigvalsh(matrix)
        tolerance = relative_tolerance*max(1., abs(float(eigenvalues[-1])))
        rank = int(np.count_nonzero(eigenvalues > tolerance))
        ratio = float(max(0., eigenvalues[-2])/max(1e-30, eigenvalues[-1]))
        ranks.append(rank)
        ratios.append(ratio)
        worst_psd = min(worst_psd, float(eigenvalues[0]))
        if largest is None or len(bag)+1 > largest['dimension']:
            largest = dict(dimension=len(bag)+1, variables=[graph.variable_names[i] for i in bag],
                           eigenvalues_descending=eigenvalues[::-1].tolist(), numerical_rank=rank,
                           second_to_first_eigenvalue_ratio=ratio,
                           minimum_eigenvalue=float(eigenvalues[0]))
    means = np.asarray(result['graph_coordinate_means'])
    variances = [moments[relaxation.moment_index[(i, i)]]-moments[i+1]**2
                 for i in range(len(means))]
    observation_violation = max([0.]+[-c.polynomial.evaluate(means) for c in data])
    return dict(available=True, certified=False, rank_tolerance_relative=relative_tolerance,
                rank_tolerance_formula='1e-6 * max(1, abs(largest eigenvalue))',
                largest_block=largest, maximum_numerical_rank=max(ranks),
                blocks_numerical_rank_above_one=sum(r > 1 for r in ranks),
                total_blocks=len(ranks), minimum_eigenvalue_across_blocks=worst_psd,
                maximum_second_to_first_eigenvalue_ratio=max(ratios),
                median_second_to_first_eigenvalue_ratio=float(np.median(ratios)),
                maximum_normalized_variance=float(max(variances)),
                physical_normalized_variances=[float(v) for v in variances[:18]],
                graph_equations_at_moment_means=graph.evaluate(means),
                observation_polynomial_violation_at_means=float(observation_violation),
                interpretation='Numerical diagnostics only; rank-one extraction and physical feasibility unproved')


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
    graph = build_projective_graph(10)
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
    result = relaxation.solve(time_limit_secs=25, max_iters=10000, eps=1e-5)
    diagnostic = moment_diagnostic(relaxation, result, graph, data)
    files = [source, Path(__file__), ROOT/'risley_lattice/sparse_moment.py',
             ROOT/'risley_lattice/projective_graph.py']
    record = dict(completed=True, certified=False, accuracy_certified=False,
                  physical_existence_certified=False, physical_parameters_fixed_in_SDP=0,
                  physical_unknowns=18, n_samples=10, eta=str(eta),
                  fixture_case='fixed_regular', theta_native_used_only_for_fixture=fixture['theta_native'],
                  observation_source='floating projective graph witness; exact compatibility unproved',
                  observations=observations.tolist(),
                  observation_fractions=[[str(Fraction(float(y))) for y in row] for row in observations],
                  objective='minimize transformed physical h1, index 0',
                  bag_selection='all constraint supports plus one bag containing all 18 physical coordinates',
                  running_intersection_claimed=False,
                  graph_statistics=graph.statistics(),
                  fixture_diagnostic=graph.evaluate(witness),
                  solver_result=result, moment_diagnostic=diagnostic,
                  numerical_seconds=time.monotonic()-started,
                  external_budget_seconds=75, scs_budget_seconds=25,
                  blas_threads=1, python=sys.version, numpy=np.__version__,
                  cvxpy=cvxpy.__version__, scs=scs.__version__,
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in files},
                  interpretation='Numerical outer-SDP diagnostic only; no exact dual verification or recovery')
    write(record)
    print(json.dumps(dict(completed=True, status=result['status'], objective=result['objective'],
                          certified=False, numerical_seconds=record['numerical_seconds'],
                          statistics=result['statistics'],
                          moment_diagnostic=diagnostic)), flush=True)


def main():
    started = time.monotonic()
    try:
        run = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker'],
                             cwd=ROOT, capture_output=True, text=True, timeout=75)
    except subprocess.TimeoutExpired as error:
        write(dict(completed=False, timed_out=True, external_budget_seconds=75,
                   elapsed_seconds=time.monotonic()-started, certified=False,
                   stdout=str(error.stdout or ''), stderr=str(error.stderr or '')))
        print('Ten-sample SDP worker stopped at its 75-second external budget.', flush=True)
        return 124
    if run.returncode:
        write(dict(completed=False, timed_out=False, external_budget_seconds=75,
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

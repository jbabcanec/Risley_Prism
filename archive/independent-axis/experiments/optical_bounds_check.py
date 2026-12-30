"""Exact bound artifact plus one four-sample numerical containment check.

The worker has a five-second external cap. No inverse optimization is run.
The saved fixture witness permits subsequent audits without optical reruns.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
import json
import time
import hashlib
import subprocess
from pathlib import Path
from fractions import Fraction as F

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'experiments/results/algebraic_2026_09_16/optical_bounds_check.json'
PROCESS = OUTPUT.with_name('optical_bounds_check_process.json')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'.codex-deps'))


def save(path, record):
    def convert(value):
        if isinstance(value, F):
            return str(value)
        if hasattr(value, 'tolist'):
            return value.tolist()
        raise TypeError(type(value).__name__)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, indent=2, default=convert), encoding='utf-8')
    for attempt in range(10):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05)


def worker():
    started = time.monotonic()
    from risley_lattice.optical_bounds import derive_optical_bounds, tighten_optical_bounds, projective_scale_lower
    from risley_lattice.projective_graph import build_projective_graph
    proof = derive_optical_bounds()
    assert F(50, 181) == 1/(2*F(181, 100))
    assert 1-F(10, 13)**2 >= F(8, 13)**2
    assert 1-F(1, 3)*F(5, 4) == F(7, 12)
    assert F(8, 13)-F(1, 3)*F(10, 13) == F(14, 39)
    assert F(14, 39)/F(17, 16) == F(224, 663)
    source = ROOT/'experiments/results/algebraic_2026_09_16/graph_check.json'
    saved = json.loads(source.read_text(encoding='utf-8'))
    fixture = next(item for item in saved['comparisons'] if item['case'] == 'fixed_regular')
    graph = build_projective_graph(4)
    witness = graph.witness_from_theta(fixture['theta_native'])
    observations = graph.output(witness)
    data_bounds = graph.tightened_bounds(observations, F(1, 1000000))
    combined = tighten_optical_bounds(graph, data_bounds)
    independent = tighten_optical_bounds(graph)
    assert all(isinstance(v, F) for pair in combined.values() for v in pair)
    assert all(data_bounds[i][0] <= lo <= hi <= data_bounds[i][1]
               for i, (lo, hi) in combined.items())
    violations = [max(float(lo)-float(witness[i]), float(witness[i])-float(hi), 0.)
                  for i, (lo, hi) in combined.items()]
    assert max(violations) <= 1e-12
    scales = {name: independent[i][0] for i, name in enumerate(graph.variable_names)
              if name.startswith(('ray_', 'entry_')) and ('_s_' in name or name.endswith('_s'))}
    assert scales and min(scales.values()) > 0
    stage_scales = [dict(prism=row['prism'],
                        after_entry=projective_scale_lower(row['exit_position_abs_upper'], row['exit_height_abs_upper']),
                        after_exit=projective_scale_lower(row['next_flat_position_abs_upper'], row['next_flat_height_upper']))
                    for row in proof['prisms']]
    files = [Path(__file__), source, ROOT/'risley_lattice/optical_bounds.py',
             ROOT/'risley_lattice/projective_graph.py']
    record = dict(completed=True, n_samples=4, inverse_optimizer_runs=0,
                  exact_fraction_recurrences=proof, exact_projective_scale_bounds=stage_scales,
                  numerical_stage_summary=[dict(prism=row['prism'],
                      air_Z_lower=float(row['air_output_Z_lower']),
                      next_flat_position_abs_upper=float(row['next_flat_position_abs_upper']))
                      for row in proof['prisms']],
                  rational_identity_checks_passed=True,
                  mathematical_scope='Prior-derived exact graph consequences; proof documented separately',
                  original_physical_unknown_count=18, physical_parameters_fixed_in_bounds=0,
                  fixture_case='fixed_regular', fixture_theta_used_only_for_diagnostic=fixture['theta_native'],
                  fixture_witness=witness.tolist(), variable_names=graph.variable_names,
                  tightened_bounds_without_data={graph.variable_names[i]: pair for i, pair in independent.items()},
                  tightened_bounds_with_data={graph.variable_names[i]: pair for i, pair in combined.items()},
                  entries_tightened_without_data=sum(pair != graph.rational_bounds[i] for i, pair in independent.items()),
                  entries_tightened_beyond_data=sum(pair != data_bounds[i] for i, pair in combined.items()),
                  fixture_maximum_numeric_bound_violation=max(violations),
                  fixture_containment_certified=False, fixture_diagnostic=graph.evaluate(witness),
                  numerical_seconds=time.monotonic()-started, external_budget_seconds=5,
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in files})
    save(OUTPUT, record)
    print(json.dumps({key: record[key] for key in ('completed', 'n_samples', 'inverse_optimizer_runs',
        'entries_tightened_without_data', 'entries_tightened_beyond_data',
        'fixture_maximum_numeric_bound_violation', 'numerical_seconds', 'numerical_stage_summary')}), flush=True)


def main():
    started = time.monotonic()
    try:
        run = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker'],
                             cwd=ROOT, capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired:
        save(PROCESS, dict(completed=False, timed_out=True, external_budget_seconds=5,
                           external_elapsed_seconds=time.monotonic()-started, rerun=False))
        return 124
    save(PROCESS, dict(completed=run.returncode == 0, timed_out=False,
                      returncode=run.returncode, external_budget_seconds=5,
                      external_elapsed_seconds=time.monotonic()-started,
                      stdout=run.stdout, stderr=run.stderr, rerun=False))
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

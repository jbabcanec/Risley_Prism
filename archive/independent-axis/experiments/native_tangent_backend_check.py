"""Small exact integration controls for tangent circuits and the NRA backend.

Only tan(pi/4), tan(pi/6) and their exact boundary equalities are used. There
is no optical graph, observed data, forward evaluation or inverse experiment.
Every solver outcome, including UNKNOWN, is retained in the report.
"""
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/decision_2026_09_16'
STEM = 'native_tangent_backend_check'
SOURCES = ('risley_lattice/exact_native_accuracy.py',
           'risley_lattice/exact_real_backend.py',
           'experiments/native_tangent_backend_check.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT/relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def exact_json(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    raise TypeError(type(value).__name__)


def worker():
    output = FOLDER/f'{STEM}.json'
    if output.exists():
        raise FileExistsError('Preserve previous exact integration controls')
    source_hashes = {name: digest(ROOT/name) for name in SOURCES}
    accuracy = load('exact_native_accuracy', SOURCES[0])
    backend = load('exact_real_backend', SOURCES[1])
    started = time.monotonic()
    cases = []
    constants = []
    model_errors = []
    for label, angle, expected_square in [('quarter', F(1, 4), F(1)),
                                           ('sixth', F(1, 6), F(1, 3))]:
        name = 't_'+label
        constant = accuracy.tangent_constant(name, angle)
        constants.append(constant)
        base = '(set-logic QF_NRA)\n'
        base += '\n'.join(f'(declare-const {symbol} Real)' for symbol in constant['declarations'])+'\n'
        base += '\n'.join(f'(assert {expression})' for expression in constant['assertions'])+'\n'
        fact = f'(= {name} 1)' if label == 'quarter' else f'(and (> {name} 0) (= (* 3 {name} {name}) 1))'
        boundary = accuracy.rational(expected_square)
        additions = [('exact_constant_model', '', 'sat'),
                     ('negated_defining_fact', f'(assert (not {fact}))\n', 'unsat'),
                     ('strict_at_exact_boundary', f'(assert (< {boundary} (* {name} {name})))\n', 'unsat'),
                     ('closed_at_exact_boundary', f'(assert (<= {boundary} (* {name} {name})))\n', 'sat')]
        for kind, addition, expected in additions:
            query = base+addition
            if time.monotonic()-started >= 30:
                result = dict(status='unknown', reason='Overall synthetic-control budget reached before query')
            else:
                result = backend.solve_smt2(query, logic='QF_NRA', model_names=[name],
                                            timeout_ms=1500, memory_mb=256, hard_wall_seconds=3)
            cases.append(dict(name=label+'_'+kind, expected=expected, result=result,
                              expected_status_matched=result['status'] == expected,
                              input_smt2=query, input_sha256=hashlib.sha256(query.encode()).hexdigest()))
            if kind == 'exact_constant_model' and result['status'] == 'sat':
                value = result['model'][name]
                if label == 'quarter':
                    if value['kind'] != 'rational' or F(value['numerator'], value['denominator']) != 1:
                        model_errors.append('tan(pi/4) did not return the exact rational one')
                else:
                    if value['kind'] != 'real_algebraic':
                        model_errors.append('tan(pi/6) did not return an algebraic root object')
                    else:
                        poly = [F(*coefficient) for coefficient in value['polynomial_coefficients_low_to_high']]
                        if not (len(poly) == 3 and poly[1] == 0 and poly[2] != 0
                                and poly[0] == -poly[2]/3 and value['z3_root_index'] == 2):
                            model_errors.append('tan(pi/6) root object is not the positive root of3t^2-1')
    unchanged = source_hashes == {name: digest(ROOT/name) for name in SOURCES}
    assert not any(name in sys.modules for name in ('numpy', 'scipy', 'risley_lattice.model',
                                                    'risley_lattice.fmodel', 'algebraic_graph'))
    report = dict(passed=unchanged and not model_errors and all(row['expected_status_matched'] for row in cases),
                  seconds=time.monotonic()-started, source_hashes=source_hashes,
                  all_source_hashes_unchanged=unchanged, cases=cases, constant_descriptors=constants,
                  exact_model_validation_errors=model_errors,
                  outcome_counts={status: sum(row['result']['status'] == status for row in cases)
                                  for status in ('sat', 'unsat', 'unknown', 'invalid', 'unavailable')},
                  expected_sat=4, expected_unsat=4, per_query_hard_wall_seconds=3,
                  per_query_solver_timeout_ms=1500, overall_hard_wall_seconds=38,
                  assertions_under_test='Generated tangent circuit plus known exact defining facts and strict/closed squared-boundary comparisons.',
                  independently_verified_unsat=False, optical_graph_builds=0,
                  optical_forward_evaluations=0, inverse_optimizer_calls=0, archive_records_read=0)
    output.write_text(json.dumps(report, indent=2, default=exact_json)+'\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key not in ('cases', 'constant_descriptors')},
                     default=exact_json), flush=True)


def main():
    if '--worker' in sys.argv:
        worker()
        return
    output = FOLDER/f'{STEM}.supervisor.json'
    if output.exists() or (FOLDER/f'{STEM}.json').exists():
        raise FileExistsError('Preserve previous supervised integration controls')
    start = time.monotonic()
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker'], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    timed_out = False
    try:
        stdout, stderr = child.communicate(timeout=38)
    except subprocess.TimeoutExpired:
        timed_out = True
        child.kill()
        stdout, stderr = child.communicate()
    (FOLDER/f'{STEM}.stdout.log').write_text(stdout, encoding='utf-8')
    (FOLDER/f'{STEM}.stderr.log').write_text(stderr, encoding='utf-8')
    report = dict(timed_out=timed_out, exit_code=child.returncode, seconds=time.monotonic()-start,
                  hard_wall_seconds=38, optical_forward_evaluations=0, archive_records_read=0)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(stdout, end='')
    print(stderr, end='', file=sys.stderr)
    print(json.dumps(report), flush=True)
    if timed_out or child.returncode:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

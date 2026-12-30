"""Synthetic exact real-polynomial decisions, including quantified accuracy.

No optical predicate is loaded or evaluated; no archived record is read. Each
query has a short mathematical expected answer. These checks exercise the
backend and exact model serialization, not independent proof verification.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/exact_backend_2026_09_16'
SOURCES = ('risley_lattice/exact_real_backend.py', 'experiments/exact_real_backend_check.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker():
    output = FOLDER/'backend_check.json'
    if output.exists():
        raise FileExistsError('Preserve previous exact backend control')
    spec = importlib.util.spec_from_file_location('exact_real_backend', ROOT/SOURCES[0])
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    before = {name: digest(ROOT/name) for name in SOURCES}
    started = time.monotonic()
    controls = []

    def check(name, text, expected, logic='QF_NRA', names=('x',)):
        assert time.monotonic()-started < 42, 'Synthetic suite deadline'
        result = backend.solve_smt2(text, logic=logic, model_names=names,
                                    timeout_ms=2000, memory_mb=256, hard_wall_seconds=5)
        controls.append(dict(name=name, expected=expected, result=result, input_smt2=text))
        assert result['status'] == expected, (name, result)
        if expected == 'sat':
            assert set(result['model']) == set(names)
            assert all(value['kind'] in ('rational', 'real_algebraic') for value in result['model'].values())
        return result

    square = check('positive_sqrt_two_exact_algebraic_model',
                  '(declare-const x Real)(assert (= (* x x) 2))(assert (> x 0))', 'sat')
    assert square['model']['x']['kind'] == 'real_algebraic'
    assert square['model']['x']['polynomial_coefficients_low_to_high'] == [[-2, 1], [0, 1], [1, 1]]
    assert square['model']['x']['z3_root_index'] == 2
    assert 'root-obj' in square['model']['x']['smt2']
    check('negative_square_impossible', '(declare-const x Real)(assert (< (* x x) 0))', 'unsat')
    check('strict_positive_excludes_zero',
          '(declare-const x Real)(assert (= (* x x) 0))(assert (> x 0))', 'unsat')
    zero = check('closed_positive_includes_zero',
                 '(declare-const x Real)(assert (= (* x x) 0))(assert (>= x 0))', 'sat')
    assert zero['model']['x']['numerator'] == 0
    third = check('exact_rational_constant_division',
                  '(declare-const x Real)(assert (= x (/ 1 3)))', 'sat')
    assert third['model']['x']['numerator'] == 1 and third['model']['x']['denominator'] == 3
    check('rational_bounded_noise_band',
          '(declare-const x Real)(assert (> x 0))(assert (<= (/ 9 10) (* x x)))(assert (<= (* x x) (/ 11 10)))', 'sat')
    check('counterexample_outside_candidate_accuracy',
          '(declare-const x Real)(assert (= (* x x) 2))(assert (>= (* (- x (/ 3 2)) (- x (/ 3 2))) (/ 1 100)))', 'sat')
    strict = '(declare-const z Real)(assert (and (<= 0 z) (< z 2)))(assert (forall ((q Real)) (=> (and (<= 0 q) (< q 2)) (and (< (- q z) 1) (< (- z q) 1)))))'
    check('open_fiber_has_no_strict_radius_one_center', strict, 'unsat', 'NRA', ('z',))
    nonstrict = strict.replace('(< (- q z) 1)', '(<= (- q z) 1)').replace('(< (- z q) 1)', '(<= (- z q) 1)')
    center = check('open_fiber_has_closed_radius_one_center', nonstrict, 'sat', 'NRA', ('z',))
    assert center['model']['z']['numerator'] == center['model']['z']['denominator']
    check('singular_unique_cubic_has_strict_center',
          '(declare-const z Real)(assert (= (* z z z) 0))(assert (forall ((q Real)) (=> (= (* q q q) 0) (and (< (- q z) (/ 1 100)) (< (- z q) (/ 1 100))))))',
          'sat', 'NRA', ('z',))
    check('two_roots_have_no_compatible_radius_one_center',
          '(declare-const z Real)(assert (= (* z z) 1))(assert (forall ((q Real)) (=> (= (* q q) 1) (and (< (- q z) 1) (< (- z q) 1)))))',
          'unsat', 'NRA', ('z',))
    check('lifted_positive_root_guard',
          '(declare-const x Real)(declare-const r Real)(assert (= (* r r) (+ 1 (* x x))))(assert (> r 0))(assert (= x 0))(assert (= r 1))',
          'sat', names=('x', 'r'))

    invalid = [
        ('quantifier_in_qf', '(declare-const x Real)(assert (forall ((q Real)) (> (* q q) x)))', ('x',)),
        ('variable_division', '(declare-const x Real)(assert (> (/ 1 x) 0))', ('x',)),
        ('zero_division', '(declare-const x Real)(assert (= x (/ 1 0)))', ('x',)),
        ('fractional_power', '(declare-const x Real)(assert (= (^ x (/ 1 2)) 1))', ('x',)),
        ('integer_variable', '(declare-const x Int)(assert (= (* x x) 2))', ('x',)),
        ('uninterpreted_function', '(declare-fun f (Real) Real)(declare-const x Real)(assert (= (f x) 1))', ('x',)),
        ('solver_option', '(set-option :nlsat.zero_accuracy 2)(declare-const x Real)(assert (= x 0))', ('x',)),
        ('missing_requested_name', '(declare-const x Real)(assert (= x 0))', ('missing',)),
        ('mismatched_logic', '(set-logic NRA)(declare-const x Real)(assert (= x 0))', ('x',)),
    ]
    for name, text, names in invalid:
        check(name, text, 'invalid', names=names)

    # A supported exact solver can decline proof production. This is a small
    # synthetic capability probe, never evidence of an independently checked proof.
    z3 = backend._load_z3()
    try:
        context = z3.Context(proof=True)
        x = z3.Real('x', ctx=context)
        solver = z3.Tactic('qfnra-nlsat', ctx=context).solver()
        solver.set(timeout=1000)
        solver.add(x*x < 0)
        status = solver.check()
        try:
            proof = solver.proof().sexpr() if status == z3.unsat else None
            proof_probe = dict(status=str(status), proof_object_available=proof is not None,
                               proof_object=proof, independently_checked=False)
        except z3.Z3Exception as exc:
            proof_probe = dict(status=str(status), proof_object_available=False,
                               reason=str(exc), independently_checked=False)
    except z3.Z3Exception as exc:
        proof_probe = dict(proof_object_available=False, reason=str(exc), independently_checked=False)
    assert before == {name: digest(ROOT/name) for name in SOURCES}
    assert not any(name in sys.modules for name in ('numpy', 'scipy', 'risley_lattice.model', 'risley_lattice.fmodel'))
    install = json.loads((FOLDER/'z3_install.json').read_text(encoding='utf-8'))
    package = install['install'][0]
    report = dict(passed=True, controls=len(controls), polynomial_decisions=12, invalid_input_rejections=len(invalid),
                  source_hashes=before, seconds=time.monotonic()-started, cases=controls,
                  proof_capability_probe=proof_probe,
                  installed_package=dict(name=package['metadata']['name'], version=package['metadata']['version'],
                                         download_info=package['download_info']),
                  input_package_report_sha256=digest(FOLDER/'z3_install.json'),
                  optical_forward_evaluations=0, inverse_optimizer_calls=0, archive_records_read=0,
                  solver_results_independently_proved=False,
                  full18_optical_decisions_performed=0)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'cases'}), flush=True)


def main():
    if '--worker' in sys.argv:
        worker()
        return
    output = FOLDER/'backend_check.supervisor.json'
    if output.exists() or (FOLDER/'backend_check.json').exists():
        raise FileExistsError('Preserve previous supervised backend controls')
    start = time.monotonic()
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker'], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    timed_out = False
    try:
        stdout, stderr = child.communicate(timeout=50)
    except subprocess.TimeoutExpired:
        timed_out = True
        child.kill()
        stdout, stderr = child.communicate()
    (FOLDER/'backend_check.stdout.log').write_text(stdout, encoding='utf-8')
    (FOLDER/'backend_check.stderr.log').write_text(stderr, encoding='utf-8')
    report = dict(timed_out=timed_out, exit_code=child.returncode, seconds=time.monotonic()-start,
                  hard_wall_seconds=50, optical_forward_evaluations=0, archive_records_read=0)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(stdout, end='')
    print(stderr, end='', file=sys.stderr)
    print(json.dumps(report), flush=True)
    if timed_out or child.returncode:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

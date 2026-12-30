"""Exact circuit/backend controls; no optical instance or fitting job."""
from collections import Counter
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'risley_lattice/recoverability_backend.py'
spec = importlib.util.spec_from_file_location('recoverability_backend', SOURCE)
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('backend_checks.json'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve existing backend evidence')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    checks, runs = [], []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    def rejects(name, fn):
        try:
            fn()
        except (ValueError, TypeError):
            checks.append(name)
            return
        raise AssertionError(name+' did not reject')

    def run(name, text, expected, names=('x',), lift=True):
        result = backend.solve_smt2(text, model_names=names, lift=lift,
                                   timeout_ms=2000, memory_mb=256, hard_wall_seconds=5)
        check(name+'_status', result['status'] == expected)
        check(name+'_original_query_binding', result['input_sha256'] == hashlib.sha256(text.encode()).hexdigest())
        if expected in ('sat', 'unsat'):
            check(name+'_exact_scope', result['exact_arithmetic'] and result['zero_accuracy'] == 0
                  and result['validation']['quantifier_count'] == 0 and result['inline_vars'] is False
                  and result['solve_eqs_preprocessing'] is False and result['independent_unsat_proof'] is False)
        if expected == 'sat':
            check(name+'_all_assertions_exactly_true', result['all_assertions_true_in_model'] is True
                  and result['exact_assertions_checked'] > 0)
        runs.append(dict(name=name, query=text, result=result))
        return result

    nested = '''(set-logic QF_NRA)
(declare-fun x () Real)
(define-fun a () Real (* x x))
(define-fun b () Real (+ a 1))
(define-fun c () Real (* b b))
(assert (> x 0))
(assert (= a 2))
(assert (= c 9))'''
    lifted, audit = backend.lift_definitions(nested)
    before = backend._parse_commands(nested)
    after = backend._parse_commands(lifted)
    original_assertions = Counter(backend._render(c) for c in before if c[0] == 'assert')
    lifted_assertions = Counter(backend._render(c) for c in after if c[0] == 'assert')
    expected_equalities = Counter(backend._render(['assert', ['=', c[1], c[4]]])
                                 for c in before if c[0] == 'define-fun')
    check('independent_assertion_multiset_conservation', lifted_assertions == original_assertions+expected_equalities)
    check('no_real_definitions_left', all(c[0] != 'define-fun' for c in after))
    check('exact_topological_lifting_metadata', audit['lifted_real_definitions'] == 3
          and [r['dependencies'] for r in audit['lifted']] == [['x'], ['a'], ['b']]
          and audit['unique_extension_for_every_original_assignment'] and not audit['approximation_introduced'])
    a = run('nested_lifted', nested, 'sat')
    b = run('nested_inline_control', nested, 'sat', lift=False)
    check('lift_and_inline_same_exact_positive_root', a['model']['x'] == b['model']['x']
          and a['model']['x']['kind'] == 'real_algebraic')
    run('incompatible_nested_value', nested+'\n(assert (= c 8))', 'unsat')
    run('strict_positive_root_guard_retained',
        '(declare-fun x () Real)(define-fun q () Real (* x x))(assert (= q 2))(assert (> x 0))(assert (< x 0))', 'unsat')
    run('exact_twice_tolerance_boundary',
        '(declare-fun x () Real)(declare-fun y () Real)(assert (= x (- (/ 1 1000))))(assert (= y (/ 1 1000)))(assert (> (- y x) (/ 2 1000)))', 'unsat', ('x','y'))
    run('strictly_beyond_twice_tolerance',
        '(declare-fun x () Real)(declare-fun y () Real)(assert (= x (- (/ 1 1000))))(assert (= y (/ 1001 1000000)))(assert (> (- y x) (/ 2 1000)))', 'sat', ('x','y'))
    run('algebraic_isolator_retained',
        '(declare-fun x () Real)(declare-fun cap () Real)(define-fun p () Real (- (* cap cap) 2))(assert (= p 0))(assert (> cap 1))(assert (< cap 2))(assert (= x cap))', 'sat', ('x','cap'))
    run('variable_division_invalid', '(declare-fun x () Real)(assert (= (/ 1 x) 2))', 'invalid')
    run('integer_sort_invalid', '(declare-fun x () Int)(assert (= x 0))', 'invalid')
    run('quantifier_invalid', '(declare-fun x () Real)(assert (forall ((z Real)) (= z x)))', 'invalid')
    rejects('recursive_definition_rejected', lambda: backend.lift_definitions('(define-fun x () Real (+ x 1))(assert (> x 0))'))
    rejects('forward_definition_rejected', lambda: backend.lift_definitions('(define-fun a () Real (+ b 1))(define-fun b () Real 2)(assert (> a 0))'))
    rejects('duplicate_symbol_rejected', lambda: backend.lift_definitions('(declare-fun x () Real)(define-fun x () Real 1)(assert (> x 0))'))
    rejects('solver_options_cannot_enter_query', lambda: backend.lift_definitions('(set-option :nlsat.zero_accuracy 2)(declare-fun x () Real)(assert (= x 1))'))
    rejects('nonnullary_definition_rejected', lambda: backend.lift_definitions('(define-fun f ((x Real)) Real (* x x))(assert (= (f 1) 1))'))
    rejects('bounded_wall_above3600_rejected', lambda: backend.solve_smt2('(assert true)', hard_wall_seconds=3601))
    maximum_wall = backend.solve_smt2('(assert true)', timeout_ms=1000, memory_mb=256, hard_wall_seconds=3600)
    check('bounded_wall_3600_accepted_without_waiting', maximum_wall['status'] == 'sat'
          and maximum_wall['hard_wall_seconds'] == 3600 and maximum_wall['all_assertions_true_in_model'])
    rejects('bounded_zero_timeout_rejected', lambda: backend.solve_smt2('(assert true)', timeout_ms=0))

    class TimedOutChild:
        returncode = None
        def communicate(self, *args, **kwargs):
            if self.returncode is None:
                raise subprocess.TimeoutExpired('control', 1)
            return json.dumps(dict(event='phase', phase='solving'))+'\n', ''
        def kill(self):
            self.returncode = -9
    with patch.object(backend.subprocess, 'Popen', return_value=TimedOutChild()):
        unknown = backend.solve_smt2('(assert true)', hard_wall_seconds=1)
    check('forced_external_timeout_never_becomes_no', unknown['status'] == 'unknown' and unknown['external_timeout'])
    check('timeout_retains_last_phase', unknown['phase_events'][-1]['phase'] == 'solving')

    # Complete-mode worker protocol is tested under an external 5-second
    # supervisor on a one-equation control, never an unbounded optical job.
    request = dict(text='(declare-fun x () Real)(assert (= x 0))', logic='QF_NRA',
                   model_names=['x'], mode='complete', timeout_ms=None, memory_mb=256)
    proc = subprocess.run([sys.executable, str(SOURCE), '--worker'], input=json.dumps(request),
                          text=True, capture_output=True, timeout=5,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    events = [json.loads(line) for line in proc.stdout.splitlines()]
    complete = next(e['result'] for e in events if e['event'] == 'result')
    check('explicit_complete_worker_has_no_solver_timeout', complete['status'] == 'sat'
          and complete['solver_timeout_disabled'] and complete['solver_timeout_ms'] is None
          and complete['all_assertions_true_in_model'])
    check('worker_emits_flushable_phases', [e['phase'] for e in events if e['event'] == 'phase']
          == ['lifting','loading','parsing','validation','solving','checking_exact_model','serializing_model'])
    report = dict(status='PASS', checks=checks, checks_passed=len(checks), runs=runs,
        supervised_complete_mode_control=complete, forced_timeout_control=unknown,
        maximum_wall_budget_control=maximum_wall,
        source_hashes={**backend.source_hashes(), str(Path(__file__).relative_to(ROOT)):
                       hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        optical_instances_run=0, numerical_recovery_runs=0, seconds=time.monotonic()-started)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status='PASS', checks=len(checks), seconds=report['seconds'], output=str(args.output))), flush=True)


if __name__ == '__main__':
    main()

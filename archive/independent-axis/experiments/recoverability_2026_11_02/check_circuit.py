"""Exact bounded-circuit controls; symbolic systems only, no optical solve."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('circuit_controls', ROOT/'risley_lattice/recoverability_circuit.py')
circuit = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = circuit
spec.loader.exec_module(circuit)
backend = circuit.backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('circuit_checks_v1.json'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve existing circuit evidence: '+str(args.output))
    started, checks, equivalence, decisions = time.monotonic(), [], [], []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    def reject(name, call):
        try:
            call()
        except (ValueError, TypeError, MemoryError):
            check(name, True)
        else:
            raise AssertionError('Accepted '+name)

    prefix = '(set-logic QF_NRA)(declare-const x Real)(declare-const y Real)(declare-const b Bool)'
    cases = {
        'linear_shared': '(define-fun a () Real (+ x 1))(define-fun c () Real (+ a y))(define-fun d () Real (- c a))(assert (= d 2))(assert (> a 0))',
        'quadratic_boundary': '(define-fun a () Real (* x x))(define-fun c () Real (* a a))(assert (= c 4))(assert (> x 0))',
        'shared_helper_two_branches': '(define-fun a () Real (* x y))(define-fun c () Real (+ a a))(define-fun d () Real (* c a))(assert (= d 2))(assert (> c 0))',
        'constant_power': '(define-fun n () Real (+ 1 1))(define-fun a () Real (^ x n))(assert (= a 2))',
        'constant_division': '(define-fun d () Real (+ (/ 1 3) (/ 1 6)))(define-fun a () Real (/ x d))(assert (= a y))',
        'strict_root_branch': '(define-fun a () Real (* x x))(define-fun c () Real (- a 2))(assert (= c 0))(assert (> x 0))(assert (< x 2))',
        'boolean_definition_root': '(define-fun a () Real (+ x y))(define-fun guard () Bool (> a 0))(assert (and b guard))',
        'piecewise_real': '(define-fun a () Real (ite b x y))(define-fun c () Real (* a a))(assert (= c 1))',
        'named_assertion': '(define-fun a () Real (+ x 1))(assert (! (> a 0) :named positive_guard))',
        'quoted_symbols': '(define-fun |helper name| () Real (+ x 1))(assert (= |helper name| y))',
        'unused_total_definition': '(define-fun unused () Real (ite b x (/ y 2)))(assert (> x 0))',
        'large_original': '(define-fun a () Real (+ x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x))(assert (= a y))',
        'high_original_degree': '(define-fun a () Real (^ x 10))(assert (= a 1))',
        'boolean_conditional': '(define-fun a () Real (+ x 1))(assert (ite b (> a 0) (< a y)))',
    }
    z3 = backend.legacy._load_z3()
    for name, suffix in cases.items():
        text = prefix+suffix
        reduced, audit = circuit.reduce_circuit(text)
        check(name+' replay', circuit.verify_reduction(text, reduced, audit)['verified'])
        check(name+' deterministic', circuit.reduce_circuit(text) == (reduced, audit))
        check(name+' declarations', audit['all_original_declared_variables_retained'])
        # Parsing both query bodies in one context uses the identical original
        # declared symbols. Z3 expands nullary definitions exactly. UNSAT of
        # XOR proves equal feasible sets, stronger than matching SAT statuses.
        ctx = z3.Context()
        original_assertions = z3.parse_smt2_string(text, ctx=ctx)
        reduced_assertions = z3.parse_smt2_string(reduced, ctx=ctx)
        solver = z3.Then(z3.Tactic('simplify', ctx=ctx), z3.Tactic('tseitin-cnf', ctx=ctx),
            z3.With(z3.Tactic('nlsat', ctx=ctx), zero_accuracy=0, inline_vars=False,
                    randomize=False, shuffle_vars=False, seed=0)).solver()
        solver.set(timeout=3000)
        solver.add(z3.Xor(z3.And(*original_assertions), z3.And(*reduced_assertions)))
        status = str(solver.check())
        check(name+' exact feasible-set equivalence', status == 'unsat')
        equivalence.append(dict(name=name, xor_status=status, audit=audit))

    text = prefix+cases['linear_shared']
    reduced, audit = circuit.reduce_circuit(text, preserve_symbols=['a'])
    check('explicit helper survives', '(define-fun a () Real' in reduced)
    check('unused original variables survive', '(declare-const b Bool)' in reduced)
    check('no backend invocation in compiler', audit['solver_calls'] == 0)
    check('zero tolerance relaxations', audit['approximation_introduced'] is False)
    check('input source binding', audit['input_sha256'] == hashlib.sha256(text.encode()).hexdigest())
    check('output source binding', audit['output_sha256'] == hashlib.sha256(reduced.encode()).hexdigest())
    reject('changed output rejected', lambda: circuit.verify_reduction(text, reduced+'(assert false)\n', audit))
    changed = copy.deepcopy(audit)
    changed['retained_real_definitions'] += 1
    reject('forged accounting rejected', lambda: circuit.verify_reduction(text, reduced, changed))
    changed = copy.deepcopy(audit)
    changed['source_hashes']['risley_lattice/recoverability_circuit.py'] = '0'*64
    reject('mutated source binding rejected', lambda: circuit.verify_reduction(text, reduced, changed))
    reject('changed input rejected', lambda: circuit.verify_reduction(text+'(assert false)', reduced, audit))
    for kwargs in ({'max_degree': True}, {'max_degree': 0}, {'max_nodes': 0},
                   {'max_nodes': 1.5}, {'preserve_symbols': 'x'}, {'preserve_symbols': ['absent']}):
        reject('invalid policy '+repr(kwargs), lambda kwargs=kwargs: circuit.reduce_circuit(text, **kwargs))

    negative = [
        '(define-fun a () Real (+ a 1))(assert (> a 0))',
        '(define-fun a () Real (+ c 1))(define-fun c () Real (+ a 1))(assert (> a 0))',
        '(define-fun a () Real (sin x))(assert (> a 0))',
        '(define-fun a () Real (unknown_operator x))(assert (> a 0))',
        '(define-fun a ((z Real)) Real (+ z 1))(assert (> x 0))',
        '(define-fun a () Real (/ x y))(assert (> a 0))',
        '(define-fun a () Real (/ x 0))(assert (> a 0))',
        '(define-fun a () Real (^ x (/ 1 2)))(assert (> a 0))',
        '(define-fun a () Real (^ x (- 1)))(assert (> a 0))',
        '(define-fun a () Real b)(assert (> a 0))',
        '(assert (forall ((z Real)) (> z x)))',
        '(assert (let ((z x)) (> z 0)))',
        '(declare-const n Int)(assert (= n 0))',
        '(assert (> absent 0))',
        '(define-fun x () Real 1)(assert (> x 0))',
        '(set-option :nlsat.zero_accuracy 1)(assert (> x 0))',
        '(assert (= (+) x))',
        '(assert (= (/ x 1 2) y))',
        '(assert (= x b))',
    ]
    for index, suffix in enumerate(negative):
        reject('adversarial grammar '+str(index), lambda suffix=suffix: circuit.reduce_circuit(prefix+suffix))

    # Repeated squaring would expand exponentially. The pass must stop at the
    # local budgets while retaining the helper needed by its later consumers.
    diamond = prefix+'(define-fun h0 () Real (+ x 1))'
    for k in range(1, 25):
        diamond += f'(define-fun h{k} () Real (* h{k-1} h{k-1}))'
    diamond += '(assert (= h24 1))'
    _, budget_audit = circuit.reduce_circuit(diamond)
    check('bounded repeated-square degree', budget_audit['max_retained_definition_local_degree'] <= 2)
    check('bounded repeated-square nodes', budget_audit['max_retained_definition_nodes'] <= 32)
    check('repeated-square helpers retained', budget_audit['retained_real_definitions'] >= 20)
    check('bounded repeated-square output', budget_audit['output_validated_nodes'] < 200)

    # Exact boundary decisions are deliberately symbolic, not optical cases.
    controls = [
        ('positive square root', '(define-fun a () Real (* x x))(assert (= a 2))(assert (> x 0))', 'sat'),
        ('negative square', '(define-fun a () Real (* x x))(assert (= a (- 1)))', 'unsat'),
        ('strict boundary retained', '(define-fun a () Real (+ x 1))(assert (= a 2))(assert (< x 1))', 'unsat'),
        ('closed boundary retained', '(define-fun a () Real (+ x 1))(assert (= a 2))(assert (<= x 1))', 'sat'),
    ]
    for name, suffix, expected in controls:
        original = prefix+suffix
        transformed, audit = circuit.reduce_circuit(original)
        pair = []
        for label, query in (('original', original), ('reduced', transformed)):
            result = backend.solve_smt2(query, model_names=['x'], timeout_ms=3000, memory_mb=256, hard_wall_seconds=6)
            check(name+' '+label+' exact decision', result['status'] == expected)
            if expected == 'sat':
                check(name+' '+label+' exact model', result['all_assertions_true_in_model'])
            pair.append(dict(label=label, result=result))
        decisions.append(dict(name=name, expected=expected, pair=pair))
    report = dict(status='PASS', checks=checks, check_count=len(checks), exact_equivalence_controls=equivalence,
        exact_decision_controls=decisions, optical_solver_calls=0,
        source_hashes={**circuit.source_hashes(), str(Path(__file__).relative_to(ROOT)):
                       hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        runtime=backend._runtime(z3), seconds=time.monotonic()-started)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(dict(status='PASS', checks=len(checks), exact_equivalence_controls=len(equivalence),
        exact_decision_pairs=len(decisions), seconds=report['seconds'])))


if __name__ == '__main__':
    main()

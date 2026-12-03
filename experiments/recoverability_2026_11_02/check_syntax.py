"""Typed syntax validation controls against the frozen Z3 AST validator."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('backend_syntax_control', ROOT/'risley_lattice/recoverability_backend.py')
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path(__file__).with_name('syntax_checks_v3.json'))
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    start = time.monotonic()
    z3 = backend.legacy._load_z3()
    prefix = '(declare-const x Real)(declare-const y Real)(declare-const b Bool)'
    positive = [
        '(assert (= x 1))',
        '(assert (and (> x 0) (<= y 3)))',
        '(assert (= (+ (* x x) (* x y) (- y)) (/ 1 2)))',
        '(assert (= (^ x 4) 3))',
        '(assert (= (^ x 0) 1))',
        '(assert (= (/ x (- (/ 2 1))) y))',
        '(assert (= (/ x (+ (/ 1 2) (/ 1 3))) y))',
        '(assert (= (ite b x y) 2))',
        '(assert (ite b (> x 1) (< y 2)))',
        '(assert (=> b (or (= x 0) (= x 1))))',
        '(assert (xor b (> x 0)))',
        '(assert (distinct x y 2))',
        '(assert (= (to_real 2) x))',
        '(define-fun q () Real (* x x))(define-fun r () Real (+ q 1))(assert (= r 3))',
        '(define-fun q () Bool (> x y))(assert (and q b))',
        '(assert (! (> x 0) :named positive_guard))',
        '(assert (= b true))',
        '(assert (< x y 4))',
    ]
    negative = [
        '(assert (and))',
        '(assert (or))',
        '(assert (= (/ x y) 2))',
        '(assert (= (/ x 0) 2))',
        '(assert (= (/ x (- 1 1)) 2))',
        '(assert (= (^ x (- 1)) 2))',
        '(assert (= (^ x (/ 1 2)) 2))',
        '(assert (= (^ x y) 2))',
        '(assert (forall ((z Real)) (= z x)))',
        '(assert (exists ((z Real)) (= z x)))',
        '(declare-const n Int)(assert (= n 2))',
        '(declare-const s String)(assert (= s "x"))',
        '(declare-fun f (Real) Real)(assert (= (f x) 2))',
        '(assert (= unknown_symbol x))',
        '(assert (= (sin x) 0))',
        '(assert (= (div x y) 0))',
        '(assert (= (+ b x) 0))',
        '(assert (< b true))',
        '(assert x)',
        '(assert (= x b))',
        '(assert (= (ite x 1 2) y))',
        '(assert (= (ite b x false) y))',
        '(assert (= (/ x 2 3) y))',
        '(assert (= (^ x) y))',
        '(assert (= (-) y))',
        '(assert (not b b))',
        '(define-fun z () Real (+ z 1))(assert (> z 0))',
        '(define-fun z () Real (+ w 1))(define-fun w () Real 2)(assert (> z 0))',
        '(define-fun x () Real 2)(assert (> x 0))',
        '(define-fun z () Real b)(assert (> z 0))',
        '(set-option :nlsat.zero_accuracy 2)(assert (= x 0))',
        '(check-sat)',
    ]
    results = []
    for expected, suffixes in ((True, positive), (False, negative)):
        for index, suffix in enumerate(suffixes):
            text = prefix+suffix
            try:
                syntax = backend.syntax.validate_commands(backend._parse_commands(text))
                fast_accept = True
            except (ValueError, TypeError, MemoryError):
                fast_accept = False
            try:
                backend.legacy._commands(text, 'QF_NRA')
                ctx = z3.Context()
                assertions = z3.parse_smt2_string(text, ctx=ctx)
                backend.legacy._validate_polynomial_formula(z3, assertions, quantified=False)
                old_accept = True
            except (ValueError, TypeError, z3.Z3Exception):
                old_accept = False
            if fast_accept != expected:
                raise AssertionError(('typed result', expected, suffix, fast_accept))
            # A frozen-validator acceptance of malformed arity may depend
            # on parser normalization (e.g. unary +). Our checker may be
            # stricter, but every positive control must be accepted by both.
            if expected and not old_accept:
                raise AssertionError(('positive compatibility', suffix))
            results.append(dict(expected=expected, typed_accept=fast_accept,
                frozen_accept=old_accept, formula=suffix))
    # Compare actual solver answers using the current typed validator and
    # the old exact validator on the same small lifted polynomial systems.
    answer_controls = []
    for target in (2, -1):
        text = '(declare-const x Real)(define-fun a () Real (* x x))(assert (= a '+str(target)+'))'
        submitted, _ = backend.lift_definitions(text)
        ctx = z3.Context()
        assertions = z3.parse_smt2_string(submitted, ctx=ctx)
        old_validation = backend.legacy._validate_polynomial_formula(z3, assertions, quantified=False)
        typed = backend.syntax.validate_commands(backend._parse_commands(submitted))
        if typed['quantifier_count'] != old_validation['quantifier_count']:
            raise AssertionError('quantifier scope mismatch')
        result = backend.solve_smt2(text, model_names=['x'], timeout_ms=2000, memory_mb=256, hard_wall_seconds=5)
        if result['status'] != ('sat' if target == 2 else 'unsat'):
            raise AssertionError('exact solver answer changed')
        answer_controls.append(dict(target=target, result=result))
    report = dict(status='PASS', syntactic_controls=len(results), results=results,
        exact_solver_controls=answer_controls, optical_instances_run=0,
        source_hashes={**backend.source_hashes(), str(Path(__file__).relative_to(ROOT)):
                       hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        seconds=time.monotonic()-start)
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(dict(status='PASS', syntactic_controls=len(results), exact_solver_controls=len(answer_controls), seconds=report['seconds'])))


if __name__ == '__main__':
    main()

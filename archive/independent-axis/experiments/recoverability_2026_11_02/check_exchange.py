"""Universal whole-copy exchange lemmas; no optical instances are solved."""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from risley_lattice.recoverability_backend import solve_smt2
from risley_lattice.recoverability_query import build_ambiguity_query


def main():
    results = []
    for kind in ('identity', 'tangent'):
        rhs = '(* t t)' if kind == 'identity' else '(* t t (+ 1 (* x y)) (+ 1 (* x y)))'
        swapped_rhs = rhs.replace('(* x y)', '(* y x)')
        sep = f'(> (* (- x y) (- x y)) {rhs})'
        swapped_sep = f'(> (* (- y x) (- y x)) {swapped_rhs})'
        original = f'(and f g {sep})'
        ordered_representatives = f'(or (and f g {sep} (<= l r)) (and g f {swapped_sep} (<= r l)))'
        smt = '(set-logic QF_NRA)\n' + '\n'.join(f'(declare-const {v} Real)' for v in ('x','y','t','l','r'))
        smt += '\n(declare-const f Bool)\n(declare-const g Bool)\n'
        smt += f'(assert (xor {original} {ordered_representatives}))\n'
        reply = solve_smt2(smt, timeout_ms=3000, hard_wall_seconds=5)
        assert reply['status'] == 'unsat', reply
        results.append(dict(kind=kind, status=reply['status'], backend=reply))
    for separator in ('inner','outer','exact'):
        query = build_ambiguity_query(((F(0),F(1)),), eta=F(0), separator=separator)
        assert '(assert (<= left_h1 right_h1))\n' in query['smt2']
        assert query['metadata']['physical_prism_order_unchanged']
        assert query['metadata']['every_unordered_compatible_pair_represented']
    out = Path(sys.argv[1])
    report = dict(status='PASS', universal_exact_lemmas=results, separators_checked=3,
        no_optical_queries_solved=True, physical_prism_permutations_never_used=True,
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (Path(__file__),ROOT/'risley_lattice/recoverability_query.py')})
    with out.open('x',encoding='utf8') as f:
        json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(dict(status='PASS', universal_exact_lemmas=2, separators_checked=3)))


if __name__ == '__main__':
    main()

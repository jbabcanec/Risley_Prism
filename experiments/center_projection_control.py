"""Synthetic exact controls for attainment-aware center-box reduction.

Does not import or evaluate any optical model or read any archive record.
Uses the existing isolated exact backend with bounded per-query workers.
"""
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'experiments/results/outside_2026_09_17/center_projection_control_v3.json'


def rat(x):
    x = Fraction(x)
    # Keep constant-only additions/subtractions in the Real sort. The strict
    # backend deliberately rejects a ToReal wrapper around Int arithmetic.
    return f'(/ {x.numerator} {x.denominator})'


def conjunction(xs):
    return '(and ' + ' '.join(xs) + ')'


def check_all():
    if OUTPUT.exists():
        raise FileExistsError('Preserve the existing control report')
    spec = importlib.util.spec_from_file_location(
        'outside_exact_backend', ROOT / 'risley_lattice/exact_real_backend.py')
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    started = time.monotonic()
    controls = []

    def run(name, dim, fiber, lows, highs, attained_l, attained_u, tau,
            strict, expected, constants=''):
        c = [f'c{i}' for i in range(dim)]
        x = [f'x{i}' for i in range(dim)]
        declarations = constants + ''.join(f'(declare-const {v} Real)' for v in c)
        op = '<' if strict else '<='
        all_errors = conjunction(
            f'({op} {delta} {rat(tau)})'
            for a, b in zip(x, c)
            for delta in (f'(- {a} {b})', f'(- {b} {a})'))
        quantified = declarations + '(assert ' + conjunction([
            fiber(c), '(forall (' + ' '.join(f'({v} Real)' for v in x)
            + ') (=> ' + fiber(x) + ' ' + all_errors + '))']) + ')'
        comparisons = []
        for i, v in enumerate(c):
            lower_op = '>' if strict and attained_u[i] else '>='
            upper_op = '<' if strict and attained_l[i] else '<='
            comparisons += [f'({lower_op} {v} (- {highs[i]} {rat(tau)}))',
                            f'({upper_op} {v} (+ {lows[i]} {rat(tau)}))']
        reduced = declarations + '(assert ' + conjunction([fiber(c)] + comparisons) + ')'
        answers = []
        for label, query, logic in [('quantified', quantified, 'NRA'),
                                    ('projected', reduced, 'QF_NRA')]:
            result = backend.solve_smt2(query, logic=logic, model_names=c,
                timeout_ms=2000, memory_mb=256, hard_wall_seconds=5)
            answers.append(dict(kind=label, input_smt2=query, result=result))
        controls.append(dict(name=name, dimension=dim, strict=strict,
            expected=expected, answers=answers,
            passed=all(a['result']['status'] == expected for a in answers)))

    for left_closed, right_closed, strict, expected in [
        (False, False, True, 'sat'), (True, True, True, 'unsat'),
        (True, False, True, 'unsat'), (False, True, True, 'unsat'),
        (True, True, False, 'sat'), (False, True, False, 'sat')]:
        def interval(v, lc=left_closed, rc=right_closed):
            return conjunction([f'({">=" if lc else ">"} {v[0]} 0)',
                                f'({"<=" if rc else "<"} {v[0]} 2)'])
        run(f'interval_{left_closed}_{right_closed}_strict_{strict}', 1,
            interval, ['0'], ['2'], [left_closed], [right_closed], 1, strict, expected)

    def finite(points):
        def predicate(v):
            return '(or ' + ' '.join(conjunction(f'(= {a} {rat(b)})'
                for a, b in zip(v, p)) for p in points) + ')'
        return predicate

    run('three_point_no_compatible_center_despite_small_diameter', 2,
        finite([(0, 0), (2, 0), (1, 2)]), ['0', '0'], ['2', '2'],
        [True]*2, [True]*2, Fraction(11, 10), True, 'unsat')
    run('singular_singleton', 1, lambda v: f'(= (* {v[0]} {v[0]} {v[0]}) 0)',
        ['0'], ['0'], [True], [True], Fraction(1, 1000), True, 'sat')
    run('open_algebraic_boundary', 1, lambda v: f'(< (* {v[0]} {v[0]}) 2)',
        ['(- root2)'], ['root2'], [False], [False], 2, True, 'sat',
        '(declare-const root2 Real)(assert (> root2 0))(assert (= (* root2 root2) 2))')
    run('circle_requires_compatible_center', 2,
        lambda v: f'(= (+ (* {v[0]} {v[0]}) (* {v[1]} {v[1]})) 1)',
        ['(- 1.0)']*2, ['1']*2, [True]*2, [True]*2, 1, False, 'unsat')

    dimension = 18
    width = Fraction(9, 5000)
    points = [tuple(Fraction(0) for _ in range(dimension))]
    points += [tuple(width if i == j else Fraction(0) for i in range(dimension))
               for j in range(dimension)]
    for include_center in [False, True]:
        chosen = points + ([tuple(width/2 for _ in range(dimension))] if include_center else [])
        run(f'full18_finite_fiber_center_{include_center}', dimension, finite(chosen),
            ['0']*dimension, [rat(width)]*dimension, [True]*dimension,
            [True]*dimension, Fraction(1, 1000), True, 'sat' if include_center else 'unsat')

    sources = ['experiments/center_projection_control.py',
               'risley_lattice/exact_real_backend.py',
               'paper/OUTSIDE_CENTER_GEOMETRY_2026_09_17.md']
    report = dict(passed=all(c['passed'] for c in controls), controls=controls,
        control_count=len(controls), decision_count=2*len(controls),
        elapsed_seconds=time.monotonic()-started,
        optical_forward_evaluations=0, archive_records_read=0,
        optical_inverse_decisions=0, independent_solver_proof=False,
        source_hashes={s: hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('controls', 'source_hashes')}))
    if not report['passed']:
        raise AssertionError('At least one synthetic decision failed; inspect preserved report')


if __name__ == '__main__':
    check_all()

"""Abstract whole-cell composition controls; no optical values or observations."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.center_expression_arithmetic_2026_09_27 import ExpressionBuilder
from risley_lattice.cofactor_cell_pipeline_2026_09_27 import (
    cofactor_cell_attempt, verify_cofactor_cell_attempt)


def fixture():
    builder = ExpressionBuilder()
    x = builder.input('q')
    beta = (-125, -125*x-F(17, 2), 0, -F(17, 2), 0)
    matrix = ((1, 0, 1, 0), (x, 1, 1, 0), (0, 0, 1, 0),
              (0, 1, 0, 1), (0, 0, 0, 1))
    outputs, rows = {}, []
    for i, (b, A) in enumerate(zip(beta, matrix)):
        bn, names = f'b{i}', tuple(f'a{i}:{j}' for j in range(4))
        outputs[bn] = b
        outputs.update(zip(names, A))
        rows.append((bn, names))
    return builder.freeze(outputs), tuple(rows)


def main():
    checks = []
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append(name)
    dag, rows = fixture()
    box = {'q': (-1, 1)}
    target, noise = (0, 1, 0, 0, 0), (F(1, 8),)*5
    native = ((50, 200), (2, 15), (-5, 5), (-5, 5))
    args = (dag, box, rows, target, noise, native)
    result = cofactor_cell_attempt(*args)
    check('one composed attempt excludes whole generic interval', result['whole_cell_exclusion_proved'])
    check('natural proposal midpoint is zero', result['proposal_inputs'] == {'q': 0})
    check('optical-row padding recovers full five-row support',
          result['proposal']['compression']['separator']['support'] == (0, 1, 2, 3, 4))
    whole = result['whole_cell_evaluation']
    check('whole-cell correlated surplus lower is onequarter',
          max(whole['positive_surplus'][0], whole['negative_surplus'][0]) == F(1, 4))
    check('only final whole-cell gate supplies exclusion',
          whole['verdict'] == 'excluded' and result['proposal_coefficients_are_rational_surrogates'])
    check('generic attempt makes no optical or physical claim',
          not result['optical_source_binding_verified'] and not result['physical_existence_proved'] and
          not result['selected_support_completeness_claimed'])
    check('complete caller context replays', verify_cofactor_cell_attempt(*args, result))
    prior_padding = cofactor_cell_attempt(*args, prefer_optical_padding=False)
    check('prior-only padding remains sound but inconclusive on whole interval',
          prior_padding['proposal']['status'] == 'support_found' and
          not prior_padding['whole_cell_exclusion_proved'] and prior_padding['verdict'] == 'unresolved')
    check('inconclusive attempt does not report feasible', not prior_padding['physical_existence_proved'])
    shifted = cofactor_cell_attempt(*args, proposal_inputs={'q': F(1, 2)})
    check('another caller proposal point retains whole-cell exclusion', shifted['whole_cell_exclusion_proved'])
    check('caller proposal is verifier-bound', not verify_cofactor_cell_attempt(*args, shifted) and
          verify_cofactor_cell_attempt(*args, shifted, proposal_inputs={'q': F(1, 2)}))
    arithmetic_cap = cofactor_cell_attempt(*args, max_operations=0)
    check('proposal arithmetic exhaustion supplies no exclusion',
          arithmetic_cap['status'] == 'unresolved' and arithmetic_cap['proposal'] is None and
          not arithmetic_cap['whole_cell_exclusion_proved'])
    pivot_cap = cofactor_cell_attempt(*args, max_pivots=0)
    check('unfinished proposal LP supplies no whole-cell proof',
          not pivot_cap['whole_cell_exclusion_proved'] and pivot_cap['whole_cell_evaluation'] is None)
    polynomial_cap = cofactor_cell_attempt(*args, max_polynomial_operations=0)
    check('whole-cell compilation cap discards proposed point exclusion',
          polynomial_cap['proposal']['status'] == 'support_found' and
          polynomial_cap['status'] == 'unresolved' and not polynomial_cap['whole_cell_exclusion_proved'])
    equality = cofactor_cell_attempt(dag, box, rows, target, (F(1, 6),)*5, native)
    check('zero whole-cell boundary remains unresolved', not equality['whole_cell_exclusion_proved'])
    feasible = cofactor_cell_attempt(dag, box, rows, (0,)*5, noise, native)
    check('nonseparating proposal stays unresolved rather than feasible',
          feasible['status'] == 'unresolved' and not feasible['physical_existence_proved'])
    for label, changed in (
        ('targets', (dag, box, rows, (0, 2, 0, 0, 0), noise, native)),
        ('inputbox', (dag, {'q': (-2, 2)}, rows, target, noise, native)),
        ('allowances', (dag, box, rows, target, (F(1, 9),)*5, native)),
        ('nativebox', (dag, box, rows, target, noise, ((51, 200),)+native[1:])),
    ):
        check('foreign caller context rejected ' + label, not verify_cofactor_cell_attempt(*changed, result))
    check('changed threshold rejected', not verify_cofactor_cell_attempt(*args, result, profile_threshold=F(1, 10)))
    check('changed required precision rejected', not verify_cofactor_cell_attempt(*args, result, bits=64))
    for field, value in (('physical_existence_proved', True), ('whole_cell_exclusion_proved', False),
                         ('optical_source_binding_verified', True)):
        forged = deepcopy(result); forged[field] = value
        check('forged derived field rejected ' + field, not verify_cofactor_cell_attempt(*args, forged))
    for point in ({'q': 2}, {'q': (-F(1, 2), F(1, 2))}):
        try: cofactor_cell_attempt(*args, proposal_inputs=point)
        except ValueError: check('invalid proposal point rejected ' + str(point), True)
        else: raise AssertionError('Invalid proposal accepted')
    paths = ('risley_lattice/cofactor_cell_pipeline_2026_09_27.py',
        'risley_lattice/cofactor_support_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'paper/COFACTOR_CELL_PIPELINE_2026_09_27.md',
        'experiments/cofactor_cell_pipeline_control_2026_09_27.py')
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        whole_interval_surplus_lower='1/4', prior_only_padding_excludes=False,
        optical_evaluations=0, optical_records_instantiated=0, physical_existence_proved=False,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path = ROOT/'experiments/results/universal_attack_2026_09_27/cofactor_cell_pipeline_control.json'
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', checks=len(checks), report=str(path))))


if __name__ == '__main__': main()

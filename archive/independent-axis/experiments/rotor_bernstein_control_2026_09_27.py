"""Exact nonoptical controls for cancellation-preserving rotor cell bounds."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.rotor_bernstein_2026_09_27 import (
    squared_norm_polynomials, norm_enclosure, supported_rhs_cut,
    verify_supported_rhs_cut, verify_cell_exclusion,
)
from risley_lattice.rotor_cell_exclusion import rows_at
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork


def evaluate(p, x):
    out = F(0)
    for coefficient in reversed(p):
        out = out*x+coefficient
    return out


def actual_norm(rows, weights, h):
    instantiated = rows_at(rows, h)
    x, y = (sum((w*instantiated[i][j] for i, w in weights), F(0)) for j in (0, 1))
    return x*x+y*y


def main():
    checks = []
    def check(name, condition):
        checks.append(dict(name=name, passed=bool(condition)))
        if not condition:
            raise AssertionError(name)

    rng = random.Random(270927)
    comparisons = 0
    strict_improvements = 0
    for trial in range(100):
        rows = [(rng.randrange(7), F(rng.randrange(-3, 4), 3),
                 F(rng.randrange(-3, 4), 4), F(0)) for _ in range(rng.randrange(1, 6))]
        weights = tuple((i, F(rng.randrange(1, 4), 2)) for i in range(len(rows)))
        a, b = sorted((F(rng.randrange(-10, 11), 12), F(rng.randrange(-10, 11), 12)))
        polynomials = squared_norm_polynomials(rows, weights)
        enclosure = norm_enclosure(rows, (a, b), weights)
        strict_improvements += enclosure['squared_norm_upper'] < enclosure['baseline_squared_norm_upper']
        for sample in range(11):
            h = a+(b-a)*F(sample, 10)
            norm = actual_norm(rows, weights, h)
            rational = evaluate(polynomials['numerator'], h)/evaluate(polynomials['denominator'], h)
            check(f'pair-polynomial identity {trial}:{sample}', rational == norm)
            check(f'closed-cell rational-point enclosure {trial}:{sample}', norm <= enclosure['squared_norm_upper'])
            comparisons += 1
        check(f'old bound retained {trial}', enclosure['squared_norm_upper'] <= enclosure['baseline_squared_norm_upper'])
        leaves = enclosure['leaves']
        check(f'closed subdivision covers interval {trial}',
              leaves[0]['interval'][0] == a and leaves[-1]['interval'][1] == b
              and all(left['interval'][1] == right['interval'][0] for left, right in zip(leaves, leaves[1:])))

    interval = (-F(1, 100), F(1, 100))
    rows = [(20, 1, 0, 0), (21, -1, 0, 0), (22, 1, 0, 0)]
    weights = ((0, F(1)), (1, F(2)), (2, F(1)))
    bound = norm_enclosure(rows, interval, weights)
    check('second-order normal cancellation has exact endpoint maximum', bound['squared_norm_upper'] == F(16, 100020001))
    check('more than twenty thousand fold squared-bound improvement',
          bound['baseline_squared_norm_upper'] > 20000*bound['squared_norm_upper'])
    shifted = [(k+10**9, c, s, b) for k, c, s, b in rows]
    check('large common index irrelevant', norm_enclosure(shifted, interval, weights)['squared_norm_upper'] == bound['squared_norm_upper'])
    zero = norm_enclosure([(3, 1, 2, 0), (3, -1, -2, 0)], interval, ((0, 1), (1, 1)))
    check('equal-index cancellation exactly zero', zero['squared_norm_upper'] == 0)
    interior = norm_enclosure([(0, 1, 0, 0), (2, 1, 0, 0)], (-F(1, 2), F(1, 2)), ((0, 1), (1, 1)))
    check('interior maximum retained', interior['squared_norm_upper'] >= 4)
    limited = norm_enclosure(rows, interval, weights, max_degree=2)
    check('degree cap returns sound original bound', limited['termination'] == 'degree_limit'
          and limited['squared_norm_upper'] == bound['baseline_squared_norm_upper'])
    bit_limited = norm_enclosure(rows, interval, weights, max_rational_bits=2)
    check('bit cap returns sound original bound', bit_limited['termination'] == 'rational_bit_limit'
          and bit_limited['squared_norm_upper'] == bound['baseline_squared_norm_upper'])
    cut = supported_rhs_cut(rows, 1, interval, weights)
    check('fresh cut accepted against actual problem', verify_supported_rhs_cut(rows, 1, interval, weights, cut))
    check('falsified stronger lower rejected', not verify_supported_rhs_cut(rows, 1, interval, weights, dict(cut, lower=cut['lower']+F(1, 1000000))))
    check('foreign widened speed domain rejected', not verify_supported_rhs_cut(rows, 1, (-F(1, 10), F(1, 10)), weights, cut))
    check('foreign smaller claimed radius rejected on actual larger radius', not verify_supported_rhs_cut(rows, 4, interval, weights, cut))
    check('foreign weights rejected', not verify_supported_rhs_cut(rows, 1, interval, ((0, 1), (1, 1), (2, 1)), cut))
    cert = dict(kind='rotor_bernstein_exclusion', multipliers=weights)
    negative = [(k, c, s, -F(1, 1000)) for k, c, s, _ in rows]
    check('whole continuous cell strict exclusion', verify_cell_exclusion(negative, 1, interval, cert))
    check('forged claimed norm cannot exclude compatible zero RHS',
          not verify_cell_exclusion(rows, 1, interval, dict(cert, squared_norm_upper=-1)))

    # One declared shared coefficient, with all other seventeen coordinates
    # free. This is a nonoptical algebraic control, never hardware recovery.
    names = ['shared_p']+['shared_'+str(i) for i in range(1, 18)]
    p = P.variable(0)
    # All three RHS functions are p-2, hence their weighted sum is4p-8.
    new_constraint = Constraint('cancellation_preserved', 4*p-8-cut['lower'], 'ge')
    network = PolynomialContractorNetwork(names, [new_constraint], shared_indices=range(18))
    box = [(F(1), F(3))]+[(F(-5), F(5))]*17
    contracted = network.contract(box)
    check('correlated cut reaches within .000101 of2', contracted['box'][0][0] > F(2)-F(101, 1000000))
    check('free coordinates and zero-rotor compatible value retained',
          contracted['box'][1:] == tuple(box[1:]) and contracted['box'][0][0] <= 2 <= contracted['box'][0][1])
    rejected = network.contract([(F(1), F(1999, 1000))]+box[1:])
    check('new cut excludes whole shared p<=1.999 cell', rejected['status'] == 'excluded')
    from risley_lattice.rotor_cell_exclusion import supported_rhs_cut as old_cut
    old = old_cut(rows, 1, interval, weights)
    old_network = PolynomialContractorNetwork(names, [Constraint('old_cut', 4*p-8-old['lower'], 'ge')], shared_indices=range(18))
    survived = old_network.contract([(F(1), F(1999, 1000))]+box[1:])
    check('old cut cannot exclude that cell', survived['status'] == 'unresolved')

    sources = [ROOT/'risley_lattice/rotor_bernstein_2026_09_27.py',
               ROOT/'risley_lattice/rotor_cell_exclusion.py',
               ROOT/'risley_lattice/rotor_disk_feasibility.py',
               ROOT/'risley_lattice/polynomial_contractors.py', Path(__file__)]
    report = dict(status='PASS', checks=checks, rational_point_comparisons=comparisons,
                  random_cells=100, strict_improvement_cells=strict_improvements,
                  cancellation_example=bound, shared_contracted=contracted,
                  old_survivor=survived, new_rejection=rejected,
                  optical_records_evaluated=0, hardware_recovery_demonstrated=False,
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources})
    output = ROOT/'experiments/results/universal_attack_2026_09_27/rotor_bernstein_control.json'
    output.write_text(json.dumps(report, default=str, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', checks=len(checks), rational_point_comparisons=comparisons,
                         strict_improvement_cells=strict_improvements,
                         bound_improvement=float(bound['baseline_squared_norm_upper']/bound['squared_norm_upper']),
                         optical_records_evaluated=0)))


if __name__ == '__main__':
    main()

"""Independent nonoptical bridge: continuous rotor cut to shared contraction."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.rotor_cell_exclusion import supported_rhs_cut


def main():
    checks = []
    def check(name, okay):
        checks.append(dict(name=name, passed=bool(okay)))
        if not okay:
            raise AssertionError(name)

    # p is a synthetic shared coefficient. The other seventeen coordinates
    # are retained and free; none is a supplied or recovered optical truth.
    names = ['p']+['shared_'+str(i) for i in range(1, 18)]
    variables = [P.variable(i) for i in range(18)]
    p = variables[0]
    directions = [(20, 1, 0, 0), (21, -1, 0, 0)]
    interval = (F(-1, 100), F(1, 100))
    cut = supported_rhs_cut(directions, 1, interval, ((0, 1), (1, 1)))
    # Exact substitution of the declared RHS relations preserves correlation.
    rhs = (p-2, p-2)
    combined = sum((weight*rhs[index] for index, weight in cut['multipliers']), P.constant(0))
    inequality = combined-cut['lower']
    constraints = [Constraint('each_row_support', p-1, 'ge'),
                   Constraint('shared_rotor_cut', inequality, 'ge')]
    network = PolynomialContractorNetwork(names, constraints, shared_indices=range(18))
    bounds = [(F(1), F(3))]+[(F(-5), F(5))]*17
    result = network.contract(bounds, include_events=True)
    expected_lower = 2+cut['lower']/2
    check('Whole continuous speed cut contracts shared parameter exactly',
          result['status'] == 'unresolved' and result['box'][0] == (expected_lower, F(3)))
    check('Shared lower endpoint exceeds independent-row bound by more than .98',
          expected_lower-F(1) > F(49, 50))
    check('All eighteen shared coordinates retained with other ranges unchanged',
          len(result['box']) == 18 and result['shared_indices'] == tuple(range(18))
          and result['box'][1:] == tuple(bounds[1:]))
    check('Feasible zero normal at p=2 is retained', result['box'][0][0] <= 2 <= result['box'][0][1])
    excluded = network.contract([(F(1), F(19, 10))]+bounds[1:])
    check('Entire p<=1.9 speed cell excluded', excluded['status'] == 'excluded')
    untouched = network.contract(bounds, max_steps=0)
    check('Resource-limited bridge preserves uncertainty', untouched['status'] == 'unresolved'
          and untouched['box'] == tuple(bounds))

    # More general affine cancellation is checked as a polynomial identity,
    # independently of any interval proposal or floating arithmetic.
    alternate_rhs = (p+variables[1]-2, p-variables[1]-2)
    alternate = sum((weight*alternate_rhs[index] for index, weight in cut['multipliers']), P.constant(0))
    check('Opposing shared-coordinate dependence cancels exactly before contraction',
          alternate.terms == (2*p-4).terms and alternate.support == (0,))

    sources = [ROOT/'risley_lattice/rotor_cell_exclusion.py',
               ROOT/'risley_lattice/polynomial_contractors.py', ROOT/'risley_lattice/algebraic_graph.py',
               ROOT/'risley_lattice/poly_dual.py', ROOT/'risley_lattice/validated_arithmetic.py', Path(__file__)]
    report = dict(status='PASS', controls=checks, cut=cut, contracted=result,
                  excluded=excluded, optical_records_evaluated=0,
                  optical_hardware_contraction_claimed=False, full18_recovery_supplied=False,
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sources})
    out = ROOT/'experiments/results/universal_attack_2026_09_27/rotor_contractor_integration.json'
    out.write_text(json.dumps(report, default=str, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', controls=len(checks), shared_lower=str(expected_lower),
                         optical_records_evaluated=0)))


if __name__ == '__main__':
    main()

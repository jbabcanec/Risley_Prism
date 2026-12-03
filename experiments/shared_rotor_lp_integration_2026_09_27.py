"""Nonoptical three-way integration: rotor cancellation, shared graph, verified LP."""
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
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor
from risley_lattice.rotor_bernstein_2026_09_27 import supported_rhs_cut, verify_supported_rhs_cut
from risley_lattice.rotor_cell_exclusion import supported_rhs_cut as old_supported_rhs_cut


def main():
    checks = []
    def check(name, value):
        checks.append(dict(name=name, passed=bool(value)))
        if not value:
            raise AssertionError(name)

    # p and t are unknown shared algebraic coefficients. These are not an
    # optical observation, hardware truth, or synthesized physical trajectory.
    names = ['p', 't']+['shared_'+str(i) for i in range(2, 18)]+['rhs0', 'rhs1', 'rhs2']
    p, t = P.variable(0), P.variable(1)
    b0, b1, b2 = [P.variable(i) for i in (18, 19, 20)]
    constraints = [Constraint('shared_rhs0', b0-p-t+2, 'eq'),
                   Constraint('shared_rhs1', b1-p+2, 'eq'),
                   Constraint('shared_rhs2', b2-p+t+2, 'eq')]
    box = [(F(1), F(3)), (F(-1), F(1))]+[(F(-5), F(5))]*16+[(F(-2), F(2))]*3
    rows = [(20, 1, 0, 0), (21, -1, 0, 0), (22, 1, 0, 0)]
    weights = ((0, F(1)), (1, F(2)), (2, F(1)))
    speed = (-F(1, 100), F(1, 100))
    cut = supported_rhs_cut(rows, 1, speed, weights)
    check('new rotor cut independently rebound to actual cell', verify_supported_rhs_cut(rows, 1, speed, weights, cut))
    old = old_supported_rhs_cut(rows, 1, speed, weights)
    new_constraint = Constraint('local_rotor_support', b0+2*b1+b2-cut['lower'], 'ge')
    old_constraint = Constraint('local_old_support', b0+2*b1+b2-old['lower'], 'ge')
    baseline_network = PolynomialContractorNetwork(names, constraints, shared_indices=range(18))
    interval = baseline_network.contract(box)
    with_cut_network = PolynomialContractorNetwork(names, constraints+[new_constraint], shared_indices=range(18))
    interval_with_cut = with_cut_network.contract(box)
    check('plain interval propagation leaves shared p width2', interval['box'][0] == (1, 3))
    check('even new rotor cut alone loses correlation under interval propagation', interval_with_cut['box'][0] == (1, 3))
    lp = VerifiedLPContractor.from_network(baseline_network)
    baseline_lp = lp.contract(interval['box'], coordinates=(0,), include_events=True)
    weak = lp.contract(interval['box'], extra_constraints=(old_constraint,), coordinates=(0,), include_events=True)
    strong = lp.contract(interval['box'], extra_constraints=(new_constraint,), coordinates=(0,), include_events=True)
    check('LP without rotor cut leaves shared p unchanged', baseline_lp['box'][0] == (1, 3))
    check('old rotor cut plus LP captures shared cancellation', F(198, 100) < weak['box'][0][0] < F(199, 100))
    check('new rotor cut plus LP reaches within .000101 of2', strong['box'][0][0] > F(2)-F(101, 1000000))
    check('certified new p bound materially stronger than old', strong['box'][0][0]-weak['box'][0][0] > F(14, 1000))
    check('all original coordinates retained and sixteen unrelated shared ranges unchanged',
          strong['retained_coordinate_count'] == 21 and strong['shared_indices'] == tuple(range(18))
          and strong['box'][2:18] == tuple(box[2:18]))
    check('compatible zero rotor p2,t0 retained', strong['box'][0][0] <= 2 <= strong['box'][0][1]
          and strong['box'][1][0] <= 0 <= strong['box'][1][1])
    narrow = list(interval['box'])
    narrow[0] = (F(1), F(1999, 1000))
    rejected = lp.contract(narrow, extra_constraints=(new_constraint,), coordinates=(0,), include_events=True)
    old_survivor = lp.contract(narrow, extra_constraints=(old_constraint,), coordinates=(0,), include_events=True)
    check('joint new cut excludes whole p<=1.999 continuous-speed cell', rejected['status'] == 'excluded')
    check('old bound plus LP cannot exclude that cell', old_survivor['status'] == 'unresolved')
    check('exclusion carries independently verified negative zero upper bound',
          rejected['exclusion']['method'] == 'verified_zero_upper'
          and F(**{k: int(v) for k,v in rejected['exclusion']['certificate']['exact_bound'].items()}) < 0)
    limited = lp.contract(interval['box'], extra_constraints=(new_constraint,), max_proposals=0)
    check('zero LP budget retains every unresolved point', limited['status'] == 'unresolved'
          and limited['box'] == interval['box'])
    # Local cuts must not persist after this call or contaminate a new cell.
    after = lp.contract(interval['box'], coordinates=(0,))
    check('child-local extra cut is absent on subsequent uncut call', after['box'][0] == (1, 3))

    outputs = dict(interval_only=interval, interval_with_cut=interval_with_cut,
                   uncut_lp=baseline_lp, old_cut_lp=weak, new_cut_lp=strong,
                   excluded_cell=rejected, old_cut_survivor=old_survivor,
                   zero_budget=limited, after_cut_lifetime=after)
    sources = [ROOT/'risley_lattice/rotor_bernstein_2026_09_27.py',
               ROOT/'risley_lattice/rotor_cell_exclusion.py',
               ROOT/'risley_lattice/polynomial_contractors.py',
               ROOT/'risley_lattice/verified_lp_contractor_2026_09_27.py',
               ROOT/'risley_lattice/polynomial_lp.py', ROOT/'risley_lattice/poly_dual.py', Path(__file__)]
    report = dict(status='PASS', checks=checks, results=outputs,
                  optical_records_evaluated=0, physical_recovery_trials=0,
                  hardware_contraction_demonstrated=False,
                  scope='Synthetic shared-coefficient network with three correlated rotor RHS variables',
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources})
    path = ROOT/'experiments/results/universal_attack_2026_09_27/shared_rotor_lp_integration.json'
    path.write_text(json.dumps(report, default=str, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', checks=len(checks),
                         interval_shared_lower=str(interval_with_cut['box'][0][0]),
                         old_lp_shared_lower=float(weak['box'][0][0]),
                         new_lp_shared_lower=float(strong['box'][0][0]),
                         excluded_cell=rejected['status'], optical_records_evaluated=0)))


if __name__ == '__main__':
    main()

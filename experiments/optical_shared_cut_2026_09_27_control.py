"""Exact shared-material energy algebra and relaxation controls; no optics."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import sympy as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint as C
from risley_lattice.optical_shared_cut_2026_09_27 import (
    hardware_energy_constraints, shared_optical_energy_cuts, constraints_for_cell)
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.polynomial_lp import build_relaxation
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor


def evaluate(polynomial, point):
    # Exact evaluation only of abstract hardware polynomials or LP rows,
    # never an optical graph/state/forward relation.
    return sum((a*S.prod(point[j] for j in monomial)
                for monomial, a in polynomial.terms.items()), F(0))


def main():
    checks = []
    def check(name, result):
        assert result, name
        checks.append(name)
    Q, V, B, x, u, t, n, D, E, kappa, R2 = S.symbols('Q V B x u t n D E kappa R2', real=True)
    check('incoming_rotation_energy_identity', S.expand(
        (Q*B-V*x)**2+(Q*x+V*B)**2-(Q*Q+V*V)*(B*B+x*x)) == 0)
    check('outgoing_rotation_energy_identity', S.expand(
        (Q*t-V*u)**2+(Q*u+V*t)**2-(Q*Q+V*V)*(u*u+t*t)) == 0)
    check('upper_gain_nonnegative_defect_factor', S.expand(
        R2*kappa-(D-E)**2-2*E*(D-E)-(R2*kappa-D*D+E*E)) == 0)
    LL, UU, sine2 = S.symbols('L U sine2', nonnegative=True)
    low, high = (n-1)**2*sine2, (n*n-1)*sine2
    check('division_free_material_cut_positive_combination', S.expand(
        UU*(n+1)-LL*(n-1)-((n+1)*(UU-low)+(n-1)*(high-LL))) == 0)
    a2 = S.symbols('a2', nonnegative=True)
    check('lower_energy_hardware_polynomial', S.simplify(
        (1+a2)*(UU-(n-1)**2*a2/(1+a2))
        -(UU*(1+a2)-a2*(n*n-2*n+1))) == 0)
    check('upper_energy_hardware_polynomial', S.simplify(
        (1+a2)*((n*n-1)*a2/(1+a2)-LL)
        -(a2*(n*n-1)-LL*(1+a2))) == 0)

    # Actual source graph construction is symbolic only. No graph equation
    # is evaluated at a state and no optical graph is contracted.
    graph = build_reduced_transfer_graph(2)
    graph_bounds = dict(graph.rational_bounds)
    for prism in range(3):
        proof = shared_optical_energy_cuts(graph, graph_bounds, prism_index=prism)
        check(f'physical_order_{prism}_source_identities_checked',
              proof['status'] == 'ready' and len(proof['verified_source_identities']) == 41)
        check(f'physical_order_{prism}_replayed_on_original_cell',
              len(constraints_for_cell(graph, graph_bounds, proof)) == 3)
        check(f'physical_order_{prism}_all18_unknowns_retained',
              proof['shared_indices'] == tuple(range(18)) and not proof['glass_fixed'])
        check(f'physical_order_{prism}_hardware_only_quadratic_cuts',
              all(c.polynomial.degree <= 2 and set(c.polynomial.support)
                  <= {9+prism, graph.variable_names.index(f'a2_{prism}'),
                      graph.variable_names.index(f'kappa_{prism}')}
                  for c in proof['constraints']))
    indices = {name: i for i, name in enumerate(graph.variable_names)}
    cell = dict(graph_bounds)
    coordinate = indices['prism_0_0_0_u']
    cell[coordinate] = (F(-1, 2), F(1, 2))
    proof = shared_optical_energy_cuts(graph, cell, prism_index=0)
    check('source_cell_cannot_be_broadened_for_reuse', constraints_for_cell(graph, graph_bounds, proof) is None)
    child = dict(cell); child[coordinate] = (F(-1, 4), F(1, 4))
    check('source_cut_reusable_on_contained_child', constraints_for_cell(graph, child, proof) is not None)
    corrupt = deepcopy(proof); corrupt['maximum_energy_lower'] += 1
    check('corrupt_energy_bound_rejected', constraints_for_cell(graph, cell, corrupt) is None)
    corrupt = deepcopy(proof)
    c = corrupt['constraints'][2]
    corrupt['constraints'] = corrupt['constraints'][:2]+(C(c.label, c.polynomial+1, 'ge'),)
    check('corrupt_exported_material_cut_rejected', constraints_for_cell(graph, cell, corrupt) is None)
    for label in ('prism_0_0_0_B:root', 'prism_1_1_0:gain_invariant', 'rotor_norm_0_1'):
        changed = deepcopy(graph)
        pos = next(j for j, c in enumerate(changed.equalities) if c.label == label)
        original = changed.equalities[pos]
        changed.equalities[pos] = C(label, original.polynomial+1, original.relation)
        check('altered_source_'+label+'_rejected',
              shared_optical_energy_cuts(changed, graph_bounds, prism_index=0)['status'] == 'unresolved')
    changed = deepcopy(graph); changed.equalities.append(C('unrelated_new_constraint', P.constant(0), 'eq'))
    check('stale_source_fingerprint_rejected', constraints_for_cell(changed, cell, proof) is None)
    check('bad_sample_indices_unresolved',
          shared_optical_energy_cuts(graph, graph_bounds, sample_indices=(True,))['status'] == 'unresolved')

    # This is a hardware/energy-envelope algebraic control, not a generated
    # optical state or observations. The two energies need not be equal.
    intervals = ((F(0), F(1, 100)), (F(7, 100), F(1, 5)))
    energy = hardware_energy_constraints(9, 18, 19, intervals)
    check('different_sample_energy_ranges_not_intersected',
          energy['maximum_energy_lower'] == F(7, 100)
          and energy['minimum_energy_upper'] == F(1, 100)
          and len(energy['constraints']) == 3)
    names = [f'shared_{i}' for i in range(18)]+['wedge_square', 'glass_contrast']
    nn, aa, aa2, kk = map(P.variable, (9, 3, 18, 19))
    base = (C('wedge_square', aa2-aa*aa, 'eq'), C('glass_contrast', kk-nn*nn+1, 'eq'))
    box = [(F(-1), F(1)) for _ in names]
    box[9], box[3] = (F(13, 10), F(9, 5)), (-F(1, 3), F(1, 3))
    box[18], box[19] = (F(0), F(1, 9)), (F(69, 100), F(56, 25))
    weak_graph = SimpleNamespace(variable_names=names, equalities=base, inequalities=energy['constraints'][:2])
    lp = build_relaxation(weak_graph, box)
    proposed = lp.propose_bound(9, sense='upper', include_witness=True)
    point = tuple(F(value).limit_denominator(1000000) for value in proposed['solution'])
    check('exact_rational_relaxation_point_satisfies_all_equalities',
          all(sum(a*point[j] for j, a in row.items()) == rhs for row, rhs in zip(lp.eq_rows, lp.eq_rhs)))
    check('exact_rational_relaxation_point_satisfies_all_inequalities',
          all(sum(a*point[j] for j, a in row.items()) <= rhs for row, rhs in zip(lp.ub_rows, lp.ub_rhs))
          and all(lo <= value <= hi for value, (lo, hi) in zip(point, lp.bounds)))
    admitted_index = lp.centers[9]+lp.scales[9]*point[9]
    check('ordinary_McCormick_relaxation_admits_97_over_55_index', admitted_index == F(97, 55))
    check('new_material_cut_excludes_that_exact_relaxation_point',
          F(1, 100)*(admitted_index+1)-F(7, 100)*(admitted_index-1) == -F(71, 2750))
    net = PolynomialContractorNetwork(names, base+energy['constraints'], shared_indices=range(18))
    narrowed = VerifiedLPContractor.from_network(net).contract(box, coordinates=(9,), max_proposals=3)
    check('verified_LP_material_bound_reaches_four_thirds',
          narrowed['status'] == 'unresolved' and F(4, 3) <= narrowed['box'][9][1] < F(4, 3)+F(1, 10**12))
    check('all_shared_unknown_coordinates_retained_in_energy_control',
          narrowed['shared_indices'] == tuple(range(18)) and len(narrowed['box']) == 20
          and all(narrowed['box'][j] == box[j] for j in range(18) if j != 9))
    # A zero-wedge formal hardware point satisfies every zero-energy cut.
    zero = hardware_energy_constraints(9, 18, 19, ((0, 0), (0, 0)))
    abstract = [F(0)]*20
    abstract[9], abstract[19] = F(3, 2), F(5, 4)
    check('zero_wedge_does_not_fix_glass_speed_or_phase',
          all(evaluate(c.polynomial, abstract) == 0 for c in zero['constraints'])
          and all(not set(c.polynomial.support).intersection(range(9)) for c in zero['constraints']))

    report = dict(status='PASS', exact_control_count=len(checks), checks=checks,
        ordinary_LP_admitted_glass_index=str(admitted_index),
        new_cut_glass_upper='4/3', relaxed_point_violation='-71/2750',
        exact_lifted_relaxation_point=[str(value) for value in point],
        relaxed_point_is_not_a_physical_state=True,
        source_graph_equations_evaluated=0, optical_graphs_contracted=0,
        optical_record_evaluations=0, physical_state_evaluations=0,
        full18_recovery_supplied=False)
    sources = (Path(__file__), ROOT/'risley_lattice/optical_shared_cut_2026_09_27.py',
               ROOT/'risley_lattice/reduced_transfer_graph.py', ROOT/'risley_lattice/polynomial_lp.py')
    report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    path = ROOT/'experiments/results/constructive_turbo_2026_09_27/optical_shared_cut_2026_09_27.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f'PASS: {len(checks)} exact shared optical-energy controls; material upper 97/55 -> 4/3.')
    print(path)


if __name__ == '__main__':
    main()

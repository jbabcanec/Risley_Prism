"""Independent joint-driver review: global budgets and source constraints.

Only abstract rational polynomial networks are contracted. No optical graph,
sampled state, forward model, observations, or physical inverse is evaluated.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint as C
from risley_lattice.joint_cell_2026_09_27 import JointCellContractor
from risley_lattice.poly_dual import verify_bound


def graph(constraints=()):
    names = [f'unknown_shared_{i}' for i in range(18)]
    return SimpleNamespace(variable_names=names, physical_names=names[:],
        n_samples=1, dt=F(1, 20), priors=[],
        rational_bounds={i: (F(0), F(1)) for i in range(18)},
        equalities=[c for c in constraints if c.relation == 'eq'],
        inequalities=[c for c in constraints if c.relation != 'eq'])


def zero_dual(lp, index, sense, time_limit):
    return dict(certificate=verify_bound({} if index is None else {index: 1},
        lp.eq_rows, lp.eq_rhs, lp.ub_rows, lp.ub_rhs, lp.bounds,
        [0]*len(lp.eq_rows), [0]*len(lp.ub_rows), sense=sense))


def contains(box, point):
    return box is not None and all(lo <= value <= hi for (lo, hi), value in zip(box, point))


def main():
    checks = []
    def check(name, result):
        assert result, name
        checks.append(name)

    # A shared ledger survives every CID child: 2 calls, then 1, then none.
    source = graph()
    root = tuple(source.rational_bounds.values())
    calls = []
    def recorded(lp, index, sense, limit):
        calls.append((lp.centers[0], index, sense))
        return zero_dual(lp, index, sense, limit)
    out = JointCellContractor(source, rotors=()).contract(root,
        max_rounds=3, max_constraint_visits=0, max_rotor_calls=0, max_cut_calls=0,
        max_lp_proposals=3, max_lp_proposals_per_pass=2, lp_coordinates=(0, 1),
        lp_proposer=recorded, cid_coordinate=0, cid_slices=4, include_events=True)
    check('one_global_LP_budget_across_CID_children',
          len(calls) == out['used']['lp_proposals'] == 3)
    check('per_pass_LP_cap_honored_before_next_CID_child',
          [c[0] for c in calls] == [F(1, 8), F(1, 8), F(3, 8)])
    check('unprocessed_CID_children_retained_in_hull',
          out['status'] == 'unresolved' and out['box'] == root
          and len(out['surviving_cid_boxes']) == 4)
    check('closed_CID_boundaries_cover_parent',
          all(a[0][1] == b[0][0] for a, b in zip(out['surviving_cid_boxes'], out['surviving_cid_boxes'][1:])))
    check('all_eighteen_unknown_ranges_retained',
          out['retained_coordinate_count'] == 18 and out['shared_indices'] == tuple(range(18))
          and out['box'][1:] == root[1:])
    check('budget_is_not_feasibility', not out['physical_existence_claimed']
          and out['termination'] == 'resource_limit')

    x, y = P.variable(0), P.variable(1)
    constrained = graph((C('shared_difference', x-y, 'eq'), C('shared_sum', x+y-1, 'eq')))
    truth = (F(1, 2), F(1, 2))+(F(0),)*16
    visit = JointCellContractor(constrained, rotors=()).contract(root,
        max_rounds=2, max_constraint_visits=3, max_constraint_visits_per_pass=2,
        max_lp_proposals=0, cid_coordinate=0, cid_slices=4)
    check('constraint_visit_budget_global_across_CID', visit['used']['constraint_visits'] <= 3)
    check('partially_visited_children_preserve_exact_compatible_point', contains(visit['box'], truth))

    # Source constraints supplied outside graph.equalities must enter the LP.
    base = graph((C('shared_difference', x-y, 'eq'),))
    supplied = C('source_constraint_kept', x+y-1, 'eq')
    captured = []
    def exact_linear(lp, index, sense, limit):
        # The actual normalized equalities imply z0=z1=0. Build an exact
        # dual with SymPy, then let the adapter independently rebind it.
        import sympy as S
        objective = {} if index is None else {index: 1}
        matrix = S.Matrix([[S.Rational(row.get(j, F(0))) for row in lp.eq_rows]
                           for j in range(len(lp.names))])
        vector = S.Matrix([objective.get(j, F(0)) for j in range(len(lp.names))])
        if index is None:
            multipliers = [F(0)]*len(lp.eq_rows)
        else:
            solution, symbols = matrix.gauss_jordan_solve(vector)
            solution = solution.subs({symbol: 0 for symbol in symbols})
            multipliers = [F(int(value.p), int(value.q)) for value in solution]
        captured.append((len(lp.eq_rows), tuple(lp.names)))
        return dict(certificate=verify_bound(objective, lp.eq_rows, lp.eq_rhs,
            lp.ub_rows, lp.ub_rhs, lp.bounds, multipliers, [0]*len(lp.ub_rows), sense=sense))
    source_bound = JointCellContractor(base, (supplied,), rotors=()).contract(root,
        max_rounds=1, max_constraint_visits=0, max_lp_proposals=5,
        max_lp_proposals_per_pass=5, lp_coordinates=(0, 1), lp_proposer=exact_linear)
    check('supplied_source_constraint_enters_actual_LP',
          captured and all(count == 2 for count, names in captured)
          and source_bound['supplied_constraint_count'] == 2)
    check('LP_joint_source_correlation_updates_both_shared_unknowns',
          source_bound['box'][0] == source_bound['box'][1] == (F(1, 2), F(1, 2))
          and source_bound['box'][2:] == root[2:])

    # An in-flight source mutation invalidates the entire old-source result.
    mutable = graph((C('shared_difference', x-y, 'eq'),))
    driver = JointCellContractor(mutable, (supplied,), rotors=())
    def mutate_source(lp, index, sense, limit):
        if len(mutable.equalities) == 1:
            mutable.equalities.append(C('late_source_change', P.constant(-1), 'eq'))
        return exact_linear(lp, index, sense, limit)
    stale = driver.contract(root, max_rounds=1, max_constraint_visits=0,
        max_lp_proposals=5, max_lp_proposals_per_pass=5, lp_coordinates=(0, 1), lp_proposer=mutate_source)
    check('mid_proposal_source_mutation_restores_unprocessed_parent',
          stale['status'] == 'unresolved' and stale['termination'] == 'source_graph_changed'
          and stale['box'] == root)
    check('stale_source_result_does_not_claim_old_tightening', stale['changed_indices'] == [])

    # Failed numerical proposals use budget but cannot drop a child.
    failures = []
    def unavailable(*args):
        failures.append(1)
        raise RuntimeError('synthetic LP proposal unavailable')
    failed = JointCellContractor(source, rotors=()).contract(root,
        max_rounds=2, max_constraint_visits=0, max_lp_proposals=2,
        max_lp_proposals_per_pass=1, lp_coordinates=(0,), lp_proposer=unavailable,
        cid_coordinate=0, cid_slices=3)
    check('failed_proposals_count_against_same_global_budget',
          len(failures) == failed['used']['lp_proposals'] == failed['statistics']['failed_lp_proposals'] == 2)
    check('failed_LP_branches_all_survive', failed['box'] == root and len(failed['surviving_cid_boxes']) == 3)

    sources = (Path(__file__), ROOT/'risley_lattice/joint_cell_2026_09_27.py',
               ROOT/'risley_lattice/verified_lp_contractor_2026_09_27.py')
    report = dict(status='PASS', exact_control_count=len(checks), checks=checks,
        all_constraints_synthetic=True, optical_graphs_contracted=0,
        optical_record_evaluations=0, optical_forward_calls=0,
        full18_recovery_supplied=False,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    target = ROOT/'experiments/results/constructive_turbo_2026_09_27/joint_cell_lp_budget_review.json'
    target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f'PASS: {len(checks)} independent joint LP budget/source controls.')
    print(target)


if __name__ == '__main__':
    main()

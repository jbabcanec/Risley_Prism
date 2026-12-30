"""Rational shared-network/LP adapter controls; no optical observations."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint as C
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.poly_dual import verify_bound, exact_rational as q, encode_rational
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor, verify_lp_proposal

CHECKS = []


def check(name, value):
    assert value, name
    CHECKS.append(name)


def zero_duals(lp, index, sense, time_limit):
    proof = verify_bound({} if index is None else {index: 1},
        lp.eq_rows, lp.eq_rhs, lp.ub_rows, lp.ub_rhs, lp.bounds,
        [0]*len(lp.eq_rows), [0]*len(lp.ub_rows), sense=sense)
    return dict(proposal=dict(success=False, message='status deliberately untrusted'), certificate=proof)


def main():
    frozen = ('risley_lattice/polynomial_lp.py', 'risley_lattice/poly_dual.py',
              'risley_lattice/polynomial_contractors.py')
    before = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in frozen}
    names = [f'shared_hardware_{i}' for i in range(18)]+['joint_auxiliary', 'fixed_multiplier']
    h, u, c = P.variable(0), P.variable(18), P.variable(19)
    constraints = (C('same_hardware_across_relations', c*u-3*h, 'eq'),
                   C('coupled_relation', u+h-1, 'eq'))
    network = PolynomialContractorNetwork(names, constraints, shared_indices=range(18))
    adapter = VerifiedLPContractor.from_network(network)
    box = [(F(-2), F(2)) for _ in names]
    box[0] = box[18] = (F(0), F(1))
    box[3], box[19] = (F(0), F(0)), (F(3), F(3))
    original = tuple(box)
    natural = network.contract(box)
    check('natural_interval_fixed_point_loses_joint_correlation',
          natural['box'] == original and natural['termination'] == 'fixed_point')
    out = adapter.contract(box, coordinates=(0, 18), max_rounds=2, include_events=True)
    check('joint_LP_exact_shared_hardware_tightening',
          out['status'] == 'unresolved' and out['box'][0] == out['box'][18] == (F(1, 2), F(1, 2)))
    check('all_twenty_coordinates_and_eighteen_shared_indices_retained',
          len(out['box']) == out['retained_coordinate_count'] == 20
          and out['shared_indices'] == tuple(range(18))
          and out['changed_indices'] == [0, 18] and out['changed_shared_indices'] == [0])
    check('unrelated_coordinates_and_original_singletons_unchanged',
          all(out['box'][i] == original[i] for i in range(20) if i not in (0, 18)))
    check('new_singletons_eliminated_on_next_round',
          0 not in out['rounds'][1]['free_original_indices']
          and 18 not in out['rounds'][1]['free_original_indices'])
    check('input_box_unchanged', tuple(box) == original)

    # Replay every accepted event against its actual reduced problem, then
    # check an exact rational compatible point against all original rows.
    witness = [F(0) for _ in names]
    witness[0] = witness[18] = F(1, 2)
    witness[19] = F(3)
    for event in out['events']:
        free, lp, bad = adapter._reduction(event['proof_box'], adapter.constraints)
        check('accepted_bound_rebound_to_actual_LP', bad is None and verify_lp_proposal(
            lp, {'certificate': event['certificate']}, index=event['reduced_coordinate'],
            sense=event['sense']) is not None)
        lifted = lp.normalized_witness([witness[i] for i in free])
        check('exact_shared_witness_satisfies_lifted_LP',
              all(sum(a*lifted[i] for i, a in row.items()) == rhs
                  for row, rhs in zip(lp.eq_rows, lp.eq_rhs))
              and all(sum(a*lifted[i] for i, a in row.items()) <= rhs
                  for row, rhs in zip(lp.ub_rows, lp.ub_rhs)))

    # Correlated local cuts must not survive their owning contract call.
    local_base = VerifiedLPContractor(names, constraints[:1], shared_indices=range(18))
    local_cut = C('this_cell_only', h+u-1, 'ge')
    base_result = local_base.contract(box, coordinates=(0, 18))
    cut_result = local_base.contract(box, coordinates=(0, 18), extra_constraints=(local_cut,))
    again = local_base.contract(box, coordinates=(0, 18))
    check('local_cut_uses_shared_correlation', cut_result['box'][0][0] == F(1, 2)
          and cut_result['box'][18][0] == F(1, 2))
    check('local_cut_not_persisted', base_result['box'] == again['box'] == original)
    opposite = local_base.contract(box, coordinates=(0, 18),
        extra_constraints=(C('opposite_cell', 1-h-u, 'ge'),))
    hull = tuple((min(cut_result['box'][i][0], opposite['box'][i][0]),
                  max(cut_result['box'][i][1], opposite['box'][i][1])) for i in range(20))
    check('opposite_local_cut_survivor_hull_retains_parent', hull == original)

    # A new call can certify exclusion, but it has no effect on a later base call.
    empty = adapter.contract(box, coordinates=(0, 18),
                             extra_constraints=(C('inconsistent_local_cut', h-F(3, 4), 'ge'),))
    check('LP_exclusion_requires_negative_verified_zero_upper',
          empty['status'] == 'excluded' and empty['exclusion']['method'] == 'verified_zero_upper'
          and q(empty['exclusion']['certificate']['exact_bound']) < 0)
    check('local_exclusion_does_not_mutate_base_network',
          adapter.contract(box, coordinates=(0, 18))['status'] == 'unresolved')

    x, y = P.variable(0), P.variable(1)
    fixed = VerifiedLPContractor(('x', 'y'),
        (C('square', x*x-9, 'eq'), C('product', x*y-6, 'eq'),
         C('strict_true', x-2, 'gt'), C('nonzero_true', y, 'ne')), shared_indices=(0,))
    fixed_result = fixed.contract(((3, 3), (2, 2)))
    check('all_singletons_exactly_substituted_without_optimizer',
          fixed_result['status'] == 'unresolved' and fixed_result['proposal_count'] == 0
          and fixed_result['termination'] == 'all_coordinates_singleton'
          and fixed_result['box'] == ((F(3), F(3)), (F(2), F(2))))
    for label, polynomial, relation in (
        ('constant_bad_equality', x*x-8, 'eq'),
        ('constant_bad_inequality', 2-x, 'ge'),
        ('constant_bad_strict_boundary', x-3, 'gt'),
        ('constant_bad_nonzero_boundary', x-3, 'ne'),
    ):
        cut = C(label, polynomial, relation)
        answer = fixed.contract(((3, 3), (2, 2)), extra_constraints=(cut,))
        check(label, answer['status'] == 'excluded' and answer['proposal_count'] == 0
              and fixed.verify_constant_exclusion(((3, 3), (2, 2)),
                  answer['exclusion']['certificate'], extra_constraints=(cut,)))
        corrupt = dict(answer['exclusion']['certificate'], value=999)
        check(label+'_corrupt_constant_proof_rejected',
              not fixed.verify_constant_exclusion(((3, 3), (2, 2)), corrupt, extra_constraints=(cut,)))
    zero_product = VerifiedLPContractor(('x', 'y'), (C('zero_product', x*y-1, 'eq'),))
    check('zero_singleton_product_excludes_without_division',
          zero_product.contract(((0, 0), (-100, 100)))['status'] == 'excluded')
    strict = VerifiedLPContractor(('x',), (C('strict', x, 'gt'), C('nonzero', x, 'ne')))
    strict_out = strict.contract(((-1, 1),), max_rounds=2)
    check('nonconstant_strict_guard_relaxed_only_outward', strict_out['box'] == ((F(0), F(1)),))
    check('strict_singleton_boundary_not_reintroduced', strict.contract(((0, 0),))['status'] == 'excluded')

    # Forged proof contexts and bounds cannot authorize a change.
    free, lp, _ = adapter._reduction(original, adapter.constraints)
    index = free.index(0)
    proposal = lp.propose_bound(index, sense='lower', include_witness=True)
    check('legitimate_proposal_accepted', verify_lp_proposal(lp, proposal, index=index, sense='lower') is not None)
    corruptions = []
    bad = deepcopy(proposal); bad['certificate']['exact_bound'] = encode_rational(1); corruptions.append(bad)
    bad = deepcopy(proposal); bad['certificate']['witness']['bounds'][0][0] = encode_rational(0); corruptions.append(bad)
    bad = deepcopy(proposal); bad['certificate']['witness']['eq_rhs'][0] = encode_rational(100); corruptions.append(bad)
    bad = deepcopy(proposal); bad['certificate']['witness']['objective'][0][0] = False; corruptions.append(bad)
    bad = deepcopy(proposal); bad['certificate']['sense'] = 'upper'; corruptions.append(bad)
    bad = deepcopy(proposal); bad['certificate']['verified'] = 1; corruptions.append(bad)
    bad = deepcopy(proposal); del bad['certificate']['witness']; corruptions.append(bad)
    for i, bad in enumerate(corruptions):
        check(f'corrupt_or_foreign_witness_{i}_rejected',
              verify_lp_proposal(lp, bad, index=index, sense='lower') is None)
    valid_bad_duals = adapter.contract(box, coordinates=(0, 18), proposer=zero_duals)
    check('poor_duals_residual_corrected_and_numerical_status_ignored',
          valid_bad_duals['box'] == original and valid_bad_duals['verified_proposal_count'] == 5)

    def mutate_foreign(private, index, sense, time_limit):
        private.eq_rhs = [F(999)]*len(private.eq_rhs)
        return zero_duals(private, index, sense, time_limit)
    malicious = adapter.contract(box, coordinates=(0, 18), proposer=mutate_foreign)
    check('proposer_mutation_isolated_and_foreign_context_rejected',
          malicious['box'] == original and malicious['rejected_proposal_count'] == 5)
    check('malformed_proposal_unresolved', adapter.contract(box, coordinates=(0,),
          proposer=lambda *args: {'certificate': None})['box'] == original)
    def raising(*args):
        raise RuntimeError('synthetic proposal failure')
    check('proposal_exception_unresolved', adapter.contract(box, coordinates=(0,),
          proposer=raising)['box'] == original)
    check('zero_proposal_budget_preserves_box', adapter.contract(box, max_proposals=0)['box'] == original)
    check('zero_round_budget_preserves_box', adapter.contract(box, max_rounds=0)['box'] == original)

    after = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in frozen}
    check('existing_modules_unchanged', before == after)
    report = dict(status='PASS', exact_control_count=len(CHECKS), checks=CHECKS,
        correlation_control=dict(natural_hardware_interval=['0', '1'],
            verified_LP_hardware_interval=['1/2', '1/2'], retained_coordinates=20,
            retained_shared_coordinates=18, singleton_multiplier=3),
        proposal_status_is_not_a_proof=True, nonempty_means_unresolved=True,
        local_cuts_are_call_scoped=True, frozen_source_sha256=after,
        optical_record_evaluations=0, full18_recovery_supplied=False)
    paths = (Path(__file__), ROOT/'risley_lattice/verified_lp_contractor_2026_09_27.py')
    report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    path = ROOT/'experiments/results/constructive_turbo_2026_09_27/verified_lp_contractor_2026_09_27.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f'PASS: {len(CHECKS)} controls, shared correlation tightens [0,1] to [1/2,1/2].')
    print(path)


if __name__ == '__main__':
    main()

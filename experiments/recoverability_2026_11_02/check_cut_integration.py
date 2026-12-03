"""Full-record necessary-cut integration controls; no optical solving or fits.

Only the registered observation record is used. Exact query compilation is
real; the driver backend is mocked to test protocol behavior, never to claim
an optical decision. Existing guards must remain a verbatim query prefix.
"""
import argparse
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from risley_lattice import recoverability as decision
from risley_lattice import recoverability_query as queries
from risley_lattice import recoverability_prior_cuts as cuts
from risley_lattice import recoverability_backend as backend


def sha_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error('Refusing to overwrite completed controls')
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    def reject(name, action):
        try:
            action()
        except (ValueError, TypeError):
            checks[name] = True
        else:
            raise AssertionError(name + ': corruption was accepted')

    record = json.loads(cuts.RECORD.read_text())
    y = tuple(tuple(F(v) for v in row) for row in record['positions'])
    eta = F(record['eta']); tolerance = (F(1,1000),)*18
    initial_sources = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
        'risley_lattice/recoverability.py', 'risley_lattice/recoverability_query.py',
        'risley_lattice/recoverability_prior_cuts.py', 'risley_lattice/recoverability_backend.py',
        'experiments/recoverability_2026_11_02/check_cut_integration.py')}

    with ExitStack() as blocked:
        blocked.enter_context(patch('subprocess.Popen', side_effect=AssertionError('Unexpected solver/worker process')))
        for module_name, attribute in (('risley_lattice.recover','recover18'),
                ('risley_lattice.solve','solve18'), ('risley_lattice.decision','_bounded_worker'),
                ('risley_lattice.ambiguity_search','find_actual_ambiguity')):
            blocked.enter_context(patch.object(importlib.import_module(module_name), attribute,
                                  side_effect=AssertionError('Unexpected numerical reconstruction')))
        opt = importlib.import_module('scipy.optimize')
        for name in ('least_squares','minimize','differential_evolution'):
            blocked.enter_context(patch.object(opt, name, side_effect=AssertionError('Unexpected optimization')))

        prepared = cuts.prepare_necessary_speed_cuts(y, eta=eta)
        base = queries.build_ambiguity_query(y, eta=eta, tolerance=tolerance, separator='outer')
        decision._authenticate_query(base, y, eta, tolerance, 'ambiguity', 'outer')
        strengthened = deepcopy(base)
        decision._attach_necessary_cuts(strengthened, prepared, y, eta)
        decision._authenticate_query(strengthened, y, eta, tolerance, 'ambiguity', 'outer')
        payload = strengthened['metadata']['necessary_data_cuts']
        check('original_full_optical_query_is_verbatim_prefix', strengthened['smt2'].startswith(base['smt2']))
        check('only_certified_assertions_are_appended', strengthened['smt2'][len(base['smt2']):] == '\n'.join(payload['assertions'])+'\n')
        check('base_hash_is_preserved_as_evidence', strengthened['metadata']['unstrengthened_query_sha256'] == base['query_sha256'])
        check('query_hash_binds_appended_assertions', strengthened['query_sha256'] == sha_text(strengthened['smt2'])
              and strengthened['query_sha256'] != base['query_sha256'])
        check('same_record_input_binding', strengthened['input_binding'] == base['input_binding'])
        check('both_unknown_systems_remain_complete', strengthened['metadata']['physical_unknowns'] == 36
              and strengthened['metadata']['unknowns_per_copy'] == 18
              and strengthened['metadata']['calibrated_coordinates'] == [])
        check('all_200_samples_in_both_copies_retained', strengthened['metadata']['sample_count'] == 200
              and all(row['sample_indices'] == list(range(200)) for row in strengthened['metadata']['optical_copies_metadata']))
        check('complete_433_dependency_closure_attached', payload['dependencies_checked'] == 433
              and len(payload['dependency_hashes']) == 433)
        check('all_432554_regions_projected_to_six_ordered_assignments', payload['retained_labels_projected'] == 432554
              and payload['projected_joint_counts_sum'] == 432554 and payload['joint_assignment_count'] == 6)
        check('both_copy_mappings_bound_exactly', payload['physical_mappings'] == base['physical_mappings']
              and len(payload['assertions']) == 2)
        check('no_prior_restriction_or_fitted_candidate', payload['added_prior_assumptions'] is False
              and payload['original_full_prior_preserved'] is True and payload['candidate_or_truth_input_used'] is False)
        check('source_bindings_include_cut_producer', strengthened['source_hashes']['risley_lattice/recoverability_prior_cuts.py']
              == hashlib.sha256((ROOT/'risley_lattice/recoverability_prior_cuts.py').read_bytes()).hexdigest())
        check('assertion_count_only_increases_by_copy_count', strengthened['metadata']['statistics']['assertions']
              == base['metadata']['statistics']['assertions']+2)

        feasible = queries.build_feasibility_query(y, eta=eta)
        feasible_prefix = feasible['smt2']
        decision._attach_necessary_cuts(feasible, prepared, y, eta)
        decision._authenticate_query(feasible, y, eta, tolerance, 'feasibility', None)
        check('same_snapshot_applies_to_one_copy_feasibility', feasible['smt2'].startswith(feasible_prefix)
              and len(feasible['metadata']['necessary_data_cuts']['assertions']) == 1
              and feasible['metadata']['physical_unknowns'] == 18)

        general_y = ((F(0), F(0)), (F(1), F(0)))
        outside = cuts.prepare_necessary_speed_cuts(general_y, eta=0)
        general_query = queries.build_ambiguity_query(general_y, eta=F(0), tolerance=tolerance, separator='outer')
        unchanged = deepcopy(general_query)
        decision._attach_necessary_cuts(general_query, outside, general_y, F(0))
        check('unregistered_general_record_query_is_unchanged', general_query == unchanged and outside.status == 'NOT_APPLICABLE')

        class CorruptedPrepared:
            def __init__(self, mutation):
                self.mutation = mutation
            def render(self, mapping):
                proof = prepared.render(mapping)
                self.mutation(proof)
                return proof

        def corrupt(name, mutation):
            reject(name, lambda: decision._attach_necessary_cuts(deepcopy(base), CorruptedPrepared(mutation), y, eta))

        corrupt('corrupted_record_binding_rejected', lambda p: p['input_binding']['observations_exact'][0].__setitem__(0,[999,1]))
        corrupt('corrupted_noise_binding_rejected', lambda p: p['input_binding'].__setitem__('eta_exact',[1,1]))
        corrupt('corrupted_copy_mapping_rejected', lambda p: p['physical_mappings'][0].__setitem__('h1','wrong_h1'))
        corrupt('corrupted_input_hash_rejected', lambda p: p.__setitem__('input_sha256','0'*64))
        corrupt('unsupported_cut_status_rejected', lambda p: p.__setitem__('status','UNKNOWN'))
        corrupt('inapplicable_nonempty_cuts_rejected', lambda p: p.__setitem__('status','NOT_APPLICABLE'))
        corrupt('unsupported_necessity_rejected', lambda p: p.__setitem__('constraints_are_necessary_data_consequences',False))
        corrupt('added_prior_assumption_rejected', lambda p: p.__setitem__('added_prior_assumptions',True))
        corrupt('candidate_input_cut_rejected', lambda p: p.__setitem__('candidate_or_truth_input_used',True))
        corrupt('calibrated_coordinate_cut_rejected', lambda p: p.__setitem__('calibrated_coordinates',['N1']))
        corrupt('omitted_retained_regions_rejected', lambda p: p.__setitem__('every_retained_label_projected',False))
        corrupt('joint_count_mismatch_rejected', lambda p: p.__setitem__('projected_joint_counts_sum',432553))
        corrupt('missing_optical_copy_cut_rejected', lambda p: p['assertions'].pop())
        corrupt('unbound_assertion_text_rejected', lambda p: p['assertions'].__setitem__(0,'(assert false)'))

        # Parenthesized exact pair predicates keep both full compatibility
        # copies even with an outer separator. Its SAT therefore also proves
        # nonemptiness; separation itself remains inconclusive.
        check('outer_sat_proves_consistency_but_not_ambiguity', decision.classify_evidence('not_run',{'outer':'sat'})[0] == 'UNRESOLVED')
        check('outer_sat_plus_exact_unsat_proves_unrestricted_recoverability',
              decision.classify_evidence('not_run',{'outer':'sat','exact':'unsat'})[0] == 'RECOVERABLE')
        check('outer_sat_and_feasibility_unsat_conflict',
              decision.classify_evidence('unsat',{'outer':'sat'})[0] == 'EVIDENCE_CONFLICT')
        check('pair_unsat_without_existence_never_vacuously_succeeds',
              decision.classify_evidence('unknown',{'outer':'unsat'})[0] == 'UNRESOLVED')

        backend_calls = []
        replies = iter(('unsat','unknown'))

        def protocol_backend(text, **kwargs):
            backend_calls.append(dict(query_sha256=sha_text(text), text=text, model_names=kwargs['model_names']))
            return dict(status=next(replies), input_sha256=sha_text(text), exact_arithmetic=True,
                        zero_accuracy=0, validation={'quantifier_count':0}, mock_protocol_evidence=True)

        real_prepare = cuts.prepare_necessary_speed_cuts
        with patch.object(cuts,'prepare_necessary_speed_cuts',wraps=real_prepare) as prepare_spy, \
             patch.object(backend,'solve_smt2',side_effect=protocol_backend):
            driver = decision.can_recover18(y,eta=eta,tolerance=F(1,1000),seconds_per_query=1)
        check('driver_authenticates_cover_once', prepare_spy.call_count == 1)
        check('driver_still_uses_no_numerical_reconstruction', driver['numerical_reconstruction_calls'] == 0
              and not driver['candidate_input_used'] and not driver['local_domain_assumed'])
        check('driver_forwards_strengthened_query_hashes', len(backend_calls) == 2
              and all(call['query_sha256'] == stage['query_sha256'] for call,stage in zip(backend_calls,driver['stages'])))
        check('driver_attaches_cuts_to_pair_and_feasibility',
              [len(stage['metadata']['necessary_data_cuts']['assertions']) for stage in driver['stages']] == [2,1])
        check('mock_incomplete_decision_remains_unresolved', driver['status'] == 'UNRESOLVED' and driver['can_recover'] is None)
        check('compatible_physical_output_not_silently_claimed', driver['compatible_physical_output_decided'] is False
              and driver['parameters'] is None and 'unrestricted' in driver['estimate_contract'])

    current_sources = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in initial_sources}
    check('reviewed_sources_unchanged_during_controls', current_sources == initial_sources)
    report = dict(status='PASS', checks=checks, check_count=len(checks), source_hashes=current_sources,
        registered_record_sha256=payload['transfer']['reference_record_sha256'],
        complete_cover_receipt_sha256=payload['receipt_sha256'],
        base_pair_query_sha256=base['query_sha256'], strengthened_pair_query_sha256=strengthened['query_sha256'],
        dependency_binding_sha256=payload['dependency_binding_sha256'],
        appended_pair_assertions=2, registered_sample_count=200,
        backend_protocol_mocked=True, actual_optical_solver_calls=0, reconstruction_calls=0,
        mock_driver_status=driver['status'], mock_driver_backend_calls=len(backend_calls),
        scope='complete saved cover integration and decision protocol; no new optical decision or recovery claim')
    if args.output is not None:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf8') as stream:
            json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),same_record_samples=200,
                         mock_driver_status=driver['status'],actual_optical_solver_calls=0),indent=2))


if __name__ == '__main__':
    main()

"""Replay one registered cover projection; no optical solve or new case search."""
import argparse
from dataclasses import FrozenInstanceError
from fractions import Fraction as F
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch


for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from risley_lattice import recoverability_prior_cuts as cuts
from risley_lattice.exact_prior import TRANSFORMED_NAMES
from risley_lattice.validated_arithmetic import DyadicContext


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error('Refusing to overwrite controls')
    checks = {}

    def check(name, value):
        checks[name] = bool(value)
        if not value:
            raise AssertionError(name)

    def reject(name, action):
        try:
            action()
        except (ValueError, TypeError, FrozenInstanceError):
            checks[name] = True
        else:
            raise AssertionError(name + ': unexpected acceptance')

    record = json.loads(cuts.RECORD.read_text())
    y = tuple(tuple(F(v) for v in row) for row in record['positions'])
    eta = F(record['eta'])
    mappings = [{name: prefix + name for name in TRANSFORMED_NAMES}
                for prefix in ('left_', 'right_')]
    started = time.perf_counter()
    # A process launch would be an unrequested optical solve. Preparation
    # may only authenticate and project the existing complete proof.
    with patch('subprocess.Popen', side_effect=AssertionError('Unexpected optical/backend process')):
        prepared = cuts.prepare_necessary_speed_cuts(y, eta=eta)
        preparation_seconds = time.perf_counter() - started
        began = time.perf_counter()
        proof = prepared.render(mappings)
        rendering_seconds = time.perf_counter() - began
        check('pinned_complete_cover_applied', proof['status'] == 'APPLIED'
              and proof['receipt_sha256'] == cuts.RECEIPT_SHA)
        check('full_dependency_closure_checked', proof['dependencies_checked'] == 433)
        check('every_remaining_label_projected', proof['retained_labels_projected'] == 432554
              and proof['projected_joint_counts_sum'] == 432554)
        check('every_remaining_speed_key_retained', proof['retained_speed_keys'] == 3718)
        check('three_marginal_bands_per_physical_prism', proof['projected_band_counts'] == [3, 3, 3])
        check('six_ordered_joint_assignments', proof['joint_assignment_count'] == 6
              and sorted(row['band_ids'] for row in proof['joint_assignments']) ==
              [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]])
        check('joint_assignment_label_counts_replayed',
              [row['retained_labels'] for row in proof['joint_assignments']] ==
              [82304,78126,65588,65970,68859,71707])
        widths = [sum((F(*b['native_upper_exact'])-F(*b['native_lower_exact']) for b in prism), F(0))
                  for prism in proof['bands']]
        check('projected_total_speed_widths', widths == [F(7,100), F(27,400), F(27,400)])
        check('exact_closed_transfer_boundary', proof['transfer']['total_error_exact'] == proof['transfer']['reference_eta_exact']
              and proof['transfer']['threshold_closed'])
        check('necessary_data_cuts_are_not_new_priors', proof['original_full_prior_preserved']
              and not proof['added_prior_assumptions'] and not proof['global_recovery_proved']
              and not proof['physical_feasibility_proved'])
        check('physical_order_and_zero_sign_boundaries_preserved', proof['physical_prism_order_preserved']
              and proof['no_permutation_symmetry_assumed'] and proof['zero_wedge_sign_boundaries_retained'])
        check('one_joint_assertion_per_optical_copy', len(proof['assertions']) == 2
              and all(text.startswith('(assert (or ') for text in proof['assertions']))
        check('only_closed_speed_and_sign_cuts', all('(> ' not in text and '(< ' not in text for text in proof['assertions']))
        check('no_quantifiers_or_candidates_in_cuts', all('(forall ' not in text and '(exists ' not in text
              and 'candidate' not in text for text in proof['assertions']))

        # Check every encoded endpoint against an independent higher-precision
        # evaluation. No floating tangent is used by either calculation.
        high = DyadicContext(192)
        endpoint_checks = 0
        for prism in proof['bands']:
            for band in prism:
                for side in ('lower', 'upper'):
                    endpoint = F(*band['native_' + side + '_exact'])
                    sine, cosine = high.sincos_turns(endpoint / 40)
                    tangent = sine / cosine
                    enclosure = band[side + '_tangent_enclosure_exact']
                    check('directed_tangent_' + str(endpoint),
                          F(*enclosure[0]) <= tangent.lower <= tangent.upper <= F(*enclosure[1]))
                    endpoint_checks += 1
                check('encoded_lower_outward_' + str(band['prism']) + '_' + str(band['band_id']),
                      band['encoded_h_lower_exact'] == band['lower_tangent_enclosure_exact'][0])
                check('encoded_upper_outward_' + str(band['prism']) + '_' + str(band['band_id']),
                      band['encoded_h_upper_exact'] == band['upper_tangent_enclosure_exact'][1])

        # Mutating a returned dictionary must never mutate the authenticated
        # snapshot subsequently rendered into another query.
        original_assertions = list(proof['assertions'])
        exposed = prepared.evidence
        exposed['bands'][0][0]['encoded_h_lower_exact'] = [0, 1]
        proof['joint_assignments'].clear()
        check('snapshot_dictionaries_are_defensive_copies', prepared.render(mappings)['assertions'] == original_assertions)
        reject('snapshot_storage_is_frozen', lambda: setattr(prepared, '_payload_json', '{}'))
        reject('raw_json_snapshot_cannot_be_imported', lambda: cuts.PreparedSpeedCuts('{}'))
        check('single_feasibility_copy_can_reuse_snapshot', len(prepared.render({name: 'feasible_' + name for name in TRANSFORMED_NAMES})['assertions']) == 1)
        reject('reused_physical_symbol_mapping_rejected', lambda: prepared.render([mappings[0], mappings[0]]))
        bad = dict(mappings[0]); bad['h1'] = '(assert false)'
        reject('smt_symbol_injection_rejected', lambda: prepared.render(bad))

        outside = cuts.prepare_necessary_speed_cuts(y, eta=eta+F(1,10**100)).render(mappings)
        check('exact_noise_just_above_boundary_gets_no_cuts', outside['status'] == 'NOT_APPLICABLE' and not outside['assertions'])
        shifted = [list(row) for row in y]; shifted[0][0] += eta/2
        moved = cuts.prepare_necessary_speed_cuts(shifted, eta=eta/2).render(mappings)
        check('rational_nonbinary_record_transfer_at_equality', moved['status'] == 'APPLIED'
              and moved['transfer']['record_displacement_exact'] == cuts._pair(eta/2)
              and moved['transfer']['residual_slack_exact'] == [0,1])
        moved_bad = cuts.prepare_necessary_speed_cuts(shifted, eta=eta/2+F(1,10**100)).render(mappings)
        check('triangle_transfer_has_no_rounding_slack', moved_bad['status'] == 'NOT_APPLICABLE' and not moved_bad['assertions'])
        check('subset_record_gets_no_cuts', cuts.prepare_necessary_speed_cuts(y[:-1], eta=0).status == 'NOT_APPLICABLE')
        check('different_clock_gets_no_cuts', cuts.prepare_necessary_speed_cuts(y, eta=0, grid='binary64_arange').status == 'NOT_APPLICABLE')
        check('coupled_model_gets_no_independent_axis_cuts', cuts.prepare_necessary_speed_cuts(y, eta=0, model='coupled_vector').status == 'NOT_APPLICABLE')
        check('different_sample_indices_get_no_cuts', cuts.prepare_necessary_speed_cuts(y, eta=0, sample_indices=range(1,201)).status == 'NOT_APPLICABLE')
        reject('negative_noise_rejected', lambda: cuts.prepare_necessary_speed_cuts(y, eta=-1))
        reject('boolean_noise_rejected', lambda: cuts.prepare_necessary_speed_cuts(y, eta=True))
        check('contiguous_cells_merge_without_filling_gap', cuts._merge_bins(np.array([-1,0,2])) == [[-1,1],[2,3]])

        # Simulate a changed transitive source without altering the immutable
        # source file itself. The full hash audit must reject it.
        actual_sha = cuts.evidence.sha
        dependency = ROOT/'risley_lattice/validated_arithmetic.py'
        with patch.object(cuts.evidence, 'sha', side_effect=lambda path: '0'*64 if Path(path).resolve() == dependency.resolve() else actual_sha(path)):
            reject('hidden_changed_dependency_rejected', lambda: cuts.prepare_necessary_speed_cuts(y, eta=eta))
        read_bytes = Path.read_bytes
        with patch.object(Path, 'read_bytes', lambda path: b'{}' if path == cuts.evidence.RECEIPT else read_bytes(path)):
            reject('changed_pinned_receipt_rejected', lambda: cuts.prepare_necessary_speed_cuts(y, eta=eta))

        # Simulate a write after the full dependency audit but before decode.
        # Previously authenticated dependency hashes remain unchanged; the
        # bytes actually decoded must still be checked independently.
        original = prepared.evidence
        bindings = {ROOT/name: value for name,value in original['dependency_hashes'].items()}
        state_path = cuts.evidence.RECEIPT.with_name('signed_first_speed_half_01.remaining.bin')
        with patch.object(cuts.evidence, '_dependencies', return_value=bindings), \
             patch.object(Path, 'read_bytes', lambda path: read_bytes(path)[:-60] if path == state_path else read_bytes(path)):
            reject('post_authentication_wire_omission_rejected', lambda: cuts.prepare_necessary_speed_cuts(y, eta=eta))

    source_names = ('risley_lattice/recoverability_prior_cuts.py', 'risley_lattice/global_cover_bound.py',
                    'risley_lattice/validated_arithmetic.py',
                    'experiments/recoverability_2026_11_02/check_prior_cuts.py')
    summary = prepared.evidence
    report = dict(status='PASS', checks=checks, check_count=len(checks),
        receipt_sha256=summary['receipt_sha256'], dependency_binding_sha256=summary['dependency_binding_sha256'],
        dependencies=summary['dependencies_checked'], labels=summary['retained_labels_projected'],
        bands=summary['bands'], joint_assignments=summary['joint_assignments'],
        independent_endpoint_replay_bits=192, endpoint_checks=endpoint_checks,
        preparation_seconds=preparation_seconds, two_copy_render_seconds=rendering_seconds,
        optical_solver_calls=0, new_observation_cases_generated=0, candidate_or_truth_read=False,
        source_hashes={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_names})
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(status='PASS', checks=len(checks), dependencies=433, labels=432554,
                         joint_assignments=6, preparation_seconds=preparation_seconds,
                         rendering_seconds=rendering_seconds), indent=2))


if __name__ == '__main__':
    main()

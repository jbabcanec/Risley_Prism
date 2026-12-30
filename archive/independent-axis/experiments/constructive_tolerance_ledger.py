"""Aggregate existing finite-tolerance evidence; no optical data or solves.

Hashes identify the files inspected at aggregation time. They do not assert
that this script reran the component proofs or certified their implementation.
"""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = {
    'rotors': 'experiments/results/constructive_rotors_2026_09_22/tolerances.json',
    'preseed': 'experiments/results/normal_cubic_tolerances_2026_09_22/control.json',
    'coefficients': 'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json',
    'tail': 'experiments/results/constructive_tolerances_2026_09_22/tail.json',
    'bridge': 'experiments/results/constructive_tolerances_2026_09_22/bridge.json',
}
SOURCES = [
    'risley_lattice/ivx.py',
    'risley_lattice/physical_jet.py',
    'risley_lattice/normal_cubic_init.py',
    'risley_lattice/constructive_rotor_tolerances.py',
    'risley_lattice/certify_physical_jet.py',
    'risley_lattice/constructive_tail_bounds.py',
    'risley_lattice/constructive_tolerance_bridge.py',
    'experiments/cubic_jet_sensitivity_control.py',
    'experiments/constructive_rotor_tolerances_control.py',
    'experiments/normal_cubic_tolerances_control.py',
    'experiments/physical_jet_tolerance_control.py',
    'experiments/constructive_tail_tolerance_control.py',
    'experiments/constructive_tolerance_bridge_control.py',
    'experiments/constructive_tolerance_ledger.py',
    'experiments/results/quadratic_physical_2026_09_22/cubic_sensitivity.json',
]


def main():
    reports = {name: json.loads((ROOT/path).read_text(encoding='utf-8'))
               for name, path in REPORTS.items()}
    rotor, preseed, coeff, tail, bridge = (reports[name] for name in REPORTS)
    assert rotor['all_passed']
    normal = next(case for case in preseed['cases']
                  if Fraction(case['eta_exact']) == Fraction(1, 10**10))
    assert normal['all_native_errors_strictly_below_0_001']
    assert coeff['exact_left_inverse_identity_passed']
    assert coeff['exact_rational_value_and_derivative_containment_passed']
    assert all(coeff['negative_controls'].values())
    assert tail['exact_algebraic_snell_identities']
    assert tail['independent_exact_coefficient_and_derivative_checks'] == 14
    assert tail['independent_exact_rotor_derivative_checks'] == 9
    assert tail['subnormal_scale_refused']
    assert not tail['optical_observation_record_evaluated']
    assert bridge['optical_record_evaluations'] == 0
    assert not bridge['blind_full18_tolerance_closed']
    chosen = next(case for case in bridge['cases']
                  if case['box_label'] == 'broader' and case['epsilon'] == 1/16)
    accuracy = chosen['inner_family_accuracy_at_1e_12']
    assert accuracy['certified'] and accuracy['covered_unknowns'] == 12
    assert accuracy['rotor_coordinates_covered'] == 0
    assert Fraction(accuracy['noise_bound']) >= Fraction(1, 10**12)
    assert all(Fraction(error) < Fraction(1, 1000)
               for error in accuracy['native_shape_error_bounds'])
    assert not chosen['iterative_float_implementation_certified']
    assert not chosen['whole_record_noisy_compatibility_certified']
    complete_path='experiments/results/constructive_tolerances_2026_09_22/end_to_end.json'
    complete=json.loads((ROOT/complete_path).read_text(encoding='utf-8'))
    assert complete['all_linked_tolerance_obligations_passed']
    assert not complete['full_prior_recovery_certified']
    assert complete['optical_record_evaluations']==0
    new_sources=[
        'risley_lattice/constructive_rotor_entry.py',
        'risley_lattice/constructive_error_budget.py',
        'risley_lattice/constructive_joint_tolerances.py',
        'risley_lattice/validated_arithmetic.py',
        'risley_lattice/rotor_validated_arithmetic.py',
        'risley_lattice/validated_output.py',
        'experiments/constructive_rotor_entry_control.py',
        'experiments/constructive_preseed_entry_control.py',
        'experiments/constructive_arithmetic_control.py',
        'experiments/constructive_end_to_end_tolerances_control.py',
        complete_path]
    files = sorted(set(REPORTS.values()) | set(SOURCES) | set(new_sources))
    hashes = {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
              for path in files}
    result = dict(
        scope='Finite deterministic constructive tolerances: larger-wedge local12 and restricted-family complete18',
        note='paper/CONSTRUCTIVE_TOLERANCES_2026_09_22.md',
        aggregation_only=True, component_controls_rerun_by_this_script=False,
        optical_observation_records_used=0,
        report_paths=REPORTS, sha256_at_aggregation=hashes,
        rotor_conditioning=rotor['conditioning'],
        normal_preseed=dict(coefficient_eta_exact=normal['eta_exact'],
                            native_error_upper=normal['native_error_upper'],
                            full_record_noise_interpretation=False),
        fine_coefficient_box=dict(
            distance_radius_binary=coeff['certificate']['radii'][6],
            q_upper=coeff['certificate']['weighted_contraction_upper']),
        physical_example=dict(
            fixed_speeds_exact=chosen['fixed_speeds_exact'],
            fixed_phases=chosen['phases'], clock=chosen['clock'],
            epsilon=chosen['epsilon'],
            center_binary=chosen['center'], outer_radii_binary=chosen['radii'],
            true_parameter_box_fraction=0.5,
            start='common outer-box center',
            q_upper=chosen['complete_shape_map_contraction_upper'],
            nominal_record_noise_eta_max=chosen['nominal_record_noise_eta_max'],
            inner_true_family_noise_eta_max=chosen['inner_true_parameter_box_noise_eta_max'],
            accuracy=accuracy,
            parameter_order_internal=coeff['certificate']['shape_names'],
            native_parameter_order=['ax1_deg','ax2_deg','ax3_deg','n1','n2','n3',
                                    'd','gap','px','py','beam_ax_deg','beam_ay_deg']),
        controls=dict(exact_tail_checks=14, component_scope_checks_passed=True,
                      independent_peer_audits='tail, projection, local composition, inner-family theorem'),
        blind_full18_tolerance_closed=False,
        blind_full18_flag_scope='Original full prior and practical operating range; restricted-family result is separate below',
        restricted_family_full18_tolerance_closed=True,
        complete_family_result=dict(
            path=complete_path,note='paper/CONSTRUCTIVE_FULL18_TOLERANCES_2026_09_22.md',
            epsilon_exact=complete['epsilon_exact'],
            total_input_discrepancy_exact=complete['per_axis_measurement_error_exact'],
            q_upper=complete['joint_correction']['joint_error_factor']['upper'],
            max_native_error=complete['max_final_native_error']['upper'],
            record_residual_bound=complete['final_whole_record_residual_bound']['upper'],
            original_full_prior_covered=False,optical_record_evaluations=0),
        whole_record_noisy_compatibility_certified=False,
        floating_inverse_execution_certified=False,
        global_uniqueness_deferred=True,
        remaining_links_for_larger_wedge_case=bridge['remaining'],
        remaining_practical_work=['Enlarge the certified family and tolerable noise',
                                  'Establish useful runtime on actual observations',
                                  'Original full-prior localization; global uniqueness remains deferred'])
    output = ROOT/'experiments/results/constructive_tolerances_2026_09_22/ledger.json'
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(output=str(output), evidence_files_hashed=len(hashes),
                          q_upper=result['physical_example']['q_upper'],
                          max_native_error=accuracy['max_native_shape_error_bound'],
                          blind_full18_tolerance_closed=False), indent=2))


if __name__ == '__main__':
    main()

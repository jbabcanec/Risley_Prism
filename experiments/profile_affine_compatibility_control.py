"""Exact affine controls and saved-certificate composition; no optical data."""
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
sys.set_int_max_str_digits(0)

from risley_lattice.affine_compatibility_lp import propose_affine_minimax
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.profile_affine_compatibility import (
    certify_profile_affine_compatibility, localized_step_box,
    source_eliminated_planes, recover_affine_sources,
    propose_source_eliminated_minimax,
)


def exact(value):
    return F(value['exact']) if isinstance(value, dict) else F(value)


def checked(path):
    report = json.loads(path.read_text())
    assert report['status'] == 'PASS'
    for name in ('hashes', 'source_sha256'):
        for relative, digest in report.get(name, {}).items():
            assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == digest, relative
    if 'physical_cover_sha256' in report:
        assert hashlib.sha256((ROOT/report['physical_cover']).read_bytes()).hexdigest() == report['physical_cover_sha256']
        checked(ROOT/report['physical_cover'])
    return report


def source_controls():
    W = [(0, 0, 0)]*3
    b, s, axes = (3, -2, 0), (1, 2, 1), (0, 0, 1)
    sources = ((-10, 10), (-1, 1))
    recovery = recover_affine_sources(W, b, s, axes, sources, (0, 0, 0))
    assert recovery['optimum_at_wedge_step'] == F(8, 3)
    assert recovery['sources'][0] == F(1, 3)
    planes = source_eliminated_planes(W, b, s, axes, sources)
    assert max(p['intercept'] for p in planes) == F(8, 3)
    refused = False
    try:
        recover_affine_sources(W, b, s, axes, sources, (0, 0, 0), residual_cap=F(8, 3)-F(1, 100))
    except ValueError:
        refused = True
    assert refused
    boundary = recover_affine_sources([(0, 0, 0)]*2, [4, -4], [2, 2],
        [0, 1], [(-1, 1), (-1, 1)], [0, 0, 0])
    assert boundary['optimum_at_wedge_step'] == 2
    assert boundary['sources'] == (1, -1)
    collapsed = recover_affine_sources(W, b, s, axes, [(0, 0), (0, 0)], [0, 0, 0])
    assert collapsed['optimum_at_wedge_step'] == 3
    assert collapsed['sources'] == (0, 0)
    # A genuinely coupled, nonoptical rational LP; compare separate
    # four-variable and five-variable optimizer proposals via exact bounds.
    W = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 1), (0, 0, 1), (1, 1, -1))
    b, s, axes = (2, -1, 3, 1, -2, 4), (1, 2, 3, 2, 1, 3), (0, 0, 0, 1, 1, 1)
    source_box, wedge_box = ((-1, 2), (-2, 1)), ((-1, 1),)*3
    reduced = propose_source_eliminated_minimax(W, b, s, axes, wedge_box,
        source_box, objective_gap_allowance=F(1, 10**10))
    A = tuple(row+(si if axis == 0 else 0, si if axis == 1 else 0)
              for row, si, axis in zip(W, s, axes))
    direct = propose_affine_minimax(A, b, wedge_box+source_box,
                                    objective_gap_allowance=F(1, 10**10))
    assert reduced['requested_gap_certified'] and direct['requested_gap_certified']
    assert reduced['objective_lower'] <= direct['affine_residual_upper']
    assert direct['objective_lower'] <= reduced['affine_residual_upper']
    # Check every plane's source-support dual independently at rational u.
    for u in ((0, 0, 0), (1, -1, F(1, 2)), (F(-2, 3), F(1, 3), -1)):
        ps = source_eliminated_planes(W, b, s, axes, source_box)
        values = [p['intercept']+sum(a*v for a, v in zip(p['gradient'], u)) for p in ps]
        exact_recovery = recover_affine_sources(W, b, s, axes, source_box, u)
        assert max(values) == exact_recovery['optimum_at_wedge_step']
        for p, value in zip(ps, values):
            lam = [F(0)]*len(b)
            for i, coefficient in p['dual']:
                lam[i] += coefficient
            assert sum(map(abs, lam)) <= 1
            source_support = sum(max(lo*sum(lam[i]*s[i] for i in range(len(b)) if axes[i] == axis),
                                     hi*sum(lam[i]*s[i] for i in range(len(b)) if axes[i] == axis))
                                 for axis, (lo, hi) in enumerate(source_box))
            independent = sum(lam[i]*(b[i]-sum(a*v for a, v in zip(W[i], u))) for i in range(len(b)))-source_support
            assert independent == value
    return dict(exact_source_optimum=F(8, 3), boundary_and_collapsed_sources=True,
        coupled_reduced_LP=reduced, coupled_direct_LP=direct,
        exact_dual_plane_and_recovery_checks=True,
        full_native_reduced_plane_count=1+2*(200*200+200))


def gate_controls():
    native, center, radii = ((-1, 1),)*5, (1, -1, 0, 0, 0), (F(1, 2),)*5
    assert localized_step_box(native, center, radii)[:2] == ((-F(1, 2), 0), (0, F(1, 2)))
    # Four hundred affine rows, no optical model: retain both opposite
    # observations. A zero residual row cannot mask the decisive row.
    A = [(0,)*5]*400
    b = [F(1, 100)]*399+[F(-1, 100)]
    dual = [0]*400
    dual[-1] = -1
    base = dict(matrix=A, target=b, native_bounds=native, center=center,
        localization_radii=radii, proposed_step=[99]*5, proposed_dual=dual,
        affine_remainder=F(1, 1000), surrogate_arithmetic_error=F(1, 10000),
        objective_gap_allowance=F(1, 10**6), output_record_rounding_error=F(1, 10**8))
    excluded = certify_profile_affine_compatibility(**base, input_error=F(1, 1000))
    candidate = certify_profile_affine_compatibility(**base, input_error=F(1, 100))
    assert excluded['verdict'] == 'fiber_excluded_at_input_tolerance'
    assert candidate['verdict'] == 'candidate_at_widened_tolerance'
    assert candidate['affine_certificate']['original_proposal_clipped']
    assert candidate['record_coordinate_count'] == 400
    weak = dict(base)
    weak['proposed_dual'] = [0]*400
    unresolved = certify_profile_affine_compatibility(**weak, input_error=F(1, 1000))
    assert unresolved['verdict'] == 'unresolved_affine_gap'
    refused = False
    try:
        localized_step_box(native, (2, 0, 0, 0, 0), radii)
    except ValueError:
        refused = True
    assert refused
    return dict(exclusion=excluded, widened_candidate=candidate,
                unaccepted_gap_unresolved=True, infeasible_center_refused=True)


def main():
    directory = ROOT/'experiments/results/constructive_turbo_2026_09_22'
    paths = [directory/name for name in ('native_source_first_chart.json',
        'source_first_readout.json', 'profile_affine_remainder.json',
        'profile_affine_arithmetic.json')]
    finite, sources, remainder, arithmetic = map(checked, paths)
    case = next(row for row in finite['cases'] if exact(row['wedge_sine_upper']) == F(1, 80))
    wedge = case['sharper_saved_q_finite_certificate']
    assert exact(wedge['data_perturbation']['native_X_record_error_upper']) == F(1, 10**5)
    assert exact(wedge['compatible_wedge_sine_vector_error_upper']) < F(7, 10**6)
    assert wedge['finite_iteration']['iterations'] == 128
    assert exact(wedge['finite_iteration']['per_update_weighted_error_allowance']) == F(1, 10**12)
    source_case = next(row for row in sources['cases'] if exact(row['wedge_sine_upper']) == F(1, 80))
    source_errors = source_case['conditional_source_error_certificate']
    assert exact(source_errors['X_scaled_wedge_vector_error_upper']) == exact(
        wedge['finite_iteration']['distance_to_compatible_feature_tuple_upper'])
    assert exact(source_errors['native_X_record_RMS_error_upper']) == F(1, 10**5)
    assert exact(source_errors['native_Y_record_RMS_error_upper']) == F(1, 10**5)
    assert exact(source_errors['per_source_execution_error_allowance']) == F(1, 10**12)
    assert source_case['same_source_first_candidate_and_same_true_free_hardware_and_rotors']
    assert max(exact(source_errors[name]) for name in ('native_source_x_error_upper',
        'native_source_y_error_upper')) < F(7, 10**5)
    tail = remainder['broad_profile_affine_remainder']
    expected_step = (F(7, 10**6),)*3+(F(0),)*5+(F(7, 10**5),)*2+(F(0),)*2
    assert tuple(map(exact, tail['step_radii'])) == expected_step
    assert tuple(map(exact, arithmetic['affine_arithmetic_certificate'][
        'step_radii_beta_turns_frequency'])) == expected_step+(F(0),)*6
    R = exact(tail['maximum_affine_remainder_upper'])
    alpha = exact(arithmetic['affine_arithmetic_certificate']['maximum_uniform_affine_error'])
    rounding = exact(arithmetic['native_output_rounding_certificate']['output_record_error_upper'])
    eta, gap = F(1, 10**5), F(1, 10**8)
    final = eta+2*R+2*alpha+gap+rounding
    assert alpha < F(6, 10**54) and rounding < F(2, 10**26)
    assert final < F(104584, 10**10) < F(1046, 10**8)
    source_proof, gates = source_controls(), gate_controls()
    own_paths = [Path(__file__), ROOT/'risley_lattice/profile_affine_compatibility.py',
                 ROOT/'risley_lattice/affine_compatibility_lp.py']
    result = dict(status='PASS', input_coordinate_noise_cap=eta,
        input_cap_covers_every_record_coordinate=True, profile_iteration_count=128,
        localization_wedge_sine_component_cap=F(7, 10**6),
        localization_source_component_cap=F(7, 10**5),
        physical_affine_remainder_upper=R, affine_arithmetic_error_upper=alpha,
        output_record_rounding_error_upper=rounding, exact_LP_gap_allowance=gap,
        widened_full_record_error_upper=final,
        convenient_widened_full_record_error_cap=F(1046, 10**8),
        fiber_exclusion_affine_threshold=eta+R+alpha,
        source_elimination_controls=source_proof, exact_fiber_gate_controls=gates,
        directional_remainder_independent_audit='PASS: coefficients already include 1/2; entire LP segment is in the broad box',
        source_elimination_independent_algebra_audit='PASS: harmonic_physical_init; interval intersection and physical positive multiplier',
        independent_module_control_audits=dict(root='PASS', practical_bound_route='PASS',
            scope='localization implication, exact box clipping, source planes and sparse duals, gap dichotomy, physical/arithmetic domains'),
        saved_remainder_and_arithmetic_step_radii_equal_localization_caps=True,
        both_axis_RMS_noise_caps_equal_coordinatewise_input_cap=True,
        source_readout_uses_the_same_finite_profile_wedge_error=True,
        all_compatible_points_in_the_same_fiber_are_localized=True,
        feasible_profile_and_affine_execution_gates_required=True,
        exact_LP_certificate_acceptance_required=True,
        all_400_rows_must_be_used_by_the_physical_LP=True,
        final_native_prior_checks_required=True,
        original_noise_cap_recovered_exactly=False,
        global_outer_seven_hardware_and_rotor_search_solved=False,
        physical_inverse_or_full_record_LP_executed=False,
        optical_record_evaluations=0,
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in own_paths+paths})
    output = directory/'profile_affine_compatibility.json'
    output.write_text(json.dumps(serializable(result), indent=2)+'\n')
    print(json.dumps(dict(status='PASS', affine_remainder=float(R),
        affine_error=float(alpha), native_rounding=float(rounding),
        full_record_error_bound=float(final), reduced_source_LP_variables=4,
        nonoptical_four_hundred_row_gate_controls=True, optical_record_evaluations=0)))


if __name__ == '__main__':
    main()

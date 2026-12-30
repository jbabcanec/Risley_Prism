"""Checks of uniform18 arithmetic/domain guarantees, not blind recovery.

The optical regression uses the existing observation-only candidate and its
previous conditional domain. It is NOT a full-original-prior .001 result.
No generation-only file, truth vector or new case search is used.
"""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
from copy import deepcopy
from fractions import Fraction as Q
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from risley_lattice import uniform18 as u
from risley_lattice.model import LO, HI, RG
from risley_lattice.decision_clock import assess_point_ideal, forward_point_ideal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('uniform18_checks_v2.json'))
    parser.add_argument('--fixture', type=Path, default=Path(__file__).with_name('uniform18_conditional_fixture_v2.json'))
    args = parser.parse_args()
    if args.output.exists() or args.fixture.exists():
        raise FileExistsError('Choose new output and fixture paths; existing proof evidence is immutable')
    began = time.monotonic()
    checks = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    def rejects(name, fn):
        try:
            fn()
        except (ValueError, ArithmeticError):
            checks.append(name)
            return
        raise AssertionError(name+' did not reject')

    record_path = ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    candidate_path = record_path.with_name('candidate.json')
    domain_path = ROOT/'experiments/global_exclusion_continue_2026_11_01/local_feasibility_grown.json'
    record = json.loads(record_path.read_text())
    candidate = json.loads(candidate_path.read_text())
    prior_domain = json.loads(domain_path.read_text())
    x = np.asarray(candidate['result']['parameters'])
    radii = np.asarray(prior_domain['local_certificate']['r_x'])*RG
    y = np.asarray(record['positions'])
    check('fixture_is_observation_only_candidate', candidate['truth_file_read'] is False)
    check('all18_domain_coordinates_are_unknown', len(radii) == 18 and np.all(radii > 0))
    certificate = u.certify_uniform18(x, radii)
    check('uniform_condition_closes_without_observation_input', certificate['certified'] and not certificate['observations_read'])
    check('small_declared_domain_not_promoted_to_full_prior', not certificate['full_original_prior'] and not certificate['global_original_prior_accuracy_proved'])
    check('native_default_target_is_exact_one_thousandth', all(Q(*v) == Q(1, 1000) for v in certificate['tolerance_exact']))
    check('finite_iteration_bound', 0 < certificate['iteration_bound'] <= 10000)
    check('finite_iteration_and_precision_claims_are_separate', certificate['finite_iteration_bound_assumes_checked_arithmetic_budget'] and not certificate['arithmetic_precision_guaranteed_at_fixed_cap'] and not certificate['finite_wall_clock_bound_proved'])
    check('exact_uniform_noise_threshold_positive', Q(*certificate['eta_max_exact']) > 0)
    check('fixed_sufficient_error_budget_meets_native_target', all(Q(*b) <= Q(*t) for b, t in zip(certificate['uniform_final_error_bound_exact'], certificate['tolerance_exact'])))
    check('fresh_optical_replay_matches', u.verify_uniform18(certificate) == certificate)
    fm, fr, _ = forward_point_ideal(x, 9)
    ad = u.ideal_box18(x, np.zeros(18), 9)
    check('second_order_and_point_exact_clock_enclosures_overlap', np.all(abs(ad['F']-fm) <= ad['Fr']+fr))
    _, dyadic = u._dyadic_forward(x, 9, 128)
    check('integer_interval_model_overlaps_independent_binary_enclosure', all(v.lower <= Q(float(m))+Q(float(r)) and v.upper >= Q(float(m))-Q(float(r)) for v, m, r in zip(dyadic, fm, fr)))
    _, finer = u._dyadic_forward(x, 9, 192)
    check('higher_precision_trace_is_contained', all(a.lower <= b.lower <= b.upper <= a.upper for a, b in zip(dyadic, finer)))
    pair_check = assess_point_ideal(x, y, eta=record['eta'])
    check('fixture_candidate_compatible_with_all_actual_samples', pair_check['status'] == 'proved_compatible')
    result = u.solve_uniform18(y, certificate, eta=Q(float(record['eta'])))
    check('conditional_solver_meets_proved_iteration_budget', result['certified'] and result['iterations'] <= certificate['iteration_bound'])
    check('conditional_solver_preserves_scope', not result['full_original_prior'] and not result['global_original_prior_accuracy_proved'])
    check('returned_exact_native_errors_meet_target', all(Q(*b) <= Q(1, 1000) for b in result['native_error_bounds_exact']))
    check('known_compatible_candidate_inside_returned_bounds', all(abs(Q(float(a))-Q(float(b))) <= Q(*r) for a, b, r in zip(result['parameters'], x, result['native_error_bounds_exact'])))
    C = np.asarray(certificate['preconditioner'])
    lower = [Q(*p) for p in certificate['domain_lower_exact']]
    upper = [Q(*p) for p in certificate['domain_upper_exact']]
    fast, fe = u._fast_update(x, y.ravel(), C, lower, upper)
    exact, ee = u._precise_update(x, y.ravel(), C, lower, upper, 128)
    check('precision_fallback_update_agrees_with_binary_enclosure', all(abs(Q(float(a))-Q(float(b))) <= ea+eb for a, b, ea, eb in zip(fast, exact, fe, ee)))
    check('precision_fallback_meets_assigned_arithmetic_budget', all(e <= Q(*b) for e, b in zip(ee, certificate['round_budget_exact'])))
    above = u.solve_uniform18(y, certificate, eta=Q(*certificate['eta_max_exact'])+Q(1, 10**12))
    check('excess_noise_is_outside_guarantee_not_impossible', above['status'] == 'OUTSIDE_CERTIFIED_REGIME' and above['can_recover'] is None)
    broad = u.certify_uniform18((LO+HI)/2, (HI-LO)/2)
    check('full_original_prior_refusal_is_honest', broad['full_original_prior'] and not broad['certified'] and broad['status'] == 'OUTSIDE_CERTIFIED_REGIME')
    check('full_prior_refusal_contains_no_narrowed_domain', broad['center'] == ((LO+HI)/2).tolist() and broad['radii'] == ((HI-LO)/2).tolist())
    tiny = u.certify_uniform18(x, radii, tolerance=Q(1, 10**30))
    check('unattainable_output_precision_refused_before_solving', not tiny['certified'] and 'representation' in tiny['reason'])
    mutated = deepcopy(certificate)
    mutated['K'][0][0] = 0.
    rejects('altered_majorant_rejected', lambda: u.verify_uniform18(mutated))
    mutated['certificate_sha256'] = u._digest({k:v for k,v in mutated.items() if k != 'certificate_sha256'})
    rejects('rehashing_false_majorant_does_not_supply_proof', lambda: u.verify_uniform18(mutated))
    changed_C = deepcopy(certificate)
    changed_C['preconditioner'][0][0] += 1.
    changed_C['certificate_sha256'] = u._digest({k:v for k,v in changed_C.items() if k != 'certificate_sha256'})
    rejects('changed_preconditioner_rejected_by_fresh_optical_replay', lambda: u.verify_uniform18(changed_C))
    rejects('fixed_coordinate_rejected', lambda: u.certify_uniform18(x, np.where(np.arange(18) == 0, 0., radii)))
    rejects('out_of_original_prior_domain_rejected', lambda: u.certify_uniform18(x, np.ones(18)*1000))
    rejects('invalid_count_rejected', lambda: u.certify_uniform18(x, radii, count=True))
    rejects('negative_tolerance_rejected', lambda: u.certify_uniform18(x, radii, tolerance=-1))
    rejects('complex_domain_rejected', lambda: u.certify_uniform18(x.astype(complex), radii))
    rejects('negative_noise_rejected', lambda: u.solve_uniform18(y, certificate, eta=-1))
    rejects('wrong_sample_count_rejected', lambda: u.solve_uniform18(y[:-1], certificate, eta=record['eta']))
    integer_record = np.full(y.shape, 2**53+1, dtype=np.int64)
    rejects('changed_integer_observation_rejected', lambda: u.solve_uniform18(integer_record, certificate, eta=record['eta']))
    mixed_record = y.tolist()
    mixed_record[0] = [2**53+1, 0.0]
    rejects('mixed_integer_float_observation_rejected_before_coercion', lambda: u.solve_uniform18(mixed_record, certificate, eta=record['eta']))
    bool_record = y.tolist()
    bool_record[0][0] = False
    rejects('mixed_boolean_observation_rejected_before_coercion', lambda: u.solve_uniform18(bool_record, certificate, eta=record['eta']))
    rejects('mixed_large_integer_domain_rejected_before_coercion', lambda: u._vector([2**53+1]+[0.0]*17, 'center'))
    rejects('nonbinary_rational_record_requires_explicit_conversion', lambda: u._array64([[Q(1,3), 0.0]], (1,2), 'observations'))
    report = dict(status='PASS', checks=checks, checks_passed=len(checks),
        scope='implementation regression on an existing conditional domain; no new global recovery',
        original_prior_positive_certificate=False, truth_files_read=False,
        certificate=certificate, conditional_solve=result, full_prior_attempt=broad,
        input_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (record_path, candidate_path, domain_path)},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seconds=time.monotonic()-began)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    with args.fixture.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(certificate, indent=2)+'\n')
    print(json.dumps(dict(status='PASS', checks=len(checks), beta=certificate['beta_upper'],
        eta_max=certificate['eta_max_display'], iteration_bound=certificate['iteration_bound'],
        actual_iterations=result['iterations'], max_native_bound=max(result['native_error_bounds']),
        full_prior_reason=broad['reason'], seconds=report['seconds'])), flush=True)


if __name__ == '__main__':
    main()

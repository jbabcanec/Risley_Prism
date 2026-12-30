"""Read-only audit of the adaptive repair of preserved frozen-pilot case 162450.

Only saved artifacts and exact arithmetic on their binary64 values are used.
No forward model, optimizer, or physical interval enclosure is rerun.
"""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'.codex-deps'))
FOLDER = ROOT/'experiments/results/full18_target_2026_09_16'
CASE, STEM = 162450, '162450.order-repair'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def physical_ok(record):
    if not isinstance(record, dict):
        return False
    if (record.get('status') != 'certified_admissible' or record.get('all_samples') is not True or
            record.get('n_points') != 1600 or record.get('retained_samples') != 1600):
        return False
    margins = record.get('margins', {})
    keys = ['tir', 'fwd', 'graze']+(['tan'] if 'tan' in margins else [])
    return all(isinstance(margins.get(k), (int, float)) and not isinstance(margins[k], bool)
               and math.isfinite(margins[k]) and margins[k] > 0 for k in keys)


def audit(folder):
    import numpy as np
    started = time.monotonic()
    paths = {key: folder/(STEM+'.'+key+'.json') for key in ('manifest', 'solver', 'result')}
    manifest, solver, result = [load(paths[key]) for key in ('manifest', 'solver', 'result')]
    pilot_audit_path = folder/'physical_weak_pilot.audit.json'
    pilot_audit = load(pilot_audit_path)
    previous_result = load(folder/'162450.result.json')
    previous_solver_path = folder/'162450.solver.json'
    previous_solver = load(previous_solver_path)
    previous_manifest = load(folder/'162450.manifest.json')
    checks = []

    def check(ok, label):
        checks.append(dict(check=label, passed=bool(ok)))

    check(pilot_audit.get('audit_passed') is True and pilot_audit.get('counted_recoveries') == 2 and
          pilot_audit.get('valid_protocol_failures') == 1, 'frozen_pilot:preserved_two_of_three')
    check(pilot_audit.get('script_sha256') == sha(ROOT/'experiments/audit_physical_weak_pilot.py'), 'frozen_pilot:auditor_hash')
    check(pilot_audit['selection']['frozen_manifest_sha256'] == sha(folder/'physical_weak_pilot_manifest.json'),
          'frozen_pilot:selection_manifest_unchanged')
    check(pilot_audit['summary']['summary_sha256'] == sha(folder/'physical_weak_pilot.results.json'),
          'frozen_pilot:summary_unchanged')
    for row in pilot_audit['cases']:
        for name, digest in row['artifact_sha256'].items():
            check(sha(folder/name) == digest, 'frozen_pilot:unchanged:'+name)
    failure = next(row for row in pilot_audit['cases'] if row['case'] == CASE)
    check(failure['valid_protocol_failure'] is True and previous_result['recovered'] is False,
          'frozen_pilot:original_failure_remains_failure')
    for origin, record in (('manifest', manifest), ('solver', solver), ('result', result)):
        check(record.get('case') == CASE and record.get('seed0') == 424242, origin+':case_and_seed')
    check(manifest.get('adaptive_followup') is True and result.get('adaptive_followup') is True,
          'followup:adaptive_scope')
    check(manifest.get('development_diagnosis_used_truth') is True and manifest.get('truth_enters_worker') is False
          and solver.get('truth_read_by_worker') is False, 'followup:truth_assisted_diagnosis_observation_only_worker')
    check(solver.get('all18_released') is True, 'solver:all18_release_declared')
    check(solver.get('numerical_accuracy_certified') is False, 'solver:no_accuracy_certificate_claim')
    check(manifest.get('original_frozen_failure') == '162450.result.json' and
          manifest.get('previous_solver_file') == previous_solver_path.name, 'followup:previous_paths')
    check(manifest.get('previous_solver_sha256') == sha(previous_solver_path), 'followup:previous_solver_hash')
    input_path = folder/manifest['input_npz']
    truth_path = folder/manifest['truth_file']
    check(manifest['input_npz'] == STEM+'.inputs.npz' and result.get('inputs_npz') == input_path.name,
          'followup:input_path')
    check(manifest['truth_file'] == '162450.truth.json' and result.get('truth_file') == truth_path.name,
          'followup:separate_truth_path')
    check(sha(input_path) == manifest['input_npz_sha256'] == result['input_npz_sha256'], 'inputs:file_hash')
    check(sha(truth_path) == manifest['truth_sha256'] == result['truth_sha256'] == previous_manifest['truth_sha256'],
          'truth:unchanged_file_hash')
    for key in ('manifest', 'solver'):
        check(result.get(key+'_file') == paths[key].name and result.get(key+'_sha256') == sha(paths[key]),
              'result:'+key+'_path_and_hash')
    truth_record = load(truth_path)
    check(truth_record.get('case') == CASE and truth_record.get('seed0') == 424242, 'truth:case_and_seed')
    check(truth_record['truth_native'] == previous_result['truth_native'] == result['truth_native'],
          'truth:previous_independently_audited_truth_match')
    truth = np.asarray(truth_record['truth_native'], dtype=np.float64)
    check(truth.shape == (18,) and bool(np.isfinite(truth).all()), 'truth:finite_native18')
    with np.load(input_path, allow_pickle=False) as data, np.load(folder/'162450.inputs.npz', allow_pickle=False) as original:
        check(set(data.files) == {'x0', 'observations'}, 'inputs:exact_keys_no_truth')
        for key, shape in (('x0', (18,)), ('observations', (1600, 2))):
            array = data[key]; saved = manifest['arrays'][key]
            check(array.shape == shape and list(array.shape) == saved['shape'], key+':shape')
            check(str(array.dtype) == saved['dtype'] == 'float64' and bool(np.isfinite(array).all()), key+':finite_float64')
            check(hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest() == saved['sha256'], key+':byte_hash')
        check(data['observations'].tobytes() == original['observations'].tobytes(), 'observations:exact_frozen_pilot_reuse')
        check(data['x0'].tobytes() == np.asarray(previous_solver['x18'], dtype=np.float64).tobytes(),
              'initial:previous_observation_selected_estimate_bytes')
    check(manifest.get('n_points') == 1600 and manifest.get('time_limit') == 80., 'protocol:original1600_at80')
    check(manifest.get('native_tolerance') == result.get('native_tolerance') == 0.001, 'protocol:native_tolerance')
    for origin, record in (('manifest', manifest), ('solver', solver)):
        check(bool(record.get('source_hashes')), origin+':source_hashes_present')
        for name, digest in record.get('source_hashes', {}).items():
            path = Path(name)
            if not path.is_absolute(): path = ROOT/path
            check(path.is_file() and sha(path) == digest, origin+':source_hash:'+name)
    permutations = [list(p) for p in itertools.permutations(range(3)) if p != (0, 1, 2)]
    expected_stages = ['frozen-pilot-estimate']+[f'order-{tuple(p)}/all18' for p in permutations]
    stages = solver.get('stages', [])
    check(manifest.get('permutations') == permutations, 'protocol:all5_nonidentity_lexical_permutations')
    check([row.get('stage') for row in stages] == expected_stages, 'solver:exact5_permutations_logged_after_baseline')
    check(solver.get('complete') is True and result.get('worker_timed_out') is False and result.get('worker_exit_code') == 0,
          'solver:completed_without_timeout')
    check(manifest.get('max_nfev_per_permutation') == 600 and manifest.get('prefix_points') == 200 and
          manifest.get('worker_hard_wall_seconds') == 60 and manifest.get('worker_computation_budget_seconds') == 50,
          'protocol:declared_hard_caps')
    check(all(0 < row.get('info', {}).get('nfev', 0) <= 600 and row['info'].get('prefix_points') == 200
              for row in stages[1:]), 'solver:logged_prefix_counts_within_budget')
    check(stages[0].get('unmasked_canonical_mse') == previous_solver['mse'] and
          stages[0].get('physical') == previous_solver['physical'], 'baseline:previous_full_record_match')
    valid_stages = [row for row in stages if physical_ok(row.get('physical')) and
                    math.isfinite(row.get('unmasked_canonical_mse', math.inf))]
    winner = min(valid_stages, key=lambda row: row['unmasked_canonical_mse'])
    check(solver.get('mse') == result.get('mse') == winner['unmasked_canonical_mse'], 'selection:minimum_physically_valid_full_mse')
    check(solver.get('physical') == result.get('physical') == winner['physical'], 'selection:winner_full_physical_metadata')
    check(solver.get('x18') == result.get('x18'), 'result:solver_estimate_match')
    x = np.asarray(solver['x18'], dtype=np.float64)
    check(x.shape == (18,) and bool(np.isfinite(x).all()), 'solution:finite_native18')
    lower = np.array([-3.5]*3+[-18.]*6+[1.3]*3+[50., 2., -25., -25., -5., -5.])
    upper = np.array([3.5]*3+[18.]*6+[1.8]*3+[200., 15., 25., 25., 5., 5.])
    in_prior = bool(np.all(x >= lower) and np.all(x <= upper))
    exact_errors = [abs(F.from_float(float(a))-F.from_float(float(b))) for a, b in zip(x, truth)]
    maximum = max(exact_errors); tolerance = F.from_float(0.001)
    physics = physical_ok(solver.get('physical'))
    recovered = bool(maximum < tolerance and in_prior and physics)
    check(result.get('error_vector') == list(map(float, exact_errors)), 'result:independent_all18_errors')
    check(result.get('max_native_error') == float(maximum), 'result:independent_max_error')
    check(result.get('recovered') is recovered, 'result:independent_recovery_flag')
    check(not physical_ok(dict(solver['physical'], retained_samples=1599)), 'negative_control:partial_record_rejected')
    passed = all(c['passed'] for c in checks)
    increment = int(passed and recovered)
    return dict(audit_passed=passed, case=CASE, adaptive_followup=True, counted_recoveries=increment,
                frozen_pilot_recoveries=2, frozen_pilot_cases=3, original_pilot_failure_preserved=True,
                max_native_error=float(maximum), exact_native_error_vector=list(map(str, exact_errors)),
                exact_binary64_native_tolerance=str(tolerance), native_prior_contains_estimate=in_prior,
                full1600_physical_metadata_valid=physics, winning_logged_stage=winner['stage'],
                all5_nonidentity_permutations_logged=True, checks=checks,
                prior_saved_recoveries=pilot_audit['combined_saved_recoveries'],
                combined_saved_recoveries=pilot_audit['combined_saved_recoveries']+increment,
                admissible_remaining=15759-pilot_audit['combined_saved_recoveries']-increment,
                artifact_sha256={path.name: sha(path) for path in list(paths.values())+[input_path, truth_path, pilot_audit_path]},
                script_sha256=sha(Path(__file__)), seconds=time.monotonic()-started,
                forward_model_evaluations=0, inverse_solver_runs=0, physical_certificate_arithmetic_replayed=False,
                deterministic_accuracy_certified=False, development_diagnosis_used_truth=True,
                worker_received_truth=False,
                scope='Adaptive numerical recovery from regenerated current-model observations; frozen pilot remains 2/3; no blind rate, noisy accuracy or global uniqueness guarantee')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=FOLDER)
    args = parser.parse_args(); folder = args.directory.resolve()
    try:
        report = audit(folder)
    except Exception as error:
        report = dict(audit_passed=False, counted_recoveries=0, error=repr(error),
                      forward_model_evaluations=0, inverse_solver_runs=0)
    (folder/(STEM+'.audit.json')).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report.get(k) for k in ('audit_passed', 'case', 'counted_recoveries',
          'max_native_error', 'combined_saved_recoveries', 'admissible_remaining', 'seconds', 'error')}), flush=True)
    return 0 if report['audit_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
